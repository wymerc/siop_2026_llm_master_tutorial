"""
Three-wave longitudinal pipeline: baseline segmentation (K-Prototypes + LPA)
at Wave 1, then Continuity alignment + Emergence (K+1) testing at Wave 2 and
Wave 3, both against the FIXED Wave 1 baseline (not a rolling baseline).

This module is a template -- it reuses the existing agents
(``p1_ingest.data_steward``, ``p2_discover.k_prototypes``,
``p2_discover.lpa``, ``p5_longitudinal.continuity``,
``p3_ground.emergence``) and adds the piece none of them provide on
their own: panel-level transition tracking across more than two waves
anchored to a single historical baseline.

Design choices baked into this template (confirm before running on
real data):

* Panel data -- the same respondents are assumed to appear in all
  three waves, linked by ``RESPONDENT_ID_COL``. Repeated
  cross-sectional data (no linking ID) would need the aggregate-only
  transition matrix already built into ``continuity.py``.
* Fixed baseline -- Wave 2 and Wave 3 are both aligned to Wave 1's
  K-Prototypes centroids, not to each other. This detects cumulative
  drift from the original segmentation. Swap in a rolling baseline
  (Wave 3 -> Wave 2 centroids) by passing ``wave2_package`` instead of
  ``wave1_package`` to the second ``run_followup_wave`` call.
* Emergence is only meaningful once there is a baseline to deviate
  from, so it runs at Wave 2 and Wave 3 (on each wave's Weak-Fit pool),
  not at Wave 1.

------------------------------------------------------------------------
PLACEHOLDERS -- replace before running
------------------------------------------------------------------------
``RESPONDENT_ID_COL``  : column present in all three waves that links
                         the same person across time.
``CATEGORICAL_COLS``   : demographic columns (must match across waves).
``NUMERIC_COLS``       : continuous survey-item columns (must match
                         across waves).
``df_wave1``           : raw Wave 1 / baseline DataFrame.
``df_wave2``           : raw Wave 2 DataFrame (same respondents).
``df_wave3``           : raw Wave 3 DataFrame (same respondents).

None of these placeholders are loaded or executed here -- fill them in
via ``run_three_wave_pipeline(df_wave1, df_wave2, df_wave3, ...)``.
"""

import numpy as np
import pandas as pd

from src import config, project_manager as pm
from src.utils import audit_entry, save_json
from src.p1_ingest.data_steward import run_data_steward
from src.p2_discover.k_prototypes import run_k_prototypes
from src.p2_discover.lpa import run_lpa
from src.p5_longitudinal.continuity import align_to_baseline
from src.p3_ground.emergence import test_new_segments


# ---------------------------------------------------------------------------
# PLACEHOLDERS -- edit to match your survey schema
# ---------------------------------------------------------------------------
RESPONDENT_ID_COL = "respondent_id"
CATEGORICAL_COLS = list(config.CATEGORICAL_COLS)
NUMERIC_COLS = list(config.NUMERIC_COLS)

df_wave1 = None  # pandas.DataFrame -- raw Wave 1 (baseline) survey data
df_wave2 = None  # pandas.DataFrame -- raw Wave 2 survey data, same panel
df_wave3 = None  # pandas.DataFrame -- raw Wave 3 survey data, same panel


# ── Panel-level transition tracking ──────────────────────────────────────
# continuity.py's built-in transition matrix is aggregate-only (baseline
# cluster proportions vs. follow-up cluster proportions). With panel data
# and a respondent ID, we can do better: track exactly where each person
# landed relative to their OWN Wave 1 cluster.


def _dropna_with_ids(df, id_col, cat_cols, num_cols):
    """Drop incomplete rows while keeping the respondent ID aligned.

    ``continuity.align_to_baseline`` does its own ``dropna`` internally
    and does not hand back which rows survived. Doing the drop here
    first (on an already-complete frame, so the internal drop becomes
    a no-op) lets us zip IDs back onto the returned label array in the
    same order.
    """
    complete = df.dropna(subset=cat_cols + num_cols).copy()
    ids = complete[id_col].values
    return complete, ids


def build_panel_transition_matrix(baseline_ids, baseline_labels,
                                  followup_ids, aligned_labels, k_base):
    """Cross-tabulate each respondent's Wave 1 cluster against their
    cluster at a later wave, using the respondent ID to match rows
    rather than relying on row order or aggregate proportions.

    Returns
    -------
    dict
        ``transition_matrix`` (DataFrame, row-normalised, rows=Wave 1
        cluster, cols=this wave's aligned cluster), ``stability_rate``
        (proportion of panel members who stayed in the same cluster
        label), ``n_panel`` (number of respondents matched by ID).
    """
    baseline_map = pd.Series(baseline_labels, index=baseline_ids)
    followup_map = pd.Series(aligned_labels, index=followup_ids)

    panel = pd.DataFrame({
        "wave1_cluster": baseline_map,
    }).join(pd.DataFrame({"this_wave_cluster": followup_map}), how="inner")

    n_panel = len(panel)
    if n_panel == 0:
        return {
            "transition_matrix": None,
            "stability_rate": None,
            "n_panel": 0,
        }

    transition_matrix = pd.crosstab(
        panel["wave1_cluster"], panel["this_wave_cluster"], normalize="index"
    ).reindex(index=range(k_base), columns=range(k_base), fill_value=0.0)

    stability_rate = float(
        (panel["wave1_cluster"] == panel["this_wave_cluster"]).mean()
    )

    return {
        "transition_matrix": transition_matrix,
        "stability_rate": stability_rate,
        "n_panel": n_panel,
    }


# ── Wave 1: baseline segmentation ────────────────────────────────────────


def run_baseline_wave(df_raw, cat_cols, num_cols, id_col, trail):
    """Clean Wave 1 data and establish the baseline segmentation.

    Runs the Data Steward quality gates, then K-Prototypes (mixed-data
    behavioural-demographic segments) and LPA (psychological profiles
    on survey items only) independently, as in Phase 2 of the core
    pipeline.

    Returns
    -------
    dict
        ``clean_df``, ``ids``, ``kproto`` (K-Prototypes result dict),
        ``lpa`` (LPA result dict).
    """
    steward = run_data_steward(df_raw, survey_cols=num_cols, cat_cols=cat_cols)
    clean_df = steward["clean_df"]
    trail.extend(steward["audit_entries"])

    if id_col not in clean_df.columns:
        raise ValueError(
            f"'{id_col}' not found after cleaning -- panel tracking requires "
            "the respondent ID to survive the Data Steward's screening. Add "
            "it to a column that is never dropped (it is not a cat_col or "
            "num_col, so it should pass through untouched)."
        )

    kproto = run_k_prototypes(clean_df, cat_cols=cat_cols, num_cols=num_cols)
    trail.extend(kproto["audit_entries"])

    lpa = run_lpa(clean_df, indicator_cols=num_cols)
    trail.extend(lpa["audit_entries"])

    complete_subset, ids = _dropna_with_ids(clean_df, id_col, cat_cols, num_cols)

    trail.append(
        audit_entry(
            "Longitudinal", "Multiwave", "Wave 1 baseline established",
            {
                "n_clean": len(clean_df),
                "n_complete_for_clustering": len(complete_subset),
                "k_prototypes_k": kproto["k_selected"],
                "lpa_k": int(lpa["fit_indices"]["selected"]["K"]),
            },
        )
    )

    return {
        "clean_df": clean_df,
        "ids": ids,
        "kproto": kproto,
        "lpa": lpa,
    }


# ── Wave 2 / Wave 3: continuity + emergence against the fixed baseline ──


def run_followup_wave(wave_label, df_raw, baseline_package, cat_cols, num_cols,
                      id_col, trail):
    """Clean a follow-up wave, align it to the FIXED Wave 1 baseline, and
    run the Emergence K+1 test on whoever doesn't fit.

    Parameters
    ----------
    wave_label : str
        e.g. ``"Wave 2"`` or ``"Wave 3"`` -- used only for audit/report
        labeling.
    df_raw : pandas.DataFrame
        Raw survey data for this wave.
    baseline_package : dict
        The Wave 1 result from ``run_baseline_wave`` -- always Wave 1
        here, per the fixed-baseline design. Pass a different wave's
        package instead to switch to a rolling baseline.

    Returns
    -------
    dict
        ``clean_df``, ``continuity`` (alignment result),
        ``panel_transition`` (respondent-level transition vs. Wave 1),
        ``emergence`` (K+1 test on the Weak-Fit pool).
    """
    steward = run_data_steward(df_raw, survey_cols=num_cols, cat_cols=cat_cols)
    clean_df = steward["clean_df"]
    trail.extend(steward["audit_entries"])

    if id_col not in clean_df.columns:
        raise ValueError(
            f"'{id_col}' not found after cleaning {wave_label} data -- "
            "panel tracking requires the respondent ID to survive screening."
        )

    complete_subset, ids = _dropna_with_ids(clean_df, id_col, cat_cols, num_cols)

    k_base = baseline_package["kproto"]["k_selected"]
    baseline_labels_full = baseline_package["kproto"]["labels"]

    continuity_result = align_to_baseline(
        complete_subset,
        baseline_package["kproto"]["centroids"],
        cat_cols=cat_cols,
        num_cols=num_cols,
        baseline_labels=baseline_labels_full,
        baseline_df=baseline_package["clean_df"],
    )
    trail.extend(continuity_result["audit_entries"])

    panel_transition = build_panel_transition_matrix(
        baseline_package["ids"],
        baseline_labels_full,
        ids,
        continuity_result["aligned_labels"],
        k_base,
    )

    trail.append(
        audit_entry(
            "Longitudinal", "Multiwave", f"{wave_label} panel transition",
            {
                "n_panel_matched": panel_transition["n_panel"],
                "stability_rate_vs_wave1": panel_transition["stability_rate"],
            },
        )
    )

    weak_fit_df = complete_subset.loc[continuity_result["weak_fit_mask"]]
    emergence_result = test_new_segments(
        weak_fit_df, cat_cols=cat_cols, num_cols=num_cols
    )
    trail.extend(emergence_result["audit_entries"])

    return {
        "clean_df": clean_df,
        "ids": ids,
        "continuity": continuity_result,
        "panel_transition": panel_transition,
        "emergence": emergence_result,
    }


# ── Orchestration ─────────────────────────────────────────────────────────


def run_three_wave_pipeline(df_wave1, df_wave2, df_wave3,
                            cat_cols=None, num_cols=None, id_col=None,
                            output_dir=None):
    """Run the full three-wave continuity + emergence pipeline.

    Wave 1 establishes the baseline (K-Prototypes + LPA). Wave 2 and
    Wave 3 are each aligned to Wave 1's centroids (fixed baseline) and
    each gets its own Emergence K+1 test on its Weak-Fit pool.

    Parameters
    ----------
    df_wave1, df_wave2, df_wave3 : pandas.DataFrame
        Raw survey data for each wave. Must share ``id_col``,
        ``cat_cols``, and ``num_cols``.
    output_dir : str, optional
        If given, writes a JSON results bundle and audit trail here.

    Returns
    -------
    dict
        ``wave1``, ``wave2``, ``wave3`` result packages and the
        combined ``audit_trail``.
    """
    cat_cols = cat_cols or CATEGORICAL_COLS
    num_cols = num_cols or NUMERIC_COLS
    id_col = id_col or RESPONDENT_ID_COL

    trail = pm.create_audit_trail()

    wave1 = run_baseline_wave(df_wave1, cat_cols, num_cols, id_col, trail)
    wave2 = run_followup_wave("Wave 2", df_wave2, wave1, cat_cols, num_cols, id_col, trail)
    wave3 = run_followup_wave("Wave 3", df_wave3, wave1, cat_cols, num_cols, id_col, trail)

    results = {"wave1": wave1, "wave2": wave2, "wave3": wave3, "audit_trail": trail}

    if output_dir:
        governance = pm.generate_audit_report(trail)
        print(governance["report_text"])

        bundle = {
            "wave1_k_selected": wave1["kproto"]["k_selected"],
            "wave1_lpa_k": int(wave1["lpa"]["fit_indices"]["selected"]["K"]),
            "wave2_weak_fit_count": wave2["continuity"]["weak_fit_count"],
            "wave2_stability_vs_wave1": wave2["panel_transition"]["stability_rate"],
            "wave2_emergence": wave2["emergence"]["new_segment_candidates"],
            "wave3_weak_fit_count": wave3["continuity"]["weak_fit_count"],
            "wave3_stability_vs_wave1": wave3["panel_transition"]["stability_rate"],
            "wave3_emergence": wave3["emergence"]["new_segment_candidates"],
        }
        save_json(bundle, f"{output_dir}/multiwave_summary.json")

    return results


def print_summary_report(results):
    """Print a plain-text summary of continuity and emergence at each wave."""
    w2, w3 = results["wave2"], results["wave3"]
    k_base = results["wave1"]["kproto"]["k_selected"]

    print("=" * 60)
    print("  THREE-WAVE CONTINUITY + EMERGENCE -- SUMMARY")
    print("=" * 60)
    print(f"  Wave 1 baseline clusters (K-Prototypes): {k_base}")
    print(f"  Wave 1 LPA profiles: {results['wave1']['lpa']['fit_indices']['selected']['K']}")
    print()
    for label, w in (("Wave 2", w2), ("Wave 3", w3)):
        print(f"  -- {label} (aligned to fixed Wave 1 baseline) --")
        print(f"     Weak-Fit respondents: {w['continuity']['weak_fit_count']}")
        pt = w["panel_transition"]
        print(f"     Panel matched to Wave 1: {pt['n_panel']}")
        print(f"     Stability rate vs. Wave 1: {pt['stability_rate']}")
        emergence_candidates = w["emergence"]["new_segment_candidates"]
        if emergence_candidates:
            print(f"     Emergence: {len(emergence_candidates)} candidate new segment(s) "
                  "detected in the Weak-Fit pool")
        else:
            print("     Emergence: no new segment detected in the Weak-Fit pool")
        print()
