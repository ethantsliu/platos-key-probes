"""Aggregate JSON results across all directed pairs (splitting pure-Transformer core vs. hybrid pairs)."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _med(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def _mean(vals: list[float]) -> float:
    return float(statistics.mean(vals)) if vals else 0.0


def _load_dir(d: Path) -> list[dict[str, Any]]:
    if not d.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))]


def summarize_results(results_dir: Path) -> dict[str, Any]:
    e0 = _load_dir(results_dir / "exp0_facts")
    e1 = _load_dir(results_dir / "exp1_working_memory")
    e2 = _load_dir(results_dir / "exp2_icl_verbs")

    def _split_groups(recs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        return {
            "all_pairs": recs,
            "pure_transformer_core": [r for r in recs if not r.get("donor_hybrid") and not r.get("recipient_hybrid")],
            "involves_hybrid_qwen35": [r for r in recs if r.get("donor_hybrid") or r.get("recipient_hybrid")],
        }

    out: dict[str, Any] = {"exp0_facts": {}, "exp1_working_memory": {}, "exp2_icl_verbs": {}}

    # Exp 0 summary
    for gname, recs in _split_groups(e0).items():
        if not recs:
            continue
        out["exp0_facts"][gname] = {
            "n_pairs": len(recs),
            "subj_platos_key_med": _med([r["subj_test"]["platos_key"] for r in recs]),
            "subj_within_med": _med([r["subj_test"]["within_model"] for r in recs]),
            "subj_retention_med": _med([r["subj_test"]["retention"] for r in recs]),
            "subj_best_control_max": max(
                max(r["subj_test"][c] for c in ("unrotated", "random_orth", "shuffled", "wrong_donor"))
                for r in recs
            ),
            "last_platos_key_med": _med([r["last_test"]["platos_key"] for r in recs]),
            "last_within_med": _med([r["last_test"]["within_model"] for r in recs]),
            "last_retention_med": _med([r["last_test"]["retention"] for r in recs]),
        }

    # Exp 1 summary (peak over depth per pair)
    for gname, recs in _split_groups(e1).items():
        if not recs:
            continue
        th_b_pk, th_b_wm, th_l_pk, th_l_wm, th_l_rnd = [], [], [], [], []
        cf_s_cf, cf_s_st, cf_s_wm_cf, cf_l_cf, cf_l_st, cf_l_wm_cf, cf_l_rnd = [], [], [], [], [], [], []
        nv_l_real, nv_l_fake, nv_l_wm_real, nv_l_wm_fake = [], [], [], []
        for r in recs:
            if r["twohop_by_depth"]:
                th_b_pk.append(max(d["bridge_to_subj_pk"]["target_acc"] for d in r["twohop_by_depth"]))
                th_b_wm.append(max(d["bridge_to_subj_within"]["target_acc"] for d in r["twohop_by_depth"]))
                th_l_pk.append(max(d["twohop_last_pk"]["target_acc"] for d in r["twohop_by_depth"]))
                th_l_wm.append(max(d["twohop_last_within"]["target_acc"] for d in r["twohop_by_depth"]))
                th_l_rnd.append(max(d["twohop_last_random"]["target_acc"] for d in r["twohop_by_depth"]))
            if r["cf_by_depth"]:
                cf_s_cf.append(max(d["subj"]["diff_rec_pk"]["cf_override"] for d in r["cf_by_depth"]))
                cf_s_st.append(max(d["subj"]["diff_rec_pk"]["static_true"] for d in r["cf_by_depth"]))
                cf_s_wm_cf.append(max(d["subj"]["diff_rec_within"]["cf_override"] for d in r["cf_by_depth"]))
                cf_l_cf.append(max(d["last"]["diff_rec_pk"]["cf_override"] for d in r["cf_by_depth"]))
                cf_l_st.append(max(d["last"]["diff_rec_pk"]["static_true"] for d in r["cf_by_depth"]))
                cf_l_wm_cf.append(max(d["last"]["diff_rec_within"]["cf_override"] for d in r["cf_by_depth"]))
                cf_l_rnd.append(max(d["last"]["diff_rec_random"]["cf_override"] for d in r["cf_by_depth"]))
            if r["novel_by_depth"]:
                nv_l_real.append(max(d["last"]["pk"]["real_ans_acc"] for d in r["novel_by_depth"]))
                nv_l_fake.append(max(d["last"]["pk"]["fake_ans_acc"] for d in r["novel_by_depth"]))
                nv_l_wm_real.append(max(d["last"]["within"]["real_ans_acc"] for d in r["novel_by_depth"]))
                nv_l_wm_fake.append(max(d["last"]["within"]["fake_ans_acc"] for d in r["novel_by_depth"]))
        out["exp1_working_memory"][gname] = {
            "n_pairs": len(recs),
            "twohop_bridge_to_subj_pk_med": _med(th_b_pk),
            "twohop_bridge_to_subj_within_med": _med(th_b_wm),
            "twohop_last_pk_med": _med(th_l_pk),
            "twohop_last_within_med": _med(th_l_wm),
            "twohop_last_random_med": _med(th_l_rnd),
            "cf_diff_subj_override_pk_med": _med(cf_s_cf),
            "cf_diff_subj_static_true_pk_med": _med(cf_s_st),
            "cf_diff_subj_override_within_med": _med(cf_s_wm_cf),
            "cf_diff_last_override_pk_med": _med(cf_l_cf),
            "cf_diff_last_static_true_pk_med": _med(cf_l_st),
            "cf_diff_last_override_within_med": _med(cf_l_wm_cf),
            "cf_diff_last_override_random_med": _med(cf_l_rnd),
            "novel_last_real_ans_pk_med": _med(nv_l_real),
            "novel_last_fake_ans_pk_med": _med(nv_l_fake),
            "novel_last_real_ans_within_med": _med(nv_l_wm_real),
            "novel_last_fake_ans_within_med": _med(nv_l_wm_fake),
        }

    # Exp 2 summary (evaluated at each pair's best within-model depth!)
    for gname, recs in _split_groups(e2).items():
        if not recs:
            continue
        metrics: dict[str, list[float]] = {}
        geom_keys = ("mapped_agreement_on_ops_cos", "mapped_agreement_on_facts_cos", "ops_true_cos_by_R_ops", "ops_true_cos_by_R_facts")
        gvals: dict[str, list[float]] = {k: [] for k in geom_keys}
        rev_vals: dict[str, list[float]] = {"R_ops_to_facts_subj": [], "R_facts_to_facts_subj": [], "R_ops_to_facts_last": [], "R_facts_to_facts_last": []}
        for r in recs:
            d = r["by_depth"][r["best_within_depth_idx"]]
            for k, v in d["verb_accs"].items():
                metrics.setdefault(k, []).append(float(v))
            for k in rev_vals:
                if k in d.get("reverse_fact_accs", {}):
                    rev_vals[k].append(float(d["reverse_fact_accs"][k]))
            gl = d.get("geometry_vs_facts_last", {})
            for k in geom_keys:
                if k in gl:
                    gvals[k].append(float(gl[k]))
        out["exp2_icl_verbs"][gname] = {
            "n_pairs": len(recs),
            "baseline_0shot_med": _med([r["recipient_0shot_baseline"] for r in recs]),
            "ceiling_5shot_med": _med([r["recipient_5shot_ceiling"] for r in recs]),
            "verb_accs_at_within_peak_med": {k: _med(v) for k, v in metrics.items()},
            "reverse_fact_accs_med": {k: _med(v) for k, v in rev_vals.items() if v},
            "geometry_vs_facts_last_med": {k: _med(v) for k, v in gvals.items() if v},
        }

    (results_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    args = ap.parse_args()
    summary = summarize_results(Path(args.results_dir))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
