"""Exp 2: Nouns vs. Verbs — 2x2 cross-domain transfer (R_facts <-> R_ops), leave-task-out unseen verbs, and subspace geometry."""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

from platos_probes.data_facts import (
    DEFAULT_FACTS_PATH,
    build_counterfactual_contexts,
    grade_fact,
    load_facts,
    render_fact,
    split_indices,
)
from platos_probes.data_icl import TASK_FOLDS, build_icl_dataset, grade_icl
from platos_probes.exp_facts import fit_fact_key
from platos_probes.hooks import encode_item, run_batched
from platos_probes.maps import (
    PlatosKey,
    RandomOrthMap,
    ShuffledKeyMap,
    UnrotatedMap,
    drop_outlier_rows,
    subspace_geometry_report,
)
from platos_probes.models import DEPTH_FRACTIONS, ModelSpec

log = logging.getLogger("platos_probes")


def _task_mean_deltas(
    deltas: torch.Tensor,
    items: Sequence[Any],
    indices: Sequence[int],
) -> dict[str, torch.Tensor]:
    """Compute per-task mean difference vector E_q[h(5-shot) - h(0-shot)] strictly from given indices."""
    by_task: dict[str, list[int]] = defaultdict(list)
    for i in indices:
        by_task[items[i].task].append(i)
    return {t: deltas[idxs].mean(dim=0) for t, idxs in by_task.items()}


def eval_icl_verbs_for_recipient(
    model_b: Any,
    tok_b: Any,
    spec_b: ModelSpec,
    donor_specs: Sequence[ModelSpec],
    cache_dir: Path,
    results_dir: Path,
    *,
    facts_path: Path = DEFAULT_FACTS_PATH,
    device: torch.device | str = "cuda",
    batch_size: int = 64,
    max_fact_test: int = 200,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run Exp 2 across all 8 depths:
    1. Within-model ICL function vector ceiling (B -> B) to locate where procedural verbs live.
    2. 2x2 cross-transfer: R_facts_subj -> Verbs, R_facts_last -> Verbs, R_ops -> Verbs (seen & unseen tasks!), R_ops -> Facts!
    3. All negative controls: no_patch (0-shot), unrotated, random_orth, shuffled, wrong_task.
    4. Nullspace-free geometric comparison of R_facts vs. R_ops (active mapped cosines + principal angles).
    """
    facts = load_facts(facts_path)
    b_facts = torch.load(cache_dir / spec_b.name / "facts.pt", map_location="cpu", weights_only=False)
    b_icl = torch.load(cache_dir / spec_b.name / "icl.pt", map_location="cpu", weights_only=False)
    b_layers: list[int] = list(b_facts["layers"])
    ok_b_facts: torch.Tensor = b_facts["correct"]
    n_facts = int(ok_b_facts.shape[0])
    facts = facts[:n_facts]
    f_splits = {k: [i for i in v if i < n_facts] for k, v in split_indices(facts).items()}

    icl_items = build_icl_dataset(n_shots=5, seed=seed)
    icl_train_all = [i for i, x in enumerate(icl_items) if x.split == "train"]
    icl_test_all = [i for i, x in enumerate(icl_items) if x.split == "test"]

    # Zero-shot encoded queries for test items (fixed across all donors)
    test_0shot_enc = [encode_item(tok_b, icl_items[i].prompt_0shot) for i in icl_test_all]
    test_items_sub = [icl_items[i] for i in icl_test_all]
    base_0shot_acc = float(b_icl["zero_shot_ok"][icl_test_all].float().mean())
    base_5shot_acc = float(b_icl["five_shot_ok"][icl_test_all].float().mean())

    # Deterministic wrong-task mapping (cyclic shift over the 12 task names)
    all_tasks = sorted({x.task for x in icl_items})
    wrong_task_of = {t: all_tasks[(k + 1) % len(all_tasks)] for k, t in enumerate(all_tasks)}

    out_dir = results_dir / "exp2_icl_verbs"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for spec_a in donor_specs:
        if spec_a.name == spec_b.name:
            continue
        a_facts = torch.load(cache_dir / spec_a.name / "facts.pt", map_location="cpu", weights_only=False)
        a_icl = torch.load(cache_dir / spec_a.name / "icl.pt", map_location="cpu", weights_only=False)
        a_layers: list[int] = list(a_facts["layers"])
        ok_a_facts: torch.Tensor = a_facts["correct"]

        f_train_rows = [r for r in f_splits["train"] if bool(ok_a_facts[r]) and bool(ok_b_facts[r])]
        f_test_rows = [r for r in f_splits["test"] if bool(ok_a_facts[r]) and bool(ok_b_facts[r])]
        rng = random.Random(f"exp2:{seed}:{spec_a.name}:{spec_b.name}")
        if len(f_test_rows) > max_fact_test:
            f_test_rows = rng.sample(f_test_rows, max_fact_test)
        f_test_pairs = build_counterfactual_contexts(facts, f_test_rows, f_splits["test"], ok_b_facts.tolist(), seed=seed + 7)
        if not f_train_rows:
            continue
        f_tr_idx = torch.as_tensor(f_train_rows, dtype=torch.long)
        f_te_idx = torch.as_tensor([r for r, _ in f_test_pairs], dtype=torch.long) if f_test_pairs else None
        f_ctx_enc = (
            [encode_item(tok_b, render_fact(facts[c]).text, {"subj": render_fact(facts[c]).prefix}) for _, c in f_test_pairs]
            if f_test_pairs else []
        )

        # Eligible ICL training rows where BOTH A and B solve the 5-shot prompt cleanly
        icl_tr_elig = [i for i in icl_train_all if bool(a_icl["five_shot_ok"][i]) and bool(b_icl["five_shot_ok"][i])]
        if len(icl_tr_elig) < 24:
            icl_tr_elig = list(icl_train_all)

        # ---- Depth sweep across all 8 depths ----
        by_depth: list[dict[str, Any]] = []
        best_within_d = 0
        best_within_acc = -1.0

        for d_idx, frac in enumerate(DEPTH_FRACTIONS):
            if d_idx >= len(a_layers) or d_idx >= len(b_layers):
                break
            la, lb = a_layers[d_idx], b_layers[d_idx]

            # Fit R_facts (both subj and last)
            key_facts_subj, _ = fit_fact_key(a_facts["subj"][f_tr_idx, d_idx], b_facts["subj"][f_tr_idx, d_idx])
            key_facts_last, _ = fit_fact_key(a_facts["last"][f_tr_idx, d_idx], b_facts["last"][f_tr_idx, d_idx])

            # Fit R_ops on per-item 5-shot - 0-shot delta vectors (all tasks, seen-task split)
            dA_tr = a_icl["delta_last"][icl_tr_elig, d_idx]
            dB_tr = b_icl["delta_last"][icl_tr_elig, d_idx]
            keep_o, _ = drop_outlier_rows(dA_tr, dB_tr)
            ko_idx = torch.as_tensor(keep_o, dtype=torch.long)
            key_ops = PlatosKey().fit(dA_tr[ko_idx], dB_tr[ko_idx])

            # Per-task mean delta vectors (computed ONLY from training queries -> zero query leakage!)
            a_task_vecs = _task_mean_deltas(a_icl["delta_last"][:, d_idx], icl_items, icl_tr_elig)
            b_task_vecs = _task_mean_deltas(b_icl["delta_last"][:, d_idx], icl_items, icl_tr_elig)

            def _stack_task_vecs(vec_map: dict[str, torch.Tensor], use_wrong: bool = False) -> torch.Tensor:
                rows = []
                fallback = next(iter(vec_map.values()))
                for it in test_items_sub:
                    t = wrong_task_of[it.task] if use_wrong else it.task
                    rows.append(vec_map.get(t, fallback))
                return torch.stack(rows, dim=0)

            raw_a_test = _stack_task_vecs(a_task_vecs, use_wrong=False)
            raw_b_test = _stack_task_vecs(b_task_vecs, use_wrong=False)
            raw_a_wrong = _stack_task_vecs(a_task_vecs, use_wrong=True)

            # Leave-4-tasks-out (strictly UNSEEN verbs!): for each test item in fold k, use R_ops fit ONLY on folds != k
            unseen_mapped_rows = torch.empty_like(raw_b_test)
            for fold_idx in range(len(TASK_FOLDS)):
                fold_tr = [i for i in icl_tr_elig if icl_items[i].task_fold != fold_idx]
                if len(fold_tr) < 10:
                    fold_key = key_ops
                else:
                    kf_keep, _ = drop_outlier_rows(a_icl["delta_last"][fold_tr, d_idx], b_icl["delta_last"][fold_tr, d_idx])
                    kf_i = [fold_tr[j] for j in kf_keep]
                    fold_key = PlatosKey().fit(a_icl["delta_last"][kf_i, d_idx], b_icl["delta_last"][kf_i, d_idx])
                fold_mask = [j for j, it in enumerate(test_items_sub) if it.task_fold == fold_idx]
                if fold_mask:
                    unseen_mapped_rows[fold_mask] = fold_key.transform_delta(raw_a_test[fold_mask])

            # Negative controls for ICL patching
            m_unrot = UnrotatedMap().fit(dA_tr[ko_idx], dB_tr[ko_idx])
            m_rand = RandomOrthMap(seed=seed).fit(dA_tr[ko_idx], dB_tr[ko_idx])
            m_shuf = ShuffledKeyMap(seed=seed).fit(dA_tr[ko_idx], dB_tr[ko_idx])

            # Scale-matched R_facts variants (exact same rotation R_facts, matched to s_ops so scalar norm never confounds!)
            def _rot_with_ops_scale(key_src: PlatosKey, raw_x: torch.Tensor) -> torch.Tensor:
                assert key_src.R_mat is not None
                return (key_ops.s * (raw_x.double() @ key_src.R_mat.to(raw_x.device))).float()

            # Evaluate additive function vector patching at `last` token of 0-shot queries
            conds = {
                "within_model": raw_b_test,
                "R_ops_seen_tasks": key_ops.transform_delta(raw_a_test),
                "R_ops_unseen_tasks": unseen_mapped_rows,
                "R_facts_subj_to_verbs": key_facts_subj.transform_delta(raw_a_test),
                "R_facts_last_to_verbs": key_facts_last.transform_delta(raw_a_test),
                "R_facts_subj_ops_scale": _rot_with_ops_scale(key_facts_subj, raw_a_test),
                "R_facts_last_ops_scale": _rot_with_ops_scale(key_facts_last, raw_a_test),
                "unrotated": m_unrot.transform_delta(raw_a_test),
                "random_orth": m_rand.transform_delta(raw_a_test),
                "shuffled": m_shuf.transform_delta(raw_a_test),
                "wrong_task": key_ops.transform_delta(raw_a_wrong),
            }
            verb_accs: dict[str, float] = {}
            for cname, delta_vals in conds.items():
                res = run_batched(
                    model_b, tok_b, test_0shot_enc,
                    batch_size=batch_size, max_new_tokens=10, device=device,
                    patch_layer=lb, patch_position="last", patch_values=delta_vals,
                    patch_mode="add", patch_alpha=1.0,
                )
                verb_accs[cname] = sum(grade_icl(g, it) for g, it in zip(res.gen_text, test_items_sub)) / len(test_items_sub)

            if verb_accs["within_model"] > best_within_acc:
                best_within_acc = verb_accs["within_model"]
                best_within_d = d_idx

            # Reverse cross-transfer: R_ops -> Facts!
            # Note: R_ops was fit on centered deltas, so we keep mu_A/mu_B from facts and ONLY swap in R_ops.R_mat!
            rev_fact_accs: dict[str, float] = {}
            if f_test_pairs and f_te_idx is not None:
                for pos, kf in (("subj", key_facts_subj), ("last", key_facts_last)):
                    # Apply R_ops's orthogonal rotation inside fact mean/scale frame (cleanest apples-to-apples test of R!)
                    ro_on_fact = PlatosKey()
                    ro_on_fact.mu_A = kf.mu_A
                    ro_on_fact.mu_B = kf.mu_B
                    ro_on_fact.s = kf.s
                    ro_on_fact.R_mat = key_ops.R_mat
                    res_ro = run_batched(
                        model_b, tok_b, f_ctx_enc,
                        batch_size=batch_size, max_new_tokens=16, device=device,
                        patch_layer=lb, patch_position=pos, patch_values=ro_on_fact.transform(a_facts[pos][f_te_idx, d_idx]),
                    )
                    res_rf = run_batched(
                        model_b, tok_b, f_ctx_enc,
                        batch_size=batch_size, max_new_tokens=16, device=device,
                        patch_layer=lb, patch_position=pos, patch_values=kf.transform(a_facts[pos][f_te_idx, d_idx]),
                    )
                    rev_fact_accs[f"R_ops_to_facts_{pos}"] = sum(
                        grade_fact(g, facts[r]) for g, (r, _) in zip(res_ro.gen_text, f_test_pairs)
                    ) / len(f_test_pairs)
                    rev_fact_accs[f"R_facts_to_facts_{pos}"] = sum(
                        grade_fact(g, facts[r]) for g, (r, _) in zip(res_rf.gen_text, f_test_pairs)
                    ) / len(f_test_pairs)

            # Nullspace-free geometric comparison of R_facts vs. R_ops at this depth
            geom_subj = subspace_geometry_report(
                key_facts_subj, key_ops,
                X_facts_test=a_facts["subj"][f_te_idx, d_idx] if f_te_idx is not None else a_facts["subj"][f_tr_idx[:100], d_idx],
                X_ops_test=a_icl["delta_last"][icl_test_all, d_idx],
                Y_facts_test=b_facts["subj"][f_te_idx, d_idx] if f_te_idx is not None else None,
                Y_ops_test=b_icl["delta_last"][icl_test_all, d_idx],
            )
            geom_last = subspace_geometry_report(
                key_facts_last, key_ops,
                X_facts_test=a_facts["last"][f_te_idx, d_idx] if f_te_idx is not None else a_facts["last"][f_tr_idx[:100], d_idx],
                X_ops_test=a_icl["delta_last"][icl_test_all, d_idx],
                Y_facts_test=b_facts["last"][f_te_idx, d_idx] if f_te_idx is not None else None,
                Y_ops_test=b_icl["delta_last"][icl_test_all, d_idx],
            )

            by_depth.append({
                "depth_frac": frac,
                "layer_a": la,
                "layer_b": lb,
                "verb_accs": verb_accs,
                "reverse_fact_accs": rev_fact_accs,
                "geometry_vs_facts_subj": geom_subj,
                "geometry_vs_facts_last": geom_last,
            })

        rec = {
            "donor": spec_a.name,
            "recipient": spec_b.name,
            "donor_hybrid": spec_a.is_hybrid,
            "recipient_hybrid": spec_b.is_hybrid,
            "recipient_0shot_baseline": base_0shot_acc,
            "recipient_5shot_ceiling": base_5shot_acc,
            "n_icl_train_eligible": len(icl_tr_elig),
            "n_icl_test": len(test_items_sub),
            "best_within_depth_idx": best_within_d,
            "by_depth": by_depth,
        }
        (out_dir / f"{spec_a.name}__{spec_b.name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results.append(rec)

        pk_entry = by_depth[best_within_d]
        va = pk_entry["verb_accs"]
        log.info(
            "[Exp2] %s -> %s @L%d->L%d | 0shot=%.1f%% WM=%.1f%% | R_ops(seen=%.1f%%,unseen=%.1f%%) | R_facts_subj=%.1f%% R_facts_last=%.1f%% | rand=%.1f%%",
            spec_a.name, spec_b.name, pk_entry["layer_a"], pk_entry["layer_b"],
            100 * base_0shot_acc, 100 * va["within_model"],
            100 * va["R_ops_seen_tasks"], 100 * va["R_ops_unseen_tasks"],
            100 * va["R_facts_subj_to_verbs"], 100 * va["R_facts_last_to_verbs"],
            100 * va["random_orth"],
        )
    return results
