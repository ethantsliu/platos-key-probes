"""Exp 0: Hazy Plato's Key anchor reproduction on modern 2025-2026 models (all controls + layer selection)."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Sequence

import torch

from platos_probes.data_facts import (
    DEFAULT_FACTS_PATH,
    Fact,
    build_counterfactual_contexts,
    grade_fact,
    load_facts,
    render_fact,
    split_indices,
)
from platos_probes.hooks import encode_item, run_batched
from platos_probes.maps import PlatosKey, RandomOrthMap, ShuffledKeyMap, UnrotatedMap, drop_outlier_rows
from platos_probes.models import DEPTH_FRACTIONS, ModelSpec

log = logging.getLogger("platos_probes")


def _both_recall_split(
    ok_a: torch.Tensor,
    ok_b: torch.Tensor,
    split_rows: Sequence[int],
) -> list[int]:
    return [r for r in split_rows if bool(ok_a[r]) and bool(ok_b[r])]


def fit_fact_key(
    z_a_train: torch.Tensor,
    z_b_train: torch.Tensor,
) -> tuple[PlatosKey, dict[str, Any]]:
    keep, drop_meta = drop_outlier_rows(z_a_train, z_b_train)
    idx = torch.as_tensor(keep, dtype=torch.long)
    key = PlatosKey().fit(z_a_train[idx], z_b_train[idx])
    return key, drop_meta


def eval_factual_transfer_for_recipient(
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
    max_dev_rows: int = 120,
    max_test_rows: int = 300,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run Exp 0 for one loaded recipient B against all donors A (both subj and last positions)."""
    facts = load_facts(facts_path)
    splits = split_indices(facts)
    b_data = torch.load(cache_dir / spec_b.name / "facts.pt", map_location="cpu", weights_only=False)
    b_layers: list[int] = list(b_data["layers"])
    ok_b: torch.Tensor = b_data["correct"]
    n_facts = int(ok_b.shape[0])
    facts = facts[:n_facts]
    splits = {k: [i for i in v if i < n_facts] for k, v in splits.items()}

    out_dir = results_dir / "exp0_facts"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for spec_a in donor_specs:
        if spec_a.name == spec_b.name:
            continue
        a_data = torch.load(cache_dir / spec_a.name / "facts.pt", map_location="cpu", weights_only=False)
        a_layers: list[int] = list(a_data["layers"])
        ok_a: torch.Tensor = a_data["correct"]

        train_rows = _both_recall_split(ok_a, ok_b, splits["train"])
        dev_rows = _both_recall_split(ok_a, ok_b, splits["dev"])
        test_rows = _both_recall_split(ok_a, ok_b, splits["test"])

        rng = random.Random(f"exp0:{seed}:{spec_a.name}:{spec_b.name}")
        if len(dev_rows) > max_dev_rows:
            dev_rows = rng.sample(dev_rows, max_dev_rows)
        if len(test_rows) > max_test_rows:
            test_rows = rng.sample(test_rows, max_test_rows)

        dev_pairs = build_counterfactual_contexts(facts, dev_rows, splits["dev"], ok_b.tolist(), seed=seed)
        test_pairs = build_counterfactual_contexts(facts, test_rows, splits["test"], ok_b.tolist(), seed=seed + 1)
        if not train_rows or not test_pairs:
            log.warning("[Exp0] Skipping %s -> %s: insufficient overlap (train=%d, test=%d)", spec_a.name, spec_b.name, len(train_rows), len(test_pairs))
            continue

        tr_idx = torch.as_tensor(train_rows, dtype=torch.long)

        # 1. Depth sweep along matched fractional depths (d_idx 0..len-1) for subj AND last
        depth_curve_subj: list[dict[str, Any]] = []
        depth_curve_last: list[dict[str, Any]] = []
        best_subj_d_idx = 0
        best_subj_dev = -1.0
        best_last_d_idx = 0
        best_last_dev = -1.0

        dev_ctx_items = [encode_item(tok_b, render_fact(facts[ctx_r]).text, {"subj": render_fact(facts[ctx_r]).prefix}) for _, ctx_r in dev_pairs]
        dev_don_idx = torch.as_tensor([r for r, _ in dev_pairs], dtype=torch.long)

        # Evaluate matched depths on dev to pick optimal factual layer pair (avoiding leakage!)
        for d_idx, frac in enumerate(DEPTH_FRACTIONS):
            if d_idx >= len(a_layers) or d_idx >= len(b_layers):
                break
            la, lb = a_layers[d_idx], b_layers[d_idx]
            for pos, curve in (("subj", depth_curve_subj), ("last", depth_curve_last)):
                z_a_tr = a_data[pos][tr_idx, d_idx]
                z_b_tr = b_data[pos][tr_idx, d_idx]
                key, _ = fit_fact_key(z_a_tr, z_b_tr)
                if dev_pairs:
                    mapped = key.transform(a_data[pos][dev_don_idx, d_idx])
                    res = run_batched(
                        model_b, tok_b, dev_ctx_items,
                        batch_size=batch_size, max_new_tokens=16, device=device,
                        patch_layer=lb, patch_position=pos, patch_values=mapped, patch_mode="replace",
                    )
                    acc = sum(grade_fact(g, facts[r]) for g, (r, _) in zip(res.gen_text, dev_pairs)) / len(dev_pairs)
                else:
                    acc = 0.0
                curve.append({"depth_frac": frac, "layer_a": la, "layer_b": lb, "dev_acc": acc})
                if pos == "subj" and acc > best_subj_dev:
                    best_subj_dev, best_subj_d_idx = acc, d_idx
                if pos == "last" and acc > best_last_dev:
                    best_last_dev, best_last_d_idx = acc, d_idx

        # 2. Full test evaluation (with within-model ceiling + all 4 negative controls) at best subj & best last
        test_ctx_items = [encode_item(tok_b, render_fact(facts[ctx_r]).text, {"subj": render_fact(facts[ctx_r]).prefix}) for _, ctx_r in test_pairs]
        test_don_idx = torch.as_tensor([r for r, _ in test_pairs], dtype=torch.long)
        wrong_perm = torch.roll(test_don_idx, shifts=1)

        def eval_at_depth(d_idx: int, pos: str) -> dict[str, Any]:
            la, lb = a_layers[d_idx], b_layers[d_idx]
            z_a_tr = a_data[pos][tr_idx, d_idx]
            z_b_tr = b_data[pos][tr_idx, d_idx]
            keep, drop_meta = drop_outlier_rows(z_a_tr, z_b_tr)
            k_idx = torch.as_tensor(keep, dtype=torch.long)
            z_a_fit, z_b_fit = z_a_tr[k_idx], z_b_tr[k_idx]

            key = PlatosKey().fit(z_a_fit, z_b_fit)
            m_unrot = UnrotatedMap().fit(z_a_fit, z_b_fit)
            m_rand = RandomOrthMap(seed=seed).fit(z_a_fit, z_b_fit)
            m_shuf = ShuffledKeyMap(seed=seed).fit(z_a_fit, z_b_fit)

            cond_tensors = {
                "platos_key": key.transform(a_data[pos][test_don_idx, d_idx]),
                "within_model": b_data[pos][test_don_idx, d_idx],
                "unrotated": m_unrot.transform(a_data[pos][test_don_idx, d_idx]),
                "random_orth": m_rand.transform(a_data[pos][test_don_idx, d_idx]),
                "shuffled": m_shuf.transform(a_data[pos][test_don_idx, d_idx]),
                "wrong_donor": key.transform(a_data[pos][wrong_perm, d_idx]),
            }
            accs: dict[str, float] = {}
            for cname, vals in cond_tensors.items():
                res = run_batched(
                    model_b, tok_b, test_ctx_items,
                    batch_size=batch_size, max_new_tokens=16, device=device,
                    patch_layer=lb, patch_position=pos, patch_values=vals, patch_mode="replace",
                )
                accs[cname] = sum(grade_fact(g, facts[r]) for g, (r, _) in zip(res.gen_text, test_pairs)) / len(test_pairs)
            retention = accs["platos_key"] / max(accs["within_model"], 1e-9)
            return {
                "depth_frac": DEPTH_FRACTIONS[d_idx],
                "layer_a": la,
                "layer_b": lb,
                "n_train": len(keep),
                "n_test": len(test_pairs),
                "drop_meta": drop_meta,
                "retention": retention,
                **accs,
            }

        subj_test = eval_at_depth(best_subj_d_idx, "subj")
        last_test = eval_at_depth(best_last_d_idx, "last")

        # Also evaluate test accuracy across all 8 depths for the depth-sweep plot
        for d_idx, entry in enumerate(depth_curve_subj):
            la, lb = a_layers[d_idx], b_layers[d_idx]
            key, _ = fit_fact_key(a_data["subj"][tr_idx, d_idx], b_data["subj"][tr_idx, d_idx])
            res_pk = run_batched(
                model_b, tok_b, test_ctx_items,
                batch_size=batch_size, max_new_tokens=16, device=device,
                patch_layer=lb, patch_position="subj", patch_values=key.transform(a_data["subj"][test_don_idx, d_idx]),
            )
            res_wm = run_batched(
                model_b, tok_b, test_ctx_items,
                batch_size=batch_size, max_new_tokens=16, device=device,
                patch_layer=lb, patch_position="subj", patch_values=b_data["subj"][test_don_idx, d_idx],
            )
            entry["test_platos_key"] = sum(grade_fact(g, facts[r]) for g, (r, _) in zip(res_pk.gen_text, test_pairs)) / len(test_pairs)
            entry["test_within_model"] = sum(grade_fact(g, facts[r]) for g, (r, _) in zip(res_wm.gen_text, test_pairs)) / len(test_pairs)

        rec = {
            "donor": spec_a.name,
            "recipient": spec_b.name,
            "donor_hybrid": spec_a.is_hybrid,
            "recipient_hybrid": spec_b.is_hybrid,
            "best_subj_d_idx": best_subj_d_idx,
            "best_last_d_idx": best_last_d_idx,
            "subj_test": subj_test,
            "last_test": last_test,
            "depth_curve_subj": depth_curve_subj,
            "depth_curve_last": depth_curve_last,
        }
        (out_dir / f"{spec_a.name}__{spec_b.name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results.append(rec)
        log.info(
            "[Exp0] %s -> %s | subj: PK=%.1f%% WM=%.1f%% ret=%.1f%% (rand=%.1f%%) @L%d->L%d | last: PK=%.1f%% WM=%.1f%% @L%d->L%d",
            spec_a.name, spec_b.name,
            100 * subj_test["platos_key"], 100 * subj_test["within_model"], 100 * subj_test["retention"],
            100 * subj_test["random_orth"], subj_test["layer_a"], subj_test["layer_b"],
            100 * last_test["platos_key"], 100 * last_test["within_model"], last_test["layer_a"], last_test["layer_b"],
        )
    return results
