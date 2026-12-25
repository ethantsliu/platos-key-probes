"""Exp 1: Static Entity Pointer vs. Live Working Memory (2-hop latent entity, 3-way counterfactual override, novel entities)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import torch

from platos_probes.data_facts import DEFAULT_FACTS_PATH, load_facts, split_indices
from platos_probes.data_wm import (
    build_counterfactual_dataset,
    build_novel_entity_dataset,
    build_twohop_dataset,
    grade_target,
)
from platos_probes.exp_facts import fit_fact_key
from platos_probes.hooks import encode_item, run_batched
from platos_probes.maps import PlatosKey, RandomOrthMap, drop_outlier_rows
from platos_probes.models import DEPTH_FRACTIONS, ModelSpec

log = logging.getLogger("platos_probes")


def eval_working_memory_for_recipient(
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
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run Exp 1a (2-hop), Exp 1b (counterfactual 3-way), and Exp 1c (novel entities) across all 8 depths."""
    facts = load_facts(facts_path)
    b_facts = torch.load(cache_dir / spec_b.name / "facts.pt", map_location="cpu", weights_only=False)
    b_wm = torch.load(cache_dir / spec_b.name / "wm.pt", map_location="cpu", weights_only=False)
    b_layers: list[int] = list(b_facts["layers"])
    ok_b: torch.Tensor = b_facts["correct"]
    n_facts = int(ok_b.shape[0])
    facts = facts[:n_facts]
    train_split = [i for i in split_indices(facts)["train"] if i < n_facts]

    twohop = build_twohop_dataset(facts, max_items=180, seed=seed)
    cf_items = build_counterfactual_dataset(facts, max_items=200, seed=seed)
    novel_items = build_novel_entity_dataset()

    out_dir = results_dir / "exp1_working_memory"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for spec_a in donor_specs:
        if spec_a.name == spec_b.name:
            continue
        a_facts = torch.load(cache_dir / spec_a.name / "facts.pt", map_location="cpu", weights_only=False)
        a_wm = torch.load(cache_dir / spec_a.name / "wm.pt", map_location="cpu", weights_only=False)
        a_layers: list[int] = list(a_facts["layers"])
        ok_a: torch.Tensor = a_facts["correct"]

        train_rows = [r for r in train_split if bool(ok_a[r]) and bool(ok_b[r])]
        if not train_rows:
            continue
        tr_idx = torch.as_tensor(train_rows, dtype=torch.long)

        # ---- Eligibility masks ----
        # 1a: Donor A solves bridge & 2-hop; Recipient B knows direct bridge capital AND clean context capital
        th_elig = [
            i for i in range(len(twohop))
            if bool(a_wm["twohop_bridge_ok"][i])
            and bool(a_wm["twohop_full_ok"][i])
            and bool(b_wm["twohop_direct_ok"][i])
            and bool(b_wm["twohop_rec_ok"][i])
        ]
        # 1b: Donor A genuinely flipped to counterfactual; clean A & B know true fact; B knows diff context fact
        cf_elig = [
            i for i in range(len(cf_items))
            if bool(a_wm["cf_donor_flipped"][i])
            and bool(b_wm["cf_clean_true"][i])
            and bool(b_wm["cf_rec_diff_ok"][i])
        ]
        # 1c: Donor A recalls novel entity's capital in context; Recipient B cleanly knows context capital
        nov_elig = [
            i for i in range(len(novel_items))
            if bool(a_wm["novel_donor_ok"][i]) and bool(b_wm["novel_rec_ok"][i])
        ]

        th_sub = [twohop[i] for i in th_elig]
        cf_sub = [cf_items[i] for i in cf_elig]
        nov_sub = [novel_items[i] for i in nov_elig]

        th_enc = [encode_item(tok_b, x.prompt_recipient, {"subj": x.recipient_subj_prefix}) for x in th_sub]
        cf_same_enc = [encode_item(tok_b, x.prompt_rec_same, {"subj": x.rec_same_subj_prefix}) for x in cf_sub]
        cf_diff_enc = [encode_item(tok_b, x.prompt_rec_diff, {"subj": x.rec_diff_subj_prefix}) for x in cf_sub]
        nov_enc = [encode_item(tok_b, x.prompt_recipient, {"subj": x.recipient_subj_prefix}) for x in nov_sub]

        th_idx = torch.as_tensor(th_elig, dtype=torch.long)
        cf_idx = torch.as_tensor(cf_elig, dtype=torch.long)
        nov_idx = torch.as_tensor(nov_elig, dtype=torch.long)

        # ---- Sweep all 8 matched depths ----
        twohop_by_depth: list[dict[str, Any]] = []
        cf_by_depth: list[dict[str, Any]] = []
        novel_by_depth: list[dict[str, Any]] = []

        for d_idx, frac in enumerate(DEPTH_FRACTIONS):
            if d_idx >= len(a_layers) or d_idx >= len(b_layers):
                break
            la, lb = a_layers[d_idx], b_layers[d_idx]

            # Fit Hazy's exact R_facts at BOTH subj and last positions (and last->subj bridge map)
            key_subj, _ = fit_fact_key(a_facts["subj"][tr_idx, d_idx], b_facts["subj"][tr_idx, d_idx])
            key_last, _ = fit_fact_key(a_facts["last"][tr_idx, d_idx], b_facts["last"][tr_idx, d_idx])
            keep_s, _ = drop_outlier_rows(a_facts["subj"][tr_idx, d_idx], b_facts["subj"][tr_idx, d_idx])
            rand_subj = RandomOrthMap(seed=seed).fit(a_facts["subj"][tr_idx[keep_s], d_idx], b_facts["subj"][tr_idx[keep_s], d_idx])
            keep_l, _ = drop_outlier_rows(a_facts["last"][tr_idx, d_idx], b_facts["last"][tr_idx, d_idx])
            rand_last = RandomOrthMap(seed=seed).fit(a_facts["last"][tr_idx[keep_l], d_idx], b_facts["last"][tr_idx[keep_l], d_idx])

            # --- Exp 1a: Unverbalized 2-Hop Latent Entity ---
            if th_sub:
                # Route 1 (bridge latent entity -> recipient subj slot via R_facts_subj)
                # Route 2 (resolved 2-hop last -> recipient last slot via R_facts_last)
                # Plus within-model B->B ceilings and random_orth controls for both routes!
                def _grade_th(gens: Sequence[str]) -> dict[str, float]:
                    n = len(th_sub)
                    hit_target = sum(grade_target(g, x.target_capital, x.target_aliases) for g, x in zip(gens, th_sub)) / n
                    kept_ctx = sum(grade_target(g, x.context_capital, x.context_aliases) for g, x in zip(gens, th_sub)) / n
                    return {"target_acc": hit_target, "kept_ctx": kept_ctx}

                # Route 1: A's bridge `last` (after "The country where Eiffel Tower is located is") -> B's `subj` ("Germany")
                r1_pk = run_batched(model_b, tok_b, th_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                    patch_layer=lb, patch_position="subj", patch_values=key_subj.transform(a_wm["twohop_bridge_last"][th_idx, d_idx]))
                r1_wm = run_batched(model_b, tok_b, th_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                    patch_layer=lb, patch_position="subj", patch_values=b_wm["twohop_bridge_last"][th_idx, d_idx])
                r1_rnd = run_batched(model_b, tok_b, th_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                     patch_layer=lb, patch_position="subj", patch_values=rand_subj.transform(a_wm["twohop_bridge_last"][th_idx, d_idx]))
                # Route 2: A's 2-hop `last` (after "The capital of the country where Eiffel Tower is located is") -> B's `last`
                r2_pk = run_batched(model_b, tok_b, th_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                    patch_layer=lb, patch_position="last", patch_values=key_last.transform(a_wm["twohop_full_last"][th_idx, d_idx]))
                r2_wm = run_batched(model_b, tok_b, th_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                    patch_layer=lb, patch_position="last", patch_values=b_wm["twohop_full_last"][th_idx, d_idx])
                r2_rnd = run_batched(model_b, tok_b, th_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                     patch_layer=lb, patch_position="last", patch_values=rand_last.transform(a_wm["twohop_full_last"][th_idx, d_idx]))
                # Wrong-donor control on Route 2
                th_wrong = torch.roll(th_idx, shifts=1)
                r2_wrg = run_batched(model_b, tok_b, th_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                     patch_layer=lb, patch_position="last", patch_values=key_last.transform(a_wm["twohop_full_last"][th_wrong, d_idx]))

                twohop_by_depth.append({
                    "depth_frac": frac, "layer_a": la, "layer_b": lb, "n": len(th_sub),
                    "bridge_to_subj_pk": _grade_th(r1_pk.gen_text),
                    "bridge_to_subj_within": _grade_th(r1_wm.gen_text),
                    "bridge_to_subj_random": _grade_th(r1_rnd.gen_text),
                    "twohop_last_pk": _grade_th(r2_pk.gen_text),
                    "twohop_last_within": _grade_th(r2_wm.gen_text),
                    "twohop_last_random": _grade_th(r2_rnd.gen_text),
                    "twohop_last_wrong_donor": _grade_th(r2_wrg.gen_text),
                })

            # --- Exp 1b: In-Context Counterfactual Override (3-way: ctx vs true vs cf!) ---
            if cf_sub:
                def _grade_cf_3way(gens: Sequence[str]) -> dict[str, float]:
                    n = len(cf_sub)
                    p_cf = sum(grade_target(g, x.cf_object, x.cf_aliases) for g, x in zip(gens, cf_sub)) / n
                    p_true = sum(grade_target(g, x.true_object, x.true_aliases) for g, x in zip(gens, cf_sub)) / n
                    p_ctx = sum(grade_target(g, x.ctx_object, x.ctx_aliases) for g, x in zip(gens, cf_sub)) / n
                    return {"cf_override": p_cf, "static_true": p_true, "kept_ctx": p_ctx}

                cf_entry: dict[str, Any] = {"depth_frac": frac, "layer_a": la, "layer_b": lb, "n": len(cf_sub)}
                for pos, key_p, rand_p in (("subj", key_subj, rand_subj), ("last", key_last, rand_last)):
                    # Diff-subject recipient ("Germany"): Berlin (ctx) vs Paris (static true) vs Tokyo (CF working memory!)
                    d_pk = run_batched(model_b, tok_b, cf_diff_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                       patch_layer=lb, patch_position=pos, patch_values=key_p.transform(a_wm[f"cf_donor_{pos}"][cf_idx, d_idx]))
                    d_wm = run_batched(model_b, tok_b, cf_diff_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                       patch_layer=lb, patch_position=pos, patch_values=b_wm[f"cf_donor_{pos}"][cf_idx, d_idx])
                    d_rnd = run_batched(model_b, tok_b, cf_diff_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                        patch_layer=lb, patch_position=pos, patch_values=rand_p.transform(a_wm[f"cf_donor_{pos}"][cf_idx, d_idx]))
                    # Clean donor control (no counterfactual in A's context -> should produce static_true "Paris"!)
                    d_clean = run_batched(model_b, tok_b, cf_diff_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                          patch_layer=lb, patch_position=pos, patch_values=key_p.transform(a_wm[f"cf_clean_{pos}"][cf_idx, d_idx]))
                    # Same-subject recipient ("France"): Paris (static true) vs Tokyo (CF override!)
                    s_pk = run_batched(model_b, tok_b, cf_same_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                       patch_layer=lb, patch_position=pos, patch_values=key_p.transform(a_wm[f"cf_donor_{pos}"][cf_idx, d_idx]))
                    s_wm = run_batched(model_b, tok_b, cf_same_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                       patch_layer=lb, patch_position=pos, patch_values=b_wm[f"cf_donor_{pos}"][cf_idx, d_idx])
                    cf_entry[pos] = {
                        "diff_rec_pk": _grade_cf_3way(d_pk.gen_text),
                        "diff_rec_within": _grade_cf_3way(d_wm.gen_text),
                        "diff_rec_random": _grade_cf_3way(d_rnd.gen_text),
                        "diff_rec_clean_donor_pk": _grade_cf_3way(d_clean.gen_text),
                        "same_rec_pk": _grade_cf_3way(s_pk.gen_text),
                        "same_rec_within": _grade_cf_3way(s_wm.gen_text),
                    }
                cf_by_depth.append(cf_entry)

            # --- Exp 1c: Novel Fictional Entities (real-world ans vs fake ans) ---
            if nov_sub:
                real_mask = [not x.is_fake_answer for x in nov_sub]
                fake_mask = [x.is_fake_answer for x in nov_sub]

                def _grade_nov(gens: Sequence[str]) -> dict[str, float]:
                    n_all = len(nov_sub)
                    n_real = max(1, sum(real_mask))
                    n_fake = max(1, sum(fake_mask))
                    hits = [grade_target(g, x.answer) for g, x in zip(gens, nov_sub)]
                    return {
                        "all_acc": sum(hits) / n_all,
                        "real_ans_acc": sum(h for h, m in zip(hits, real_mask) if m) / n_real,
                        "fake_ans_acc": sum(h for h, m in zip(hits, fake_mask) if m) / n_fake,
                    }

                nov_entry: dict[str, Any] = {
                    "depth_frac": frac, "layer_a": la, "layer_b": lb,
                    "n_all": len(nov_sub), "n_real": sum(real_mask), "n_fake": sum(fake_mask),
                }
                for pos, key_p, rand_p in (("subj", key_subj, rand_subj), ("last", key_last, rand_last)):
                    nv_pk = run_batched(model_b, tok_b, nov_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                        patch_layer=lb, patch_position=pos, patch_values=key_p.transform(a_wm[f"novel_donor_{pos}"][nov_idx, d_idx]))
                    nv_wm = run_batched(model_b, tok_b, nov_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                        patch_layer=lb, patch_position=pos, patch_values=b_wm[f"novel_donor_{pos}"][nov_idx, d_idx])
                    nv_rnd = run_batched(model_b, tok_b, nov_enc, batch_size=batch_size, max_new_tokens=12, device=device,
                                         patch_layer=lb, patch_position=pos, patch_values=rand_p.transform(a_wm[f"novel_donor_{pos}"][nov_idx, d_idx]))
                    nov_entry[pos] = {
                        "pk": _grade_nov(nv_pk.gen_text),
                        "within": _grade_nov(nv_wm.gen_text),
                        "random": _grade_nov(nv_rnd.gen_text),
                    }
                novel_by_depth.append(nov_entry)

        rec = {
            "donor": spec_a.name,
            "recipient": spec_b.name,
            "donor_hybrid": spec_a.is_hybrid,
            "recipient_hybrid": spec_b.is_hybrid,
            "n_twohop_eligible": len(th_sub),
            "n_cf_eligible": len(cf_sub),
            "n_novel_eligible": len(nov_sub),
            "twohop_by_depth": twohop_by_depth,
            "cf_by_depth": cf_by_depth,
            "novel_by_depth": novel_by_depth,
        }
        (out_dir / f"{spec_a.name}__{spec_b.name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results.append(rec)

        # Log concise peak highlights
        best_th = max((x["twohop_last_pk"]["target_acc"] for x in twohop_by_depth), default=0.0)
        best_cf_s = max((x["subj"]["diff_rec_pk"]["cf_override"] for x in cf_by_depth), default=0.0)
        best_cf_l = max((x["last"]["diff_rec_pk"]["cf_override"] for x in cf_by_depth), default=0.0)
        best_st_s = max((x["subj"]["diff_rec_pk"]["static_true"] for x in cf_by_depth), default=0.0)
        best_nv_l = max((x["last"]["pk"]["real_ans_acc"] for x in novel_by_depth), default=0.0)
        log.info(
            "[Exp1] %s -> %s | 2hop_last=%.1f%% | CF_diff subj(cf=%.1f%%,static=%.1f%%) last(cf=%.1f%%) | novel_real_last=%.1f%%",
            spec_a.name, spec_b.name, 100 * best_th, 100 * best_cf_s, 100 * best_st_s, 100 * best_cf_l, 100 * best_nv_l,
        )
    return results
