"""Stage 1: Extract and cache native generations and 8-depth residual states for one model."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from platos_probes.data_facts import DEFAULT_FACTS_PATH, grade_fact, load_facts, render_fact
from platos_probes.data_icl import build_icl_dataset, grade_icl
from platos_probes.data_wm import (
    build_counterfactual_dataset,
    build_novel_entity_dataset,
    build_twohop_dataset,
    grade_target,
)
from platos_probes.hooks import encode_item, run_batched
from platos_probes.models import DEPTH_FRACTIONS, MODELS, ModelSpec, depth_layers, load_model

log = logging.getLogger("platos_probes")


def _stack_layers(records: dict[tuple[int, str], torch.Tensor], layers: Sequence[int], pos: str) -> torch.Tensor:
    return torch.stack([records[(l, pos)] for l in layers], dim=1)  # [N, L, d]


def extract_for_model(
    model: Any,
    tok: Any,
    spec: ModelSpec,
    cache_dir: Path,
    *,
    facts_path: Path = DEFAULT_FACTS_PATH,
    device: torch.device | str = "cuda",
    batch_size: int = 64,
    max_facts: int | None = None,
    seed: int = 0,
) -> Path:
    t0 = time.time()
    out_dir = cache_dir / spec.name
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = depth_layers(spec, DEPTH_FRACTIONS)

    meta = {
        "model": spec.name,
        "hf_id": spec.hf_id,
        "family": spec.family,
        "display": spec.display,
        "n_layers": spec.n_layers,
        "hidden_size": spec.hidden_size,
        "is_hybrid": spec.is_hybrid,
        "depth_fractions": list(DEPTH_FRACTIONS),
        "layers": layers,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 1. Wikidata facts (Hazy's exact facts.jsonl)
    facts = load_facts(facts_path)
    if max_facts is not None:
        facts = facts[:max_facts]
    log.info("[%s] Extracting %d facts at layers %s...", spec.name, len(facts), layers)
    fact_items = []
    for f in facts:
        rp = render_fact(f)
        fact_items.append(encode_item(tok, rp.text, {"subj": rp.prefix}))
    f_res = run_batched(
        model, tok, fact_items,
        batch_size=batch_size, max_new_tokens=16, device=device,
        record_layers=layers, record_positions=("subj", "last"), generate=True,
    )
    f_ok = torch.tensor([grade_fact(g, f) for g, f in zip(f_res.gen_text, facts)], dtype=torch.bool)
    torch.save(
        {
            "layers": layers,
            "subj": _stack_layers(f_res.records, layers, "subj"),
            "last": _stack_layers(f_res.records, layers, "last"),
            "correct": f_ok,
            "gen_text": f_res.gen_text,
        },
        out_dir / "facts.pt",
    )
    log.info("[%s] Facts native recall: %.1f%% (%d/%d)", spec.name, 100 * f_ok.float().mean(), int(f_ok.sum()), len(facts))

    # 2. Exp 1: Working Memory datasets (2-hop, counterfactual, novel entities)
    twohop = build_twohop_dataset(facts, max_items=180, seed=seed)
    cf_items = build_counterfactual_dataset(facts, max_items=200, seed=seed)
    novel_items = build_novel_entity_dataset()

    log.info("[%s] Extracting Exp 1 WM (%d 2-hop, %d CF, %d novel)...", spec.name, len(twohop), len(cf_items), len(novel_items))
    # 2-hop
    th_bridge = run_batched(
        model, tok, [encode_item(tok, x.prompt_bridge) for x in twohop],
        batch_size=batch_size, max_new_tokens=12, device=device,
        record_layers=layers, record_positions=("last",), generate=True,
    )
    th_full = run_batched(
        model, tok, [encode_item(tok, x.prompt_twohop) for x in twohop],
        batch_size=batch_size, max_new_tokens=12, device=device,
        record_layers=layers, record_positions=("last",), generate=True,
    )
    th_direct = run_batched(
        model, tok, [encode_item(tok, x.prompt_direct_bridge) for x in twohop],
        batch_size=batch_size, max_new_tokens=12, device=device, generate=True,
    )
    th_rec = run_batched(
        model, tok, [encode_item(tok, x.prompt_recipient) for x in twohop],
        batch_size=batch_size, max_new_tokens=12, device=device, generate=True,
    )
    th_bridge_ok = torch.tensor([grade_target(g, x.bridge_country, x.bridge_aliases) for g, x in zip(th_bridge.gen_text, twohop)], dtype=torch.bool)
    th_full_ok = torch.tensor([grade_target(g, x.target_capital, x.target_aliases) for g, x in zip(th_full.gen_text, twohop)], dtype=torch.bool)
    th_direct_ok = torch.tensor([grade_target(g, x.target_capital, x.target_aliases) for g, x in zip(th_direct.gen_text, twohop)], dtype=torch.bool)
    th_rec_ok = torch.tensor([grade_target(g, x.context_capital, x.context_aliases) for g, x in zip(th_rec.gen_text, twohop)], dtype=torch.bool)

    # Counterfactual override
    cf_donor = run_batched(
        model, tok, [encode_item(tok, x.prompt_donor_cf, {"subj": x.donor_cf_subj_prefix}) for x in cf_items],
        batch_size=batch_size, max_new_tokens=12, device=device,
        record_layers=layers, record_positions=("subj", "last"), generate=True,
    )
    cf_clean = run_batched(
        model, tok, [encode_item(tok, x.prompt_donor_clean, {"subj": x.donor_clean_subj_prefix}) for x in cf_items],
        batch_size=batch_size, max_new_tokens=12, device=device,
        record_layers=layers, record_positions=("subj", "last"), generate=True,
    )
    cf_rec_diff = run_batched(
        model, tok, [encode_item(tok, x.prompt_rec_diff, {"subj": x.rec_diff_subj_prefix}) for x in cf_items],
        batch_size=batch_size, max_new_tokens=12, device=device, generate=True,
    )
    cf_donor_flipped = torch.tensor([grade_target(g, x.cf_object, x.cf_aliases) for g, x in zip(cf_donor.gen_text, cf_items)], dtype=torch.bool)
    cf_donor_true = torch.tensor([grade_target(g, x.true_object, x.true_aliases) for g, x in zip(cf_donor.gen_text, cf_items)], dtype=torch.bool)
    cf_clean_true = torch.tensor([grade_target(g, x.true_object, x.true_aliases) for g, x in zip(cf_clean.gen_text, cf_items)], dtype=torch.bool)
    cf_rec_diff_ok = torch.tensor([grade_target(g, x.ctx_object, x.ctx_aliases) for g, x in zip(cf_rec_diff.gen_text, cf_items)], dtype=torch.bool)

    # Novel fictional entities
    nov_donor = run_batched(
        model, tok, [encode_item(tok, x.prompt_donor, {"subj": x.donor_subj_prefix}) for x in novel_items],
        batch_size=batch_size, max_new_tokens=12, device=device,
        record_layers=layers, record_positions=("subj", "last"), generate=True,
    )
    nov_rec = run_batched(
        model, tok, [encode_item(tok, x.prompt_recipient, {"subj": x.recipient_subj_prefix}) for x in novel_items],
        batch_size=batch_size, max_new_tokens=12, device=device, generate=True,
    )
    nov_donor_ok = torch.tensor([grade_target(g, x.answer) for g, x in zip(nov_donor.gen_text, novel_items)], dtype=torch.bool)
    nov_rec_ok = torch.tensor([grade_target(g, x.ctx_capital, x.ctx_aliases) for g, x in zip(nov_rec.gen_text, novel_items)], dtype=torch.bool)

    torch.save(
        {
            "layers": layers,
            "twohop_bridge_last": _stack_layers(th_bridge.records, layers, "last"),
            "twohop_full_last": _stack_layers(th_full.records, layers, "last"),
            "twohop_bridge_ok": th_bridge_ok,
            "twohop_full_ok": th_full_ok,
            "twohop_direct_ok": th_direct_ok,
            "twohop_rec_ok": th_rec_ok,
            "cf_donor_subj": _stack_layers(cf_donor.records, layers, "subj"),
            "cf_donor_last": _stack_layers(cf_donor.records, layers, "last"),
            "cf_clean_subj": _stack_layers(cf_clean.records, layers, "subj"),
            "cf_clean_last": _stack_layers(cf_clean.records, layers, "last"),
            "cf_donor_flipped": cf_donor_flipped,
            "cf_donor_true": cf_donor_true,
            "cf_clean_true": cf_clean_true,
            "cf_rec_diff_ok": cf_rec_diff_ok,
            "novel_donor_subj": _stack_layers(nov_donor.records, layers, "subj"),
            "novel_donor_last": _stack_layers(nov_donor.records, layers, "last"),
            "novel_donor_ok": nov_donor_ok,
            "novel_rec_ok": nov_rec_ok,
        },
        out_dir / "wm.pt",
    )
    log.info(
        "[%s] WM native rates | 2-hop full=%.1f%% bridge=%.1f%% | CF flip=%.1f%% clean=%.1f%% | novel=%.1f%%",
        spec.name,
        100 * th_full_ok.float().mean(),
        100 * th_bridge_ok.float().mean(),
        100 * cf_donor_flipped.float().mean(),
        100 * cf_clean_true.float().mean(),
        100 * nov_donor_ok.float().mean(),
    )

    # 3. Exp 2: Procedural ICL Verbs (600 items, 5-shot and 0-shot)
    icl_items = build_icl_dataset(n_shots=5, seed=seed)
    log.info("[%s] Extracting Exp 2 ICL (%d items x 5-shot & 0-shot)...", spec.name, len(icl_items))
    icl_5 = run_batched(
        model, tok, [encode_item(tok, x.prompt_5shot) for x in icl_items],
        batch_size=max(8, batch_size // 2), max_new_tokens=10, device=device,
        record_layers=layers, record_positions=("last",), generate=True,
    )
    icl_0 = run_batched(
        model, tok, [encode_item(tok, x.prompt_0shot) for x in icl_items],
        batch_size=batch_size, max_new_tokens=10, device=device,
        record_layers=layers, record_positions=("last",), generate=True,
    )
    five_h = _stack_layers(icl_5.records, layers, "last")
    zero_h = _stack_layers(icl_0.records, layers, "last")
    icl_5_ok = torch.tensor([grade_icl(g, x) for g, x in zip(icl_5.gen_text, icl_items)], dtype=torch.bool)
    icl_0_ok = torch.tensor([grade_icl(g, x) for g, x in zip(icl_0.gen_text, icl_items)], dtype=torch.bool)
    torch.save(
        {
            "layers": layers,
            "five_shot_last": five_h,
            "zero_shot_last": zero_h,
            "delta_last": five_h - zero_h,
            "five_shot_ok": icl_5_ok,
            "zero_shot_ok": icl_0_ok,
        },
        out_dir / "icl.pt",
    )
    log.info(
        "[%s] ICL native accuracy | 5-shot=%.1f%% | 0-shot=%.1f%% | elapsed=%.1fs",
        spec.name,
        100 * icl_5_ok.float().mean(),
        100 * icl_0_ok.float().mean(),
        time.time() - t0,
    )
    return out_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS.keys()))
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--facts", default=str(DEFAULT_FACTS_PATH))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-facts", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    spec = MODELS[args.model]
    model, tok = load_model(spec, device=args.device)
    extract_for_model(
        model, tok, spec, Path(args.cache_dir),
        facts_path=Path(args.facts), device=args.device,
        batch_size=args.batch_size, max_facts=args.max_facts, seed=args.seed,
    )


if __name__ == "__main__":
    main()
