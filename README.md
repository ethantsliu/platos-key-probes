# Plato's Key Probes: Static Entity Dictionary vs. Working Memory & Procedural Verbs

Does [Plato's Key](https://arxiv.org/abs/2612.33762) align a universal coordinate frame for LLM *thought* (in-context working memory + procedural algorithms), or mostly a shared *static noun dictionary*?

This repository runs three tightly coupled causal experiments across **5 modern 2025–2026 ungated base models** (4 pure Transformers across 4 independent labs + 1 hybrid Gated DeltaNet model, **20 directed cross-family pairs**):

- `Qwen/Qwen3-8B-Base` (Alibaba Qwen3, dense Transformer)
- `google/gemma-4-12B` (Google Gemma 4, `d=3840`)
- `mistralai/Ministral-3-8B-Base-2512` (Mistral 3)
- `allenai/Olmo-3-1025-7B` (AllenAI OLMo 3)
- `Qwen/Qwen3.5-9B-Base` (Alibaba Qwen3.5, 3:1 Gated DeltaNet + Attention hybrid)

## Experiments

1. **Exp 0 — Factual Anchor (`exp_facts.py`):** Reproduces Hazy Research's exact closed-form `PlatosKey` (`float64` Procrustes, entity-disjoint Wikidata splits, within-model ceiling, and all 4 negative controls: `unrotated`, `random_orth`, `shuffled`, `wrong_donor`) across 8 matched fractional depths (`0.15` to `0.85`).
2. **Exp 1 — Static Entity Pointer vs. Live Working Memory (`exp_working_mem.py`):**
   - **1a. Unverbalized 2-hop latent entity transplant:** Prompt Donor A with `"The country where the Eiffel Tower is located"` (`"France"` never appears) and patch mapped state into Recipient B's `"The capital of Germany is"`.
   - **1b. 3-way in-context counterfactual override:** Tell Donor A `"In a fictional world, the capital of France is Tokyo"` and patch into clean Recipient B's `"The capital of Germany is"`. Cleanly separates *patch ignored* (`"Berlin"`), *static entity pointer only* (`"Paris"`), and *working memory transferred* (`"Tokyo"`), swept across both `subj` and `last` tokens at all 8 depths.
   - **1c. Novel fictional bindings:** Made-up entities (`"Zorblax"`) with zero pretrained prior, split between real-world answers (`"Tokyo"`) and novel answers (`"Mivlor"`).
3. **Exp 2 — Nouns vs. Verbs (`exp_icl_verbs.py`):**
   - 12 procedural ICL tasks (50 items/task = 600 items) patched zero-shot via additive task vectors (`5-shot - 0-shot`).
   - Full **2×2 cross-domain matrix** ($R_{\text{facts}} \leftrightarrow R_{\text{ops}}$, including scale-matched $R_{\text{facts}}$), **3-fold leave-4-tasks-out unseen verbs**, and nullspace-free **subspace geometry diagnostics** (mapped cosine agreement on held-out vectors + principal angles).

## Quickstart

### Local unit tests (no GPU needed)
```bash
uv run --with pytest pytest -q
```

### Run on 8× AMD MI355X (National Compute Public Research)
```bash
git clone https://github.com/ethantsliu/platos-key-probes.git
cd platos-key-probes
bash scripts/run_mi355x.sh
```

## Attribution
Factual triples in `data/facts.jsonl` (Wikidata CC0 1.0) and the canonical `PlatosKey` formulation follow [HazyResearch/platos-key](https://github.com/HazyResearch/platos-key) (MIT license).
