"""Comprehensive local unit & end-to-end tests (zero GPU spend)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from platos_probes.data_facts import (
    DEFAULT_FACTS_PATH,
    build_counterfactual_contexts,
    grade_fact,
    load_facts,
    render_fact,
    split_indices,
)
from platos_probes.data_icl import TASK_FOLDS, build_icl_dataset, grade_icl
from platos_probes.data_wm import (
    build_counterfactual_dataset,
    build_novel_entity_dataset,
    build_twohop_dataset,
    grade_target,
)
from platos_probes.exp_extract import extract_for_model
from platos_probes.exp_facts import eval_factual_transfer_for_recipient
from platos_probes.exp_icl_verbs import eval_icl_verbs_for_recipient
from platos_probes.exp_working_mem import eval_working_memory_for_recipient
from platos_probes.hooks import ActivationPatcher, ActivationRecorder, encode_item, run_batched
from platos_probes.maps import (
    PCAProcrustes,
    PlatosKey,
    RandomOrthMap,
    ShuffledKeyMap,
    UnrotatedMap,
    drop_outlier_rows,
    haar_orthogonal,
    subspace_geometry_report,
)
from platos_probes.models import DEPTH_FRACTIONS, MODELS, ModelSpec, depth_layers, get_decoder_layers
from platos_probes.summarize import summarize_results


# ---------------------------------------------------------------------------
# 1. Exact Plato's Key Math & Geometry Tests
# ---------------------------------------------------------------------------

def test_platos_key_recovers_exact_orthogonal_map():
    g = torch.Generator().manual_seed(42)
    # 1. Equal-width (4096 -> 4096) and expanding-width (3840 -> 4096): exact recovery!
    for d_in, d_out in ((24, 24), (24, 32)):
        X = torch.randn(300, d_in, generator=g, dtype=torch.float64)
        R_true = haar_orthogonal(d_in, d_out, seed=7)
        mu_b = torch.randn(d_out, generator=g, dtype=torch.float64) * 3.0
        s_true = 1.75
        Y = mu_b + s_true * (X @ R_true)

        key = PlatosKey().fit(X, Y)
        Y_hat = key.transform(X).double()
        err = (Y_hat - Y).norm() / Y.norm()
        assert err < 1e-5, f"({d_in}->{d_out}) Relative reconstruction error too large: {err}"

        # Verify differential map transform_delta matches transform(x1) - transform(x2)
        x1, x2 = X[:10], X[10:20]
        diff_direct = key.transform(x1) - key.transform(x2)
        diff_delta = key.transform_delta(x1 - x2)
        assert torch.allclose(diff_direct, diff_delta, atol=1e-4)

    # 2. Contracting-width (4096 -> 3840) when X lies in the aligned subspace: exact recovery!
    R_down = haar_orthogonal(32, 24, seed=11)
    Z_sub = torch.randn(300, 24, generator=g, dtype=torch.float64)
    X_sub = Z_sub @ R_down.T  # lies in 24-dim row space of R_down
    Y_down = 2.0 + 1.5 * (X_sub @ R_down)
    key_down = PlatosKey().fit(X_sub, Y_down)
    err_down = (key_down.transform(X_sub).double() - Y_down).norm() / Y_down.norm()
    assert err_down < 1e-5, f"(32->24 subspace) error too large: {err_down}"


def test_negative_controls_and_outlier_drop():
    g = torch.Generator().manual_seed(1)
    X = torch.randn(200, 16, generator=g)
    R_true = haar_orthogonal(16, 16, seed=3).float()
    Y = X @ R_true
    # Inject 1 extreme outlier row
    X_out = X.clone()
    X_out[5] = 500.0
    keep, meta = drop_outlier_rows(X_out, Y)
    assert 5 not in keep
    assert meta["n_dropped"] >= 1

    # Negative controls must perform much worse than PlatosKey
    pk = PlatosKey().fit(X, Y)
    unrot = UnrotatedMap().fit(X, Y)
    rand = RandomOrthMap(seed=0).fit(X, Y)
    shuf = ShuffledKeyMap(seed=0).fit(X, Y)
    pca = PCAProcrustes(rank=8).fit(X, Y)

    err_pk = (pk.transform(X) - Y).norm()
    assert err_pk < 1e-3
    assert (unrot.transform(X) - Y).norm() > 0.5 * Y.norm()
    assert (rand.transform(X) - Y).norm() > 0.5 * Y.norm()
    assert (shuf.transform(X) - Y).norm() > 0.5 * Y.norm()
    assert (pca.transform(X) - Y).norm() < Y.norm()


def test_subspace_geometry_report_nullspace_free():
    g = torch.Generator().manual_seed(9)
    # Two orthogonal maps that AGREE on a 16-D fact subspace but DISAGREE on a disjoint 16-D verb subspace!
    d = 48
    U_f = torch.zeros(d, 16, dtype=torch.float64)
    U_f[:16, :] = torch.eye(16, dtype=torch.float64)
    U_o = torch.zeros(d, 16, dtype=torch.float64)
    U_o[16:32, :] = torch.eye(16, dtype=torch.float64)

    Xf = torch.randn(120, 16, generator=g, dtype=torch.float64) @ U_f.T
    Xo = torch.randn(120, 16, generator=g, dtype=torch.float64) @ U_o.T

    R_shared = haar_orthogonal(16, 16, seed=11)
    R_ops_diff = haar_orthogonal(16, 16, seed=99)

    R_f_true = torch.eye(d, dtype=torch.float64)
    R_f_true[:16, :16] = R_shared
    R_o_true = torch.eye(d, dtype=torch.float64)
    R_o_true[:16, :16] = R_shared
    R_o_true[16:32, 16:32] = R_ops_diff

    kf = PlatosKey().fit(Xf, Xf @ R_f_true)
    ko = PlatosKey().fit(Xo, Xo @ R_o_true)

    rep = subspace_geometry_report(kf, ko, Xf, Xo, Y_facts_test=Xf @ R_f_true, Y_ops_test=Xo @ R_o_true, ks=(8, 16))
    # Disjoint donor subspaces -> principal angle ~ 90 degrees!
    assert rep["donor_subspace_principal_angles"]["16"]["mean_angle_deg"] > 80.0
    assert rep["facts_true_cos_by_R_facts"] > 0.99
    assert rep["ops_true_cos_by_R_ops"] > 0.99
    assert rep["ops_true_cos_by_R_facts"] < 0.35


# ---------------------------------------------------------------------------
# 2. Dataset Integrity & Zero-Leakage Checks
# ---------------------------------------------------------------------------

def test_facts_dataset_and_grading():
    facts = load_facts(DEFAULT_FACTS_PATH)
    assert len(facts) == 8800
    sp = split_indices(facts)
    assert len(sp["train"]) > 5000 and len(sp["dev"]) > 1000 and len(sp["test"]) > 1000
    f_cap = next(f for f in facts if f.relation == "capital")
    rp = render_fact(f_cap)
    assert rp.text.startswith(rp.prefix)
    assert grade_fact(f" {f_cap.object}.\nNext line", f_cap)
    assert not grade_fact(" TotallyWrongAnswer", f_cap)


def test_working_memory_datasets_zero_leakage():
    facts = load_facts(DEFAULT_FACTS_PATH)
    th = build_twohop_dataset(facts, max_items=180, seed=0)
    assert len(th) >= 120
    for item in th:
        # Bridge country name must NEVER leak inside entity or prompts!
        assert item.bridge_country.lower() not in item.entity.lower(), f"Leak: {item}"
        assert item.target_capital.lower() not in item.entity.lower(), f"Leak: {item}"
        assert item.context_country.lower() != item.bridge_country.lower()
        assert item.prompt_recipient.startswith(item.recipient_subj_prefix)

    cf = build_counterfactual_dataset(facts, max_items=200, seed=0)
    assert len(cf) >= 150
    for item in cf:
        assert item.cf_object.lower() != item.true_object.lower()
        assert item.ctx_object.lower() != item.true_object.lower()
        assert item.ctx_object.lower() != item.cf_object.lower()
        assert item.prompt_donor_cf.startswith(item.donor_cf_subj_prefix)
        assert item.prompt_rec_diff.startswith(item.rec_diff_subj_prefix)

    nov = build_novel_entity_dataset()
    assert len(nov) == 120
    assert sum(not x.is_fake_answer for x in nov) == 60
    assert sum(x.is_fake_answer for x in nov) == 60
    assert grade_target(" Tokyo, which is...", "Tokyo")


def test_icl_dataset_integrity_and_folds():
    items = build_icl_dataset(n_shots=5, seed=0)
    assert len(items) == 600
    tasks = {x.task for x in items}
    assert len(tasks) == 12
    assert len(TASK_FOLDS) == 3
    for it in items:
        assert f"Q: {it.inp}\nA:" in it.prompt_5shot
        assert it.prompt_0shot == f"Q: {it.inp}\nA:"
        # Query input must NOT appear as a demo line before the final query
        demos_only = it.prompt_5shot[: -len(it.prompt_0shot)]
        assert f"Q: {it.inp}\n" not in demos_only
        assert grade_icl(" " + it.target + "\n", it)
        if it.case_sensitive:
            assert not grade_icl(" " + it.target.swapcase(), it)


# ---------------------------------------------------------------------------
# 3. End-to-End Pipeline Smoke Test on Tiny Dummy Models (CausalLM & VLM Wrappers)
# ---------------------------------------------------------------------------

class _DummyTokenizer:
    def __init__(self):
        self.vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "\n": 3}
        self.inv = {0: "<bos>", 1: "<eos>", 2: "<pad>", 3: "\n"}
        self.bos_token_id = 0
        self.eos_token_id = 1
        self.pad_token_id = 2
        self.all_special_ids = [0, 1, 2]

    def _id(self, tok: str) -> int:
        if tok not in self.vocab:
            idx = len(self.vocab)
            self.vocab[tok] = idx
            self.inv[idx] = tok
        return self.vocab[tok]

    def __len__(self) -> int:
        return max(512, len(self.vocab))

    def __call__(self, text: str, add_special_tokens: bool = True):
        # Simple deterministic char/word tokenizer preserving exact prefix alignment
        parts = text.split(" ") if text else []
        ids = [self._id(p) for p in parts if p]
        if add_special_tokens:
            ids = [self.bos_token_id, *ids]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        toks = []
        for i in ids:
            if skip_special_tokens and i in self.all_special_ids:
                continue
            toks.append(self.inv.get(int(i), "tok"))
        return " ".join(toks)


class _DummyBlock(nn.Module):
    def __init__(self, d: int, return_tuple: bool = False):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)
        self.return_tuple = return_tuple

    def forward(self, h: torch.Tensor):
        out = h + 0.05 * torch.tanh(self.lin(h))
        return (out, None) if self.return_tuple else out


class _DummyLM(nn.Module):
    def __init__(self, vocab_size: int = 1024, d: int = 24, n_layers: int = 8, vlm_wrap: bool = False):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size)
        self.emb = nn.Embedding(vocab_size, d)
        blocks = nn.ModuleList([_DummyBlock(d, return_tuple=(i % 2 == 0)) for i in range(n_layers)])
        if vlm_wrap:
            # Mimic Gemma4 / Qwen3.5 / Mistral3 nested language_model wrapper!
            self.model = SimpleNamespace(language_model=SimpleNamespace(layers=blocks))
        else:
            self.model = SimpleNamespace(layers=blocks)
        self.blocks = blocks
        self.head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False, logits_to_keep=None):
        h = self.emb(input_ids % self.emb.num_embeddings)
        for blk in self.blocks:
            out = blk(h)
            h = out[0] if isinstance(out, tuple) else out
        logits = self.head(h)
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:]
        return SimpleNamespace(logits=logits, past_key_values=(torch.zeros(1),))


def test_hooks_replace_and_add_on_vlm_and_causallm():
    tok = _DummyTokenizer()
    m_causal = _DummyLM(d=24, n_layers=8, vlm_wrap=False).eval()
    m_vlm = _DummyLM(d=16, n_layers=8, vlm_wrap=True).eval()
    assert len(get_decoder_layers(m_causal)) == 8
    assert len(get_decoder_layers(m_vlm)) == 8

    items = [encode_item(tok, "Fact: The capital of France is", {"subj": "Fact: The capital of France"})]
    base = run_batched(m_vlm, tok, items, batch_size=2, max_new_tokens=3, device="cpu",
                       record_layers=[2, 4, 6], record_positions=("subj", "last"))
    assert (4, "subj") in base.records and base.records[(4, "subj")].shape == (1, 16)

    # Test both replace and add patch hooks execute cleanly without error
    delta = torch.ones((1, 16)) * 2.5
    r_rep = run_batched(m_vlm, tok, items, batch_size=2, max_new_tokens=3, device="cpu",
                        patch_layer=4, patch_position="subj", patch_values=delta, patch_mode="replace")
    r_add = run_batched(m_vlm, tok, items, batch_size=2, max_new_tokens=3, device="cpu",
                        patch_layer=4, patch_position="last", patch_values=delta, patch_mode="add", patch_alpha=1.0)
    assert len(r_rep.gen_text) == 1 and len(r_add.gen_text) == 1


def test_end_to_end_pipeline_tiny_models(tmp_path: Path):
    """Run Stage 1 (extract) + Exp 0 + Exp 1 + Exp 2 + summarize on two tiny cross-width models."""
    tok = _DummyTokenizer()
    spec_a = ModelSpec("dummy-a", "dummy/a", "famA", "DummyA", n_layers=8, hidden_size=24, release="2026-01", is_hybrid=False)
    spec_b = ModelSpec("dummy-b", "dummy/b", "famB", "DummyB", n_layers=8, hidden_size=16, release="2026-05", is_hybrid=True)
    m_a = _DummyLM(d=24, n_layers=8, vlm_wrap=False).eval()
    m_b = _DummyLM(d=16, n_layers=8, vlm_wrap=True).eval()

    cache_dir = tmp_path / "cache"
    res_dir = tmp_path / "results"
    extract_for_model(m_a, tok, spec_a, cache_dir, device="cpu", batch_size=16, max_facts=60, seed=0)
    extract_for_model(m_b, tok, spec_b, cache_dir, device="cpu", batch_size=16, max_facts=60, seed=0)

    # Mark native flags True so eligibility filters exercise the full eval codepaths on dummy models!
    for name in ("dummy-a", "dummy-b"):
        fp = cache_dir / name / "facts.pt"
        d = torch.load(fp, weights_only=False)
        d["correct"] = torch.ones_like(d["correct"])
        torch.save(d, fp)

        wp = cache_dir / name / "wm.pt"
        w = torch.load(wp, weights_only=False)
        for k in ("twohop_bridge_ok", "twohop_full_ok", "twohop_direct_ok", "twohop_rec_ok",
                  "cf_donor_flipped", "cf_clean_true", "cf_rec_diff_ok", "novel_donor_ok", "novel_rec_ok"):
            w[k] = torch.ones_like(w[k])
        torch.save(w, wp)

        ip = cache_dir / name / "icl.pt"
        ic = torch.load(ip, weights_only=False)
        ic["five_shot_ok"] = torch.ones_like(ic["five_shot_ok"])
        torch.save(ic, ip)

    r0 = eval_factual_transfer_for_recipient(m_b, tok, spec_b, [spec_a], cache_dir, res_dir,
                                             device="cpu", batch_size=16, max_dev_rows=8, max_test_rows=10, seed=0)
    r1 = eval_working_memory_for_recipient(m_b, tok, spec_b, [spec_a], cache_dir, res_dir,
                                           device="cpu", batch_size=16, seed=0)
    r2 = eval_icl_verbs_for_recipient(m_b, tok, spec_b, [spec_a], cache_dir, res_dir,
                                      device="cpu", batch_size=16, max_fact_test=10, seed=0)

    assert len(r0) == 1 and len(r1) == 1 and len(r2) == 1
    summary = summarize_results(res_dir)
    assert "all_pairs" in summary["exp0_facts"]
    assert "all_pairs" in summary["exp1_working_memory"]
    assert "all_pairs" in summary["exp2_icl_verbs"]
    assert (res_dir / "summary.json").exists()
    # Verify scale-matched R_facts verb metric is present
    assert "R_facts_last_ops_scale" in summary["exp2_icl_verbs"]["all_pairs"]["verb_accs_at_within_peak_med"]
