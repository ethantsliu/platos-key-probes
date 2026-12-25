"""Modern 2025-2026 ungated base model lineup, matched depth grid, and ROCm-safe HF loader."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch

log = logging.getLogger("platos_probes")

# 8 matched fractional depths covering early entity lookup (0.15-0.42),
# mid-layer procedural/2-hop resolution (0.42-0.62), and late working memory (0.62-0.85).
DEPTH_FRACTIONS: tuple[float, ...] = (0.15, 0.25, 0.33, 0.42, 0.50, 0.62, 0.75, 0.85)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    family: str
    display: str
    n_layers: int
    hidden_size: int
    release: str
    is_hybrid: bool = False
    dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "sdpa"
    boundary: str = "auto"


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in (
        ModelSpec(
            name="qwen3-8b",
            hf_id="Qwen/Qwen3-8B-Base",
            family="qwen3",
            display="Qwen3-8B-Base",
            n_layers=36,
            hidden_size=4096,
            release="2025-04",
            is_hybrid=False,
        ),
        ModelSpec(
            name="gemma4-12b",
            hf_id="google/gemma-4-12B",
            family="gemma4",
            display="Gemma-4-12B",
            n_layers=48,
            hidden_size=3840,
            release="2026-05",
            is_hybrid=False,
        ),
        ModelSpec(
            name="ministral3-8b",
            hf_id="mistralai/Ministral-3-8B-Base-2512",
            family="mistral3",
            display="Ministral-3-8B-Base",
            n_layers=34,
            hidden_size=4096,
            release="2025-12",
            is_hybrid=False,
        ),
        ModelSpec(
            name="olmo3-7b",
            hf_id="allenai/Olmo-3-1025-7B",
            family="olmo3",
            display="OLMo-3-7B",
            n_layers=32,
            hidden_size=4096,
            release="2025-10",
            is_hybrid=False,
        ),
        ModelSpec(
            name="qwen35-9b",
            hf_id="Qwen/Qwen3.5-9B-Base",
            family="qwen35",
            display="Qwen3.5-9B-Base (Hybrid)",
            n_layers=32,
            hidden_size=4096,
            release="2026-02",
            is_hybrid=True,
        ),
    )
}

MODEL_NAMES: tuple[str, ...] = tuple(MODELS.keys())
CORE_TRANSFORMER_MODELS: tuple[str, ...] = tuple(k for k, v in MODELS.items() if not v.is_hybrid)


def depth_layers(spec: ModelSpec, fractions: tuple[float, ...] = DEPTH_FRACTIONS) -> list[int]:
    """Map fractional depths to 1-indexed post-block residual layers (unique, sorted)."""
    out: list[int] = []
    for f in fractions:
        layer = max(1, min(spec.n_layers, round(f * spec.n_layers)))
        if layer not in out:
            out.append(layer)
    return out


def depth_to_layer(spec: ModelSpec, fraction: float) -> int:
    return max(1, min(spec.n_layers, round(fraction * spec.n_layers)))


def all_directed_pairs(model_names: tuple[str, ...] = MODEL_NAMES) -> list[tuple[str, str]]:
    return [(a, b) for a in model_names for b in model_names if a != b]


def _dtype_kwarg(dt: torch.dtype) -> dict[str, torch.dtype]:
    import transformers

    parts = []
    for tok in transformers.__version__.split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    key = "dtype" if tuple(parts) >= (4, 56) else "torch_dtype"
    return {key: dt}


def get_decoder_layers(model: Any) -> torch.nn.ModuleList:
    """Locate the transformer/hybrid decoder block list across CausalLM and VLM wrappers."""
    for chain in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("model", "language_model", "model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("backbone", "layers"),
    ):
        cur = model
        for attr in chain:
            cur = getattr(cur, attr, None)
        if isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
            return cur
    raise AttributeError(f"Cannot locate decoder layers on {type(model).__name__}")


def load_model(
    spec: ModelSpec,
    device: torch.device | str,
    dtype: Optional[str] = None,
) -> tuple[Any, Any]:
    """Load a frozen base model and tokenizer (handling both CausalLM and unified VLM classes)."""
    import transformers
    from transformers import AutoTokenizer

    dev = torch.device(device)
    if dtype is not None:
        dt = getattr(torch, dtype)
    elif dev.type == "cuda":
        dt = getattr(torch, spec.dtype)
    else:
        dt = torch.float32

    kw: dict[str, Any] = {}
    if spec.attn_implementation and dev.type == "cuda":
        kw["attn_implementation"] = spec.attn_implementation

    loader_names = ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM")
    model = None
    last_err: Optional[Exception] = None
    for cls_name in loader_names:
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(spec.hf_id, **_dtype_kwarg(dt), **kw)
            log.info("Loaded %s via %s", spec.hf_id, cls_name)
            break
        except Exception as exc:
            last_err = exc
            log.warning("%s failed for %s: %s", cls_name, spec.hf_id, exc)
    if model is None:
        raise RuntimeError(f"All HF loaders failed for {spec.hf_id}") from last_err

    model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Verify decoder layer discovery immediately before burning compute.
    layers = get_decoder_layers(model)
    if len(layers) != spec.n_layers:
        log.warning("%s: expected %d layers, found %d", spec.name, spec.n_layers, len(layers))

    try:
        tok = AutoTokenizer.from_pretrained(spec.hf_id)
    except Exception:
        from transformers import AutoProcessor

        proc = AutoProcessor.from_pretrained(spec.hf_id)
        tok = getattr(proc, "tokenizer", proc)

    return model, tok
