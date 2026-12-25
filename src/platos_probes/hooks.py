"""ROCm-safe tokenization, residual recording, replacement & additive patching, and greedy decoding."""

from __future__ import annotations

import contextlib
import inspect
import weakref
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

import torch

from platos_probes.models import get_decoder_layers

Tensor = torch.Tensor


class TokenizerPrefixError(ValueError):
    """Raised when a prompt prefix up to a target span is not an exact token prefix."""


def _cached_tok_attr(tokenizer: Any, attr: str, compute):
    if attr in getattr(tokenizer, "__dict__", {}):
        return tokenizer.__dict__[attr]
    val = compute()
    try:
        setattr(tokenizer, attr, val)
    except Exception:
        pass
    return val


def _appends_eos(tokenizer: Any) -> bool:
    def compute() -> bool:
        eos = tokenizer.eos_token_id
        ids = tokenizer("a", add_special_tokens=True)["input_ids"]
        plain = tokenizer("a", add_special_tokens=False)["input_ids"]
        return bool(eos is not None and len(ids) > len(plain) and ids[-1] == eos)

    return _cached_tok_attr(tokenizer, "_pk_appends_eos", compute)


def adds_bos(tokenizer: Any) -> bool:
    def compute() -> bool:
        ids = list(tokenizer("a", add_special_tokens=True)["input_ids"])
        plain = list(tokenizer("a", add_special_tokens=False)["input_ids"])
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        return bool(ids) and ids[0] in special and ids[:1] != plain[:1]

    return _cached_tok_attr(tokenizer, "_pk_adds_bos", compute)


def boundary_token_id(tokenizer: Any) -> Optional[int]:
    def compute() -> Optional[int]:
        if adds_bos(tokenizer):
            return None
        for tid in (tokenizer.bos_token_id, tokenizer.eos_token_id):
            if tid is not None:
                return int(tid)
        return None

    return _cached_tok_attr(tokenizer, "_pk_boundary_token_id", compute)


def encode(tokenizer: Any, text: str) -> list[int]:
    """Encode text with consistent leading BOS/boundary token and no trailing EOS."""
    ids = list(tokenizer(text, add_special_tokens=True)["input_ids"])
    if _appends_eos(tokenizer) and ids and ids[-1] == tokenizer.eos_token_id:
        ids = ids[:-1]
    b = boundary_token_id(tokenizer)
    return ids if b is None else [b, *ids]


def pad_id(tokenizer: Any) -> int:
    for t in (tokenizer.pad_token_id, tokenizer.eos_token_id, tokenizer.bos_token_id):
        if t is not None:
            return int(t)
    return 0


def locate_prefix_end(tokenizer: Any, prefix: str, full_text: str) -> int:
    """Return final token index of `prefix` inside `full_text`, falling back cleanly on BPE merges."""
    full_ids = encode(tokenizer, full_text)
    prefix_ids = encode(tokenizer, prefix)
    if full_ids[: len(prefix_ids)] == prefix_ids and len(prefix_ids) > 1:
        return len(prefix_ids) - 1
    # Fallback: longest common prefix length if a trailing space merged across boundary
    k = 0
    limit = min(len(full_ids), len(prefix_ids))
    while k < limit and full_ids[k] == prefix_ids[k]:
        k += 1
    if k >= 2:
        return k - 1
    raise TokenizerPrefixError(f"Prefix alignment failed for {prefix!r} in {full_text!r}")


@dataclass
class EncodedItem:
    text: str
    input_ids: list[int]
    positions: dict[str, int]

    @property
    def length(self) -> int:
        return len(self.input_ids)


def encode_item(tokenizer: Any, text: str, prefix_positions: Optional[dict[str, str]] = None) -> EncodedItem:
    ids = encode(tokenizer, text)
    pos = {"last": len(ids) - 1}
    if prefix_positions:
        for name, pref in prefix_positions.items():
            pos[name] = locate_prefix_end(tokenizer, pref, text)
    return EncodedItem(text=text, input_ids=ids, positions=pos)


@dataclass
class Batch:
    input_ids: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    offsets: Tensor

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    def abs_positions(self, rel: Sequence[int]) -> Tensor:
        return self.offsets + torch.as_tensor(list(rel), dtype=torch.long, device=self.offsets.device)


def make_batch(seqs: Sequence[Sequence[int]], pad: int, device: torch.device | str) -> Batch:
    """Left-pad token sequences so every row's final token aligns at column T - 1."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s) :] = torch.as_tensor(list(s), dtype=torch.long)
        mask[i, T - len(s) :] = 1
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    offsets = torch.as_tensor([T - len(s) for s in seqs], dtype=torch.long)
    return Batch(ids.to(device), mask.to(device), pos.to(device), offsets.to(device))


def length_sorted_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def _get_hidden(output: Any) -> Tensor:
    if isinstance(output, Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError(f"Expected Tensor or tuple layer output, got {type(output).__name__}")


def _set_hidden(output: Any, h: Tensor) -> Any:
    if isinstance(output, Tensor):
        return h
    if isinstance(output, tuple):
        return (h, *output[1:])
    raise TypeError(f"Expected Tensor or tuple layer output, got {type(output).__name__}")


class _HookContext(contextlib.AbstractContextManager):
    def __init__(self) -> None:
        self.handles: list[Any] = []

    def __enter__(self):
        try:
            self._attach()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _attach(self) -> None:
        raise NotImplementedError

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


class ActivationRecorder(_HookContext):
    """Record float32 residual states at multiple post-block layers and positions during prefill."""

    def __init__(
        self,
        model: Any,
        layers: Iterable[int],
        positions: dict[str, Tensor],
        seq_len: int,
    ) -> None:
        super().__init__()
        self.model = model
        self.layers = list(layers)
        self.positions = positions
        self.seq_len = seq_len
        self.records: dict[tuple[int, str], Tensor] = {}

    def _attach(self) -> None:
        blocks = get_decoder_layers(self.model)
        for layer in self.layers:
            if not 1 <= layer <= len(blocks):
                raise ValueError(f"Layer {layer} out of range 1..{len(blocks)}")
            block = blocks[layer - 1]
            self.handles.append(block.register_forward_hook(self._make_hook(layer)))

    def _make_hook(self, layer: int):
        def fn(_module, _args, output):
            h = _get_hidden(output)
            if h.shape[1] != self.seq_len:
                return None
            rows = torch.arange(h.shape[0], device=h.device)
            for pname, pos in self.positions.items():
                x = h[rows, pos.to(h.device)].detach().float()
                self.records[(layer, pname)] = x.cpu()
            return None

        return fn


class ActivationPatcher(_HookContext):
    """Patch one token's residual state per row during prefill (replace or additive)."""

    def __init__(
        self,
        model: Any,
        layer: int,
        positions: Tensor,
        values: Tensor,
        seq_len: int,
        mode: str = "replace",
        alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if mode not in ("replace", "add"):
            raise ValueError(f"Unsupported patch mode {mode!r}")
        self.model = model
        self.layer = layer
        self.positions = positions
        self.values = values
        self.seq_len = seq_len
        self.mode = mode
        self.alpha = float(alpha)
        self.n_applied = 0

    def _attach(self) -> None:
        blocks = get_decoder_layers(self.model)
        if not 1 <= self.layer <= len(blocks):
            raise ValueError(f"Layer {self.layer} out of range 1..{len(blocks)}")
        self.handles.append(blocks[self.layer - 1].register_forward_hook(self._hook))

    def _hook(self, _module, _args, output):
        h = _get_hidden(output)
        if h.shape[1] != self.seq_len:
            return None
        h_new = h.clone()
        rows = torch.arange(h.shape[0], device=h.device)
        pos = self.positions.to(h.device)
        val = self.values.to(device=h.device, dtype=h.dtype)
        if self.mode == "replace":
            h_new[rows, pos] = val
        else:
            h_new[rows, pos] = h_new[rows, pos] + (self.alpha * val)
        self.n_applied += 1
        return _set_hidden(output, h_new)


_STOP_CACHE: dict[tuple[int, int], tuple[Any, Tensor]] = {}


def stop_token_mask(tokenizer: Any, vocab_size: int) -> Tensor:
    key = (id(tokenizer), int(vocab_size))
    hit = _STOP_CACHE.get(key)
    if hit is not None and hit[0]() is tokenizer:
        return hit[1]
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    n_tok = min(vocab_size, len(tokenizer))
    for i in range(n_tok):
        try:
            if "\n" in tokenizer.decode([i]):
                mask[i] = True
        except Exception:
            pass
    eos = tokenizer.eos_token_id
    if eos is not None and eos < vocab_size:
        mask[eos] = True
    try:
        ref = weakref.ref(tokenizer, lambda _r, k=key: _STOP_CACHE.pop(k, None))
    except TypeError:
        ref = lambda t=tokenizer: t
    _STOP_CACHE[key] = (ref, mask)
    return mask


def _forward_logits(model: Any, kwargs: dict[str, Any]):
    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)


def _cache_kwarg_name(model: Any) -> str:
    try:
        params = inspect.signature(model.forward).parameters
        if "cache" in params:
            return "cache"
    except Exception:
        pass
    return "past_key_values"


def _get_out_cache(out: Any) -> Any:
    c = getattr(out, "cache", None)
    return c if c is not None else getattr(out, "past_key_values", None)


@torch.no_grad()
def greedy_generate(
    model: Any,
    batch: Batch,
    max_new_tokens: int,
    stop_mask: Optional[Tensor] = None,
    prefill_hooks: Sequence[contextlib.AbstractContextManager] = (),
) -> Tensor:
    """Greedy KV-cached generation with prefill-only hooks (ROCm & hybrid-cache safe)."""
    cache_key = _cache_kwarg_name(model)
    with contextlib.ExitStack() as stack:
        for h in prefill_hooks:
            stack.enter_context(h)
        out = _forward_logits(
            model,
            dict(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids,
                use_cache=True,
            ),
        )
    logits = out.logits[:, -1].float()
    past = _get_out_cache(out)
    mask, pos = batch.attention_mask, batch.position_ids[:, -1:]
    toks: list[Tensor] = []
    done = torch.zeros(batch.input_ids.shape[0], dtype=torch.bool, device=logits.device)
    for step in range(max_new_tokens):
        nxt = logits.argmax(-1)
        toks.append(nxt)
        if stop_mask is not None:
            done |= stop_mask.to(nxt.device)[nxt.clamp(max=stop_mask.numel() - 1)]
            if bool(done.all()):
                break
        if step == max_new_tokens - 1:
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        pos = pos + 1
        step_kw = dict(
            input_ids=nxt[:, None],
            attention_mask=mask,
            position_ids=pos,
            use_cache=True,
        )
        step_kw[cache_key] = past
        out = _forward_logits(model, step_kw)
        logits, past = out.logits[:, -1].float(), _get_out_cache(out)
    return torch.stack(toks, dim=1)


@dataclass
class RunResult:
    gen_text: list[str]
    records: dict[tuple[int, str], Tensor]


@torch.no_grad()
def run_batched(
    model: Any,
    tokenizer: Any,
    items: Sequence[EncodedItem],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 16,
    device: torch.device | str = "cuda",
    record_layers: Sequence[int] = (),
    record_positions: Sequence[str] = ("last",),
    patch_layer: Optional[int] = None,
    patch_position: str = "last",
    patch_values: Optional[Tensor] = None,
    patch_mode: str = "replace",
    patch_alpha: float = 1.0,
    generate: bool = True,
) -> RunResult:
    """Run batched prefill (+ optional greedy decode, recording, and patching)."""
    n = len(items)
    if n == 0:
        return RunResult(gen_text=[], records={})
    pad = pad_id(tokenizer)
    vocab = getattr(getattr(model, "config", None), "vocab_size", None) or len(tokenizer)
    # For VLM configs, vocab_size may live under text_config
    tc = getattr(getattr(model, "config", None), "text_config", None)
    if tc is not None and getattr(tc, "vocab_size", None):
        vocab = int(tc.vocab_size)
    smask = stop_token_mask(tokenizer, int(vocab)) if generate else None

    batches = length_sorted_batches([it.length for it in items], batch_size)
    gen_text = [""] * n
    rec_chunks: dict[tuple[int, str], list[tuple[list[int], Tensor]]] = {
        (layer, pname): [] for layer in record_layers for pname in record_positions
    }

    for idxs in batches:
        sub = [items[i] for i in idxs]
        batch = make_batch([it.input_ids for it in sub], pad=pad, device=device)
        hooks: list[contextlib.AbstractContextManager] = []

        rec = None
        if record_layers:
            pos_map = {
                pname: batch.abs_positions([it.positions[pname] for it in sub])
                for pname in record_positions
            }
            rec = ActivationRecorder(model, record_layers, pos_map, seq_len=batch.seq_len)
            hooks.append(rec)

        if patch_layer is not None and patch_values is not None:
            p_pos = batch.abs_positions([it.positions[patch_position] for it in sub])
            p_val = patch_values[idxs]
            hooks.append(
                ActivationPatcher(
                    model,
                    layer=patch_layer,
                    positions=p_pos,
                    values=p_val,
                    seq_len=batch.seq_len,
                    mode=patch_mode,
                    alpha=patch_alpha,
                )
            )

        if generate:
            out_ids = greedy_generate(model, batch, max_new_tokens=max_new_tokens, stop_mask=smask, prefill_hooks=hooks)
            for row_i, orig_i in enumerate(idxs):
                toks = out_ids[row_i].tolist()
                # Trim at first stop token
                trimmed: list[int] = []
                for tid in toks:
                    trimmed.append(tid)
                    if smask is not None and tid < smask.numel() and bool(smask[tid]):
                        break
                gen_text[orig_i] = tokenizer.decode(trimmed, skip_special_tokens=True)
        else:
            with contextlib.ExitStack() as stack:
                for h in hooks:
                    stack.enter_context(h)
                _forward_logits(
                    model,
                    dict(
                        input_ids=batch.input_ids,
                        attention_mask=batch.attention_mask,
                        position_ids=batch.position_ids,
                        use_cache=False,
                    ),
                )

        if rec is not None:
            for k, tensor in rec.records.items():
                rec_chunks[k].append((idxs, tensor))

    records: dict[tuple[int, str], Tensor] = {}
    for k, parts in rec_chunks.items():
        if not parts:
            continue
        d = parts[0][1].shape[-1]
        full = torch.empty((n, d), dtype=torch.float32)
        for idxs, t in parts:
            full[idxs] = t
        records[k] = full
    return RunResult(gen_text=gen_text, records=records)
