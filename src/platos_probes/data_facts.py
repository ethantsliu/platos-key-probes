"""Wikidata factual dataset loader, prompts, and grading (adapted from Hazy Research's Plato's Key, MIT/CC0)."""

from __future__ import annotations

import functools
import json
import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FACTS_PATH = REPO_ROOT / "data" / "facts.jsonl"

TEMPLATE_LEAD = "Fact: "
_TEMPLATE_BODIES: dict[str, list[str]] = {
    "place of birth": ["{subject} was born in the city of"],
    "author": ["{subject} was written by"],
    "country": ["{subject} is located in the country of"],
    "birth year": ["{subject} was born in the year"],
    "citizenship": ["{subject} is a citizen of the country of"],
    "director": ["{subject} was directed by"],
    "publication year": ["{subject} was first published in the year"],
    "death year": ["{subject} died in the year"],
    "capital": ["The capital of {subject} is"],
    "Nobel Prize year": ["{subject} was awarded the Nobel Prize in the year"],
    "father": ["The father of {subject} was named"],
    "founding year": ["{subject} was founded in the year"],
    "release year": ["{subject} was released in the year"],
    "mother": ["The mother of {subject} was named"],
    "atomic number": ["The atomic number of {subject} is"],
    "chemical symbol": ["The chemical symbol of {subject} is"],
}

RELATION_TEMPLATES: dict[str, str] = {
    rel: TEMPLATE_LEAD + bodies[0] for rel, bodies in _TEMPLATE_BODIES.items()
}

_LEADING_ARTICLES = ("the ", "a ", "an ")
PERSON_RELATIONS = frozenset({"father", "mother", "author", "director"})
GENERIC_ALIASES = frozenset(
    "lady tree papa dugout pete castor tiff tiffy fatty fellas burt federico ossie sukanta taslima "
    "alfred yang cape upland parachute terminus assumption cola liber revel monte pallet bandar wapping".split()
)
_WORD = re.compile(r"\w+", re.UNICODE)
_EXACT_PUNCT = frozenset(".,;:!?()[]{}\"'\n\u2014|")
_DASHES = ("-", "\u2013")
_CONTINUATION_WORDS = frozenset(
    "in on at and to where who which when during as from by after before with near for "
    "is was are were but while since until".split()
)
_RANGE_WORDS = frozenset({"to", "and", "or"})
_HONORIFICS = frozenset(
    "king queen emperor empress prince princess pharaoh tsar czar tsarina sultan duke duchess "
    "archduke archduchess count countess sir dame dr prof professor mr mrs ms".split()
)
_DESCRIPTOR_ENDS = frozenset(
    "author writer novelist poet playwright dramatist screenwriter director filmmaker journalist philosopher "
    "essayist named called".split()
)
_SENTENCE_STARTERS = frozenset("He She It They We I This That These Those His Her Its Their The A An There".split())


@dataclass(frozen=True)
class Fact:
    idx: int
    subject: str
    relation: str
    object: str
    aliases: tuple[str, ...] = ()
    split: str = "train"


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    prefix: str


def load_facts(path: str | Path = DEFAULT_FACTS_PATH) -> list[Fact]:
    path = Path(path)
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    recs.sort(key=lambda r: int(r["fact_id"]))
    facts: list[Fact] = []
    for r in recs:
        split = str(r.get("split", "train"))
        if split == "validation":
            split = "dev"
        facts.append(
            Fact(
                idx=int(r["fact_id"]),
                subject=str(r["subject"]).strip(),
                relation=str(r["relation"]),
                object=str(r["object"]).strip(),
                aliases=tuple(str(a) for a in (r.get("aliases") or ())),
                split=split,
            )
        )
    return facts


def split_indices(facts: Sequence[Fact]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {"train": [], "dev": [], "test": []}
    for i, f in enumerate(facts):
        out.setdefault(f.split, []).append(i)
    return out


def render_fact(fact: Fact) -> RenderedPrompt:
    tmpl = RELATION_TEMPLATES[fact.relation]
    subj = fact.subject
    head, tail = tmpl.split("{subject}")
    if head == TEMPLATE_LEAD and subj[:1].islower() and subj.lower().startswith(_LEADING_ARTICLES):
        subj = subj[0].upper() + subj[1:]
    prefix = head + subj
    return RenderedPrompt(text=prefix + tail, prefix=prefix)


@functools.lru_cache(maxsize=None)
def _fold_char(ch: str) -> str:
    d = unicodedata.normalize("NFKD", ch)
    stripped = "".join(c for c in d if not 0x300 <= ord(c) < 0x370)
    out = unicodedata.normalize("NFKC", ch if stripped == d else stripped)
    return out.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


@functools.lru_cache(maxsize=1 << 16)
def fold(s: str) -> str:
    return "".join(_fold_char(ch) for ch in s)


@functools.lru_cache(maxsize=1 << 16)
def _tokens(folded: str, casefold: bool) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        ((m.group(0).casefold() if casefold else m.group(0)), m.start(), m.end())
        for m in _WORD.finditer(folded)
    )


def _drop_article(ws: Sequence) -> Sequence:
    return ws[1:] if len(ws) > 1 and ws[0][0].lower() in ("the", "a", "an") else ws


def _drop_honorific(ws: Sequence, min_rest: int) -> Sequence:
    return ws[1:] if len(ws) > min_rest and ws[0][0].casefold() in _HONORIFICS else ws


def _variants(ws: Sequence, person: bool, min_rest: int, generation: bool = False) -> list[Sequence]:
    ws = _drop_article(ws)
    if not person:
        return [ws]
    dropped = _drop_honorific(ws, min_rest)
    out = [ws] if dropped is ws else [ws, dropped]
    if generation:
        out += [ws[k:] for k in range(1, 5) if len(ws) - k >= 2 and ws[k - 1][0].casefold() in _DESCRIPTOR_ENDS]
    return out


def _head_match(line: str, gw: Sequence, cw: Sequence, numeric: bool, own_period: bool = False) -> bool:
    n = len(cw)
    if not cw or len(gw) < n or any(g[0] != c[0] for g, c in zip(gw, cw)):
        return False
    if len(gw) == n:
        return True
    end = gw[n - 1][2]
    between = line[end : gw[n][1]]
    nxt = gw[n][0].lower()
    if own_period and between.startswith("."):
        rest = between[1:]
        rest_dash = rest.strip() in _DASHES and rest[:1].isspace() and rest[-1:].isspace()
        nxt_raw = line[gw[n][1] : gw[n][2]]
        return (
            rest_dash
            or any(ch in _EXACT_PUNCT for ch in rest)
            or nxt in _CONTINUATION_WORDS
            or nxt_raw in _SENTENCE_STARTERS
        )
    if numeric and not between.strip() and nxt in _RANGE_WORDS and len(gw) > n + 1 and gw[n + 1][0].isdigit():
        return False
    spaced_dash = between.strip() in _DASHES and between[0].isspace() and between[-1].isspace()
    if spaced_dash and numeric and nxt.isdigit():
        return False
    return spaced_dash or any(ch in _EXACT_PUNCT for ch in between) or nxt in _CONTINUATION_WORDS


def grade_candidates(generation: str, candidates: Sequence[str], *, person: bool = False) -> bool:
    line = fold(generation).lstrip().split("\n", 1)[0]
    for cand in candidates:
        short = sum(ch.isalnum() for ch in cand) <= 3
        cw_all = _tokens(fold(cand), not short)
        gw_all = _tokens(line, not short)
        numeric = cand.strip().isdigit()
        own_period = fold(cand).rstrip().endswith(".")
        for cw in _variants(cw_all, person, 2):
            for gw in _variants(gw_all, person, 1, generation=True):
                if _head_match(line, gw, cw, numeric, own_period):
                    return True
    return False


def answer_candidates(fact: Fact) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for j, c in enumerate((fact.object, *fact.aliases)):
        c = c.strip()
        if j > 0 and ((len(c) <= 3 and c.islower()) or c.casefold() in GENERIC_ALIASES):
            continue
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return tuple(out)


def grade_fact(generation: str, fact: Fact) -> bool:
    return grade_candidates(generation, answer_candidates(fact), person=(fact.relation in PERSON_RELATIONS))


def answers_overlap(a: Fact, b: Fact) -> bool:
    ca, cb = answer_candidates(a), answer_candidates(b)
    pa, pb = a.relation in PERSON_RELATIONS, b.relation in PERSON_RELATIONS
    return any(grade_candidates(g, cb, person=pb) for g in ca) or any(
        grade_candidates(g, ca, person=pa) for g in cb
    )


def build_counterfactual_contexts(
    facts: Sequence[Fact],
    rows: Sequence[int],
    pool_rows: Sequence[int],
    rec_correct: Sequence[bool],
    seed: int = 0,
) -> list[tuple[int, int]]:
    """Pair each test row with a same-relation recipient context row that B recalls cleanly with a disjoint answer."""
    by_rel: dict[str, list[int]] = defaultdict(list)
    for r in pool_rows:
        if rec_correct[r]:
            by_rel[facts[r].relation].append(r)
    rng = random.Random(f"ctx:{seed}")
    pairs: list[tuple[int, int]] = []
    for r in rows:
        f = facts[r]
        cands = [
            c
            for c in by_rel.get(f.relation, ())
            if c != r
            and facts[c].subject.lower() != f.subject.lower()
            and not answers_overlap(f, facts[c])
        ]
        if cands:
            pairs.append((r, rng.choice(cands)))
    return pairs
