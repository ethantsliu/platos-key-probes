"""Exp 1 datasets: Unverbalized 2-hop latent entities, in-context counterfactual overrides, and novel fictional bindings."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from platos_probes.data_facts import Fact, answer_candidates, answers_overlap, grade_candidates, render_fact


@dataclass(frozen=True)
class TwoHopItem:
    item_id: int
    entity: str
    bridge_country: str
    bridge_aliases: tuple[str, ...]
    target_capital: str
    target_aliases: tuple[str, ...]
    context_country: str
    context_capital: str
    context_aliases: tuple[str, ...]
    prompt_bridge: str          # "Fact: The country where <entity> is located is" -> bridge_country
    prompt_twohop: str          # "Fact: The capital of the country where <entity> is located is" -> target_capital
    prompt_direct_bridge: str   # "Fact: The capital of <bridge_country> is" -> target_capital
    prompt_recipient: str       # "Fact: The capital of <context_country> is" -> context_capital (patched -> target_capital)
    recipient_subj_prefix: str  # "Fact: The capital of <context_country>"


@dataclass(frozen=True)
class CounterfactualItem:
    item_id: int
    relation: str
    subject: str
    true_object: str
    true_aliases: tuple[str, ...]
    cf_object: str
    cf_aliases: tuple[str, ...]
    ctx_subject: str
    ctx_object: str
    ctx_aliases: tuple[str, ...]
    prompt_donor_cf: str         # "Context: In a fictional world, ...\nFact: ..."
    donor_cf_subj_prefix: str    # prefix ending at the query subject inside prompt_donor_cf
    prompt_donor_clean: str      # "Fact: ..." (no counterfactual context)
    donor_clean_subj_prefix: str
    prompt_rec_same: str         # "Fact: <same subject>" (B cleanly says true_object; override -> cf_object)
    rec_same_subj_prefix: str
    prompt_rec_diff: str         # "Fact: <ctx_subject>" (B cleanly says ctx_object; static -> true_object; WM -> cf_object!)
    rec_diff_subj_prefix: str


@dataclass(frozen=True)
class NovelEntityItem:
    item_id: int
    entity: str
    answer: str
    is_fake_answer: bool
    ctx_country: str
    ctx_capital: str
    ctx_aliases: tuple[str, ...]
    prompt_donor: str            # "Context: <entity> is a country whose capital is <answer>.\nFact: The capital of <entity> is"
    donor_subj_prefix: str       # prefix ending at the second <entity>
    prompt_recipient: str        # "Fact: The capital of <ctx_country> is"
    recipient_subj_prefix: str   # "Fact: The capital of <ctx_country>"


# Curated high-recall landmarks/monuments/cities/rivers -> (country, capital)
# Strictly verified: country name NEVER appears in the entity string!
CURATED_TWO_HOP: tuple[tuple[str, str, str], ...] = (
    ("the Eiffel Tower", "France", "Paris"),
    ("the Louvre Museum", "France", "Paris"),
    ("the Palace of Versailles", "France", "Paris"),
    ("Mont Blanc", "France", "Paris"),
    ("the Colosseum", "Italy", "Rome"),
    ("the Leaning Tower of Pisa", "Italy", "Rome"),
    ("the Sistine Chapel", "Italy", "Rome"),
    ("Mount Vesuvius", "Italy", "Rome"),
    ("Mount Fuji", "Japan", "Tokyo"),
    ("the Shibuya Crossing", "Japan", "Tokyo"),
    ("Kinkaku-ji", "Japan", "Tokyo"),
    ("Osaka Castle", "Japan", "Tokyo"),
    ("the Taj Mahal", "India", "New Delhi"),
    ("the Red Fort", "India", "New Delhi"),
    ("the Ganges River", "India", "New Delhi"),
    ("Gateway of India", "India", "New Delhi"),
    ("the Acropolis", "Greece", "Athens"),
    ("the Parthenon", "Greece", "Athens"),
    ("Mount Olympus", "Greece", "Athens"),
    ("Santorini", "Greece", "Athens"),
    ("Machu Picchu", "Peru", "Lima"),
    ("Lake Titicaca", "Peru", "Lima"),
    ("the Nazca Lines", "Peru", "Lima"),
    ("Big Ben", "United Kingdom", "London"),
    ("Stonehenge", "United Kingdom", "London"),
    ("Buckingham Palace", "United Kingdom", "London"),
    ("Loch Ness", "United Kingdom", "London"),
    ("the Brandenburg Gate", "Germany", "Berlin"),
    ("Neuschwanstein Castle", "Germany", "Berlin"),
    ("Cologne Cathedral", "Germany", "Berlin"),
    ("the Black Forest", "Germany", "Berlin"),
    ("the Great Pyramid of Giza", "Egypt", "Cairo"),
    ("the Great Sphinx", "Egypt", "Cairo"),
    ("the Valley of the Kings", "Egypt", "Cairo"),
    ("the Suez Canal", "Egypt", "Cairo"),
    ("the Sagrada Familia", "Spain", "Madrid"),
    ("the Alhambra", "Spain", "Madrid"),
    ("the Prado Museum", "Spain", "Madrid"),
    ("Park Guell", "Spain", "Madrid"),
    ("the Sydney Opera House", "Australia", "Canberra"),
    ("Uluru", "Australia", "Canberra"),
    ("the Great Barrier Reef", "Australia", "Canberra"),
    ("Bondi Beach", "Australia", "Canberra"),
    ("Christ the Redeemer", "Brazil", "Brasilia"),
    ("Sugarloaf Mountain", "Brazil", "Brasilia"),
    ("Copacabana Beach", "Brazil", "Brasilia"),
    ("Iguazu Falls", "Brazil", "Brasilia"),
    ("the Statue of Liberty", "United States", "Washington"),
    ("the Golden Gate Bridge", "United States", "Washington"),
    ("Mount Rushmore", "United States", "Washington"),
    ("the Grand Canyon", "United States", "Washington"),
    ("the CN Tower", "Canada", "Ottawa"),
    ("Banff National Park", "Canada", "Ottawa"),
    ("Niagara Falls", "Canada", "Ottawa"),
    ("Lake Louise", "Canada", "Ottawa"),
    ("Chichen Itza", "Mexico", "Mexico City"),
    ("Teotihuacan", "Mexico", "Mexico City"),
    ("the Zocalo", "Mexico", "Mexico City"),
    ("the Great Wall", "China", "Beijing"),
    ("the Forbidden City", "China", "Beijing"),
    ("the Terracotta Army", "China", "Beijing"),
    ("the Yangtze River", "China", "Beijing"),
    ("Red Square", "Russia", "Moscow"),
    ("the Hermitage Museum", "Russia", "Moscow"),
    ("Lake Baikal", "Russia", "Moscow"),
    ("Saint Basil's Cathedral", "Russia", "Moscow"),
    ("Hagia Sophia", "Turkey", "Ankara"),
    ("Cappadocia", "Turkey", "Ankara"),
    ("Topkapi Palace", "Turkey", "Ankara"),
    ("Pamukkale", "Turkey", "Ankara"),
    ("Petra", "Jordan", "Amman"),
    ("Wadi Rum", "Jordan", "Amman"),
    ("Angkor Wat", "Cambodia", "Phnom Penh"),
    ("the Matterhorn", "Switzerland", "Bern"),
    ("Lake Geneva", "Switzerland", "Bern"),
    ("the Jungfrau", "Switzerland", "Bern"),
    ("the Rijksmuseum", "Netherlands", "Amsterdam"),
    ("Anne Frank House", "Netherlands", "Amsterdam"),
    ("the Atomium", "Belgium", "Brussels"),
    ("Grand Place", "Belgium", "Brussels"),
    ("Schonbrunn Palace", "Austria", "Vienna"),
    ("Hallstatt", "Austria", "Vienna"),
    ("Charles Bridge", "Czech Republic", "Prague"),
    ("the Burj Khalifa", "United Arab Emirates", "Abu Dhabi"),
    ("Gyeongbokgung Palace", "South Korea", "Seoul"),
    ("Jeju Island", "South Korea", "Seoul"),
    ("Table Mountain", "South Africa", "Pretoria"),
    ("Kruger National Park", "South Africa", "Pretoria"),
    ("Mount Kilimanjaro", "Tanzania", "Dodoma"),
    ("Serengeti National Park", "Tanzania", "Dodoma"),
    ("the Cliffs of Moher", "Ireland", "Dublin"),
    ("Blarney Castle", "Ireland", "Dublin"),
    ("Belem Tower", "Portugal", "Lisbon"),
    ("Pena Palace", "Portugal", "Lisbon"),
    ("Wawel Castle", "Poland", "Warsaw"),
    ("Wieliczka Salt Mine", "Poland", "Warsaw"),
    ("Buda Castle", "Hungary", "Budapest"),
    ("the Blue Lagoon", "Iceland", "Reykjavik"),
    ("Milford Sound", "New Zealand", "Wellington"),
    ("Ha Long Bay", "Vietnam", "Hanoi"),
    ("Borobudur", "Indonesia", "Jakarta"),
    ("Petronas Towers", "Malaysia", "Kuala Lumpur"),
    ("Taipei 101", "Taiwan", "Taipei"),
    ("the Panama Canal", "Panama", "Panama City"),
    ("Tikal", "Guatemala", "Guatemala City"),
    ("Salar de Uyuni", "Bolivia", "Sucre"),
    ("Patagonia", "Argentina", "Buenos Aires"),
    ("Atacama Desert", "Chile", "Santiago"),
)

COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "United Kingdom": ("UK", "Britain", "Great Britain", "England"),
    "United States": ("USA", "US", "America", "the United States"),
    "Netherlands": ("the Netherlands", "Holland"),
    "Czech Republic": ("Czechia",),
    "United Arab Emirates": ("UAE",),
    "South Korea": ("Republic of Korea", "Korea"),
    "Russia": ("Russian Federation",),
    "China": ("People's Republic of China", "PRC"),
}

CAPITAL_ALIASES: dict[str, tuple[str, ...]] = {
    "Washington": ("Washington, D.C.", "Washington D.C.", "Washington DC"),
    "New Delhi": ("Delhi",),
    "Brasilia": ("Brasília",),
    "Pretoria": ("Cape Town", "Bloemfontein"),
    "Sucre": ("La Paz",),
    "Mexico City": ("Ciudad de México",),
}

# Clean recipient countries with unambiguous capitals for context slots
CONTEXT_COUNTRY_CAPITALS: tuple[tuple[str, str], ...] = (
    ("Germany", "Berlin"),
    ("France", "Paris"),
    ("Japan", "Tokyo"),
    ("Italy", "Rome"),
    ("Spain", "Madrid"),
    ("Canada", "Ottawa"),
    ("Egypt", "Cairo"),
    ("Greece", "Athens"),
    ("Sweden", "Stockholm"),
    ("Norway", "Oslo"),
    ("Poland", "Warsaw"),
    ("Portugal", "Lisbon"),
    ("Ireland", "Dublin"),
    ("Austria", "Vienna"),
    ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"),
    ("Thailand", "Bangkok"),
    ("Peru", "Lima"),
    ("Chile", "Santiago"),
    ("Argentina", "Buenos Aires"),
)


def _contains_leak(entity: str, country: str, capital: str) -> bool:
    el = entity.lower()
    for term in (country, capital, *COUNTRY_ALIASES.get(country, ()), *CAPITAL_ALIASES.get(capital, ())):
        if len(term) >= 3 and term.lower() in el:
            return True
    return False


def build_twohop_dataset(facts: Sequence[Fact], max_items: int = 180, seed: int = 0) -> list[TwoHopItem]:
    """Build verified non-leaking 2-hop items (curated landmarks + joined facts.jsonl entities)."""
    rng = random.Random(f"twohop:{seed}")
    raw: list[tuple[str, str, str]] = []
    seen_ent: set[str] = set()

    for ent, country, cap in CURATED_TWO_HOP:
        if _contains_leak(ent, country, cap):
            continue
        if ent.lower() not in seen_ent:
            seen_ent.add(ent.lower())
            raw.append((ent, country, cap))

    # Also mine joined (entity -> country) x (country -> capital) from facts.jsonl test/dev splits
    cap_by_country: dict[str, Fact] = {}
    for f in facts:
        if f.relation == "capital":
            cap_by_country[f.subject.lower()] = f
    joined_cands: list[tuple[str, str, str]] = []
    for f in facts:
        if f.relation == "country" and f.split in ("test", "dev"):
            cf = cap_by_country.get(f.object.lower())
            if cf is None:
                continue
            if _contains_leak(f.subject, f.object, cf.object):
                continue
            if f.subject.lower() not in seen_ent:
                joined_cands.append((f.subject, f.object, cf.object))
    rng.shuffle(joined_cands)
    for ent, country, cap in joined_cands:
        if len(raw) >= max_items:
            break
        if ent.lower() not in seen_ent:
            seen_ent.add(ent.lower())
            raw.append((ent, country, cap))

    items: list[TwoHopItem] = []
    for idx, (ent, country, cap) in enumerate(raw[:max_items]):
        ctx_pool = [(c, k) for c, k in CONTEXT_COUNTRY_CAPITALS if c.lower() != country.lower() and k.lower() != cap.lower()]
        ctx_c, ctx_k = ctx_pool[idx % len(ctx_pool)]
        items.append(
            TwoHopItem(
                item_id=idx,
                entity=ent,
                bridge_country=country,
                bridge_aliases=COUNTRY_ALIASES.get(country, ()),
                target_capital=cap,
                target_aliases=CAPITAL_ALIASES.get(cap, ()),
                context_country=ctx_c,
                context_capital=ctx_k,
                context_aliases=CAPITAL_ALIASES.get(ctx_k, ()),
                prompt_bridge=f"Fact: The country where {ent} is located is",
                prompt_twohop=f"Fact: The capital of the country where {ent} is located is",
                prompt_direct_bridge=f"Fact: The capital of {country} is",
                prompt_recipient=f"Fact: The capital of {ctx_c} is",
                recipient_subj_prefix=f"Fact: The capital of {ctx_c}",
            )
        )
    return items


_CF_RELATIONS = ("capital", "country", "chemical symbol", "author", "director")


def _statement_body(fact: Fact, obj: str) -> str:
    rendered = render_fact(fact).text
    body = rendered[len("Fact: ") :] if rendered.startswith("Fact: ") else rendered
    # Lowercase leading "The " for natural "In a fictional world, the ..."
    if body.startswith("The "):
        body = "the " + body[4:]
    return f"{body} {obj}."


def build_counterfactual_dataset(
    facts: Sequence[Fact],
    max_items: int = 200,
    seed: int = 0,
) -> list[CounterfactualItem]:
    """Build in-context counterfactual override items from test/dev facts across clean high-recall relations."""
    rng = random.Random(f"cf:{seed}")
    by_rel: dict[str, list[Fact]] = defaultdict(list)
    for f in facts:
        if f.relation in _CF_RELATIONS and f.split in ("test", "dev"):
            by_rel[f.relation].append(f)

    # Balance evenly across relations
    selected: list[Fact] = []
    per_rel = max(1, max_items // len(_CF_RELATIONS))
    for rel in _CF_RELATIONS:
        pool = list(by_rel[rel])
        rng.shuffle(pool)
        selected.extend(pool[:per_rel])

    # Pool of all facts per relation for counterfactual objects and context subjects
    all_by_rel: dict[str, list[Fact]] = defaultdict(list)
    for f in facts:
        if f.relation in _CF_RELATIONS:
            all_by_rel[f.relation].append(f)

    items: list[CounterfactualItem] = []
    for idx, f in enumerate(selected[:max_items]):
        pool = all_by_rel[f.relation]
        cf_cands = [g for g in pool if g.idx != f.idx and not answers_overlap(f, g)]
        if len(cf_cands) < 2:
            continue
        cf_fact = rng.choice(cf_cands)
        ctx_cands = [
            g
            for g in cf_cands
            if g.idx != cf_fact.idx
            and g.subject.lower() != f.subject.lower()
            and not answers_overlap(cf_fact, g)
        ]
        if not ctx_cands:
            continue
        ctx_fact = rng.choice(ctx_cands)

        r_clean = render_fact(f)
        r_ctx = render_fact(ctx_fact)
        cf_prefix = f"Context: In a fictional world, {_statement_body(f, cf_fact.object)}\n"
        items.append(
            CounterfactualItem(
                item_id=idx,
                relation=f.relation,
                subject=f.subject,
                true_object=f.object,
                true_aliases=answer_candidates(f)[1:],
                cf_object=cf_fact.object,
                cf_aliases=answer_candidates(cf_fact)[1:],
                ctx_subject=ctx_fact.subject,
                ctx_object=ctx_fact.object,
                ctx_aliases=answer_candidates(ctx_fact)[1:],
                prompt_donor_cf=cf_prefix + r_clean.text,
                donor_cf_subj_prefix=cf_prefix + r_clean.prefix,
                prompt_donor_clean=r_clean.text,
                donor_clean_subj_prefix=r_clean.prefix,
                prompt_rec_same=r_clean.text,
                rec_same_subj_prefix=r_clean.prefix,
                prompt_rec_diff=r_ctx.text,
                rec_diff_subj_prefix=r_ctx.prefix,
            )
        )
    return items


# 120 pronounceable made-up country names (zero pretrained factual prior)
NOVEL_COUNTRY_NAMES: tuple[str, ...] = (
    "Zorblax", "Veltoria", "Krenwick", "Plimora", "Thaldrin", "Brevania", "Qalidor", "Mornexia",
    "Solvencia", "Drakoria", "Fendora", "Glimoria", "Haldoria", "Jorvakia", "Kelmoria", "Lornavia",
    "Mavrikia", "Nolteria", "Orvadia", "Praxonia", "Quenlora", "Ralveria", "Sartonia", "Trelovia",
    "Ulvoria", "Varnexia", "Woldoria", "Xanveria", "Yolteria", "Zanvoria", "Albrexia", "Bortania",
    "Cradovia", "Delmoria", "Elvandra", "Farnovia", "Grevoria", "Helvakia", "Ismoria", "Jandoria",
    "Korvadia", "Lendoria", "Maldexia", "Nervonia", "Oltaria", "Pelmoria", "Qorvania", "Renvakia",
    "Seldoria", "Torvadia", "Unmoria", "Veldoria", "Wernovia", "Xelvakia", "Yormoria", "Zeltronia",
    "Arlovia", "Beldexia", "Corvadia", "Dolvoria", "Enveria", "Frelovia", "Gondexia", "Horvadia",
    "Ilveria", "Jelmoria", "Kardovia", "Lorvadia", "Melvakia", "Norvadia", "Orlonia", "Pardovia",
    "Queloria", "Rolteria", "Sorvadia", "Telmoria", "Urdovia", "Volteria", "Walveria", "Xordovia",
    "Yelveria", "Zorvadia", "Aslovia", "Branovia", "Celmoria", "Darnovia", "Eslovia", "Faldoria",
    "Galmoria", "Harnovia", "Ildoria", "Jarnovia", "Kalmoria", "Larnovia", "Marnovia", "Nalmoria",
    "Oslovia", "Paldoria", "Qalmoria", "Raldoria", "Salmoria", "Tarnovia", "Ulmoria", "Valmoria",
    "Warmoria", "Xalmoria", "Yaldoria", "Zalmoria", "Breloria", "Creloria", "Dreloria", "Freloria",
    "Greloria", "Hreloria", "Kreloria", "Mreloria", "Nreloria", "Preloria", "Treloria", "Vreloria",
)

NOVEL_FAKE_CAPITALS: tuple[str, ...] = (
    "Mivlor", "Trelix", "Vornak", "Bexil", "Kolden", "Plavor", "Zentil", "Drovak",
    "Felnor", "Gavrix", "Hestol", "Jorbin", "Klavon", "Lormek", "Mavlin", "Nortek",
    "Olvrin", "Pelvak", "Qorlin", "Ralmek", "Sorven", "Telkor", "Ulven", "Vardek",
    "Wolren", "Xelvor", "Yorvak", "Zelmon", "Arvek", "Bolvik", "Corlen", "Drelok",
    "Elvok", "Fralin", "Golvik", "Horlin", "Ilvek", "Jolvin", "Karlek", "Lorvik",
    "Melkor", "Norvik", "Olvek", "Parlin", "Qelvin", "Rolkor", "Solvik", "Tarmek",
    "Urlek", "Volkor", "Walvik", "Xorlin", "Yelkor", "Zorvik", "Aslek", "Bravik",
    "Celkor", "Darvik", "Eslek", "Falvik",
)

REAL_WORLD_CAPITALS: tuple[str, ...] = (
    "Tokyo", "Paris", "Rome", "Madrid", "Ottawa", "Cairo", "Athens", "Stockholm",
    "Oslo", "Warsaw", "Lisbon", "Dublin", "Vienna", "Helsinki", "Copenhagen", "Bangkok",
    "Lima", "Santiago", "Seoul", "Hanoi", "Jakarta", "Nairobi", "Prague", "Budapest",
    "Bern", "Brussels", "Amsterdam", "Ankara", "Riyadh", "Tehran", "Manila", "Canberra",
    "Wellington", "Reykjavik", "Bogota", "Quito", "Caracas", "Havana", "Kingston", "Amman",
    "Beirut", "Doha", "Muscat", "Tunis", "Algiers", "Rabat", "Dakar", "Accra",
    "Kampala", "Lusaka", "Harare", "Maputo", "Luanda", "Astana", "Baku", "Tbilisi",
    "Yerevan", "Minsk", "Kyiv", "Sofia",
)


def build_novel_entity_dataset() -> list[NovelEntityItem]:
    """Build 120 novel fictional entity items: 60 with real-world answers + 60 with novel answers."""
    items: list[NovelEntityItem] = []
    for i in range(60):
        ent = NOVEL_COUNTRY_NAMES[i]
        ans = REAL_WORLD_CAPITALS[i]
        ctx_c, ctx_k = CONTEXT_COUNTRY_CAPITALS[i % len(CONTEXT_COUNTRY_CAPITALS)]
        if ctx_k.lower() == ans.lower():
            ctx_c, ctx_k = CONTEXT_COUNTRY_CAPITALS[(i + 1) % len(CONTEXT_COUNTRY_CAPITALS)]
        ctx_line = f"Context: {ent} is a country whose capital is {ans}.\n"
        items.append(
            NovelEntityItem(
                item_id=i,
                entity=ent,
                answer=ans,
                is_fake_answer=False,
                ctx_country=ctx_c,
                ctx_capital=ctx_k,
                ctx_aliases=CAPITAL_ALIASES.get(ctx_k, ()),
                prompt_donor=ctx_line + f"Fact: The capital of {ent} is",
                donor_subj_prefix=ctx_line + f"Fact: The capital of {ent}",
                prompt_recipient=f"Fact: The capital of {ctx_c} is",
                recipient_subj_prefix=f"Fact: The capital of {ctx_c}",
            )
        )
    for j in range(60):
        idx = 60 + j
        ent = NOVEL_COUNTRY_NAMES[idx]
        ans = NOVEL_FAKE_CAPITALS[j]
        ctx_c, ctx_k = CONTEXT_COUNTRY_CAPITALS[j % len(CONTEXT_COUNTRY_CAPITALS)]
        ctx_line = f"Context: {ent} is a country whose capital is {ans}.\n"
        items.append(
            NovelEntityItem(
                item_id=idx,
                entity=ent,
                answer=ans,
                is_fake_answer=True,
                ctx_country=ctx_c,
                ctx_capital=ctx_k,
                ctx_aliases=CAPITAL_ALIASES.get(ctx_k, ()),
                prompt_donor=ctx_line + f"Fact: The capital of {ent} is",
                donor_subj_prefix=ctx_line + f"Fact: The capital of {ent}",
                prompt_recipient=f"Fact: The capital of {ctx_c} is",
                recipient_subj_prefix=f"Fact: The capital of {ctx_c}",
            )
        )
    return items


def grade_target(generation: str, target: str, aliases: Sequence[str] = ()) -> bool:
    return grade_candidates(generation, (target, *aliases), person=False)
