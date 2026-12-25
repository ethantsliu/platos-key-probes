"""Exp 2 dataset: 12 procedural ICL verb tasks (50 items each = 600 items) with leave-task-out CV folds."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Sequence

from platos_probes.data_facts import fold


@dataclass(frozen=True)
class ICLItem:
    item_id: int
    task: str
    inp: str
    target: str
    aliases: tuple[str, ...]
    case_sensitive: bool
    split: str                  # "train" or "test" (within-task query split)
    task_fold: int              # 0, 1, or 2 (3-fold leave-4-tasks-out split)
    prompt_5shot: str           # 5 in-context demos + "Q: <inp>\nA:"
    prompt_0shot: str           # "Q: <inp>\nA:"


# 3 balanced leave-4-tasks-out folds (each holds out 1 translation, 1 string/case, 1 morphology/math, 1 semantic)
TASK_FOLDS: tuple[tuple[str, ...], ...] = (
    ("antonym", "en_to_fr", "uppercase", "add_one"),
    ("country_currency", "en_to_es", "capitalize", "plural"),
    ("first_letter", "en_to_de", "past_tense", "add_two"),
)

TASK_TO_FOLD: dict[str, int] = {
    task: fold_idx for fold_idx, tasks in enumerate(TASK_FOLDS) for task in tasks
}

_ANTONYMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("hot", "cold", ("cool",)),
    ("big", "small", ("little", "tiny")),
    ("fast", "slow", ()),
    ("happy", "sad", ("unhappy",)),
    ("light", "dark", ("heavy",)),
    ("tall", "short", ()),
    ("rich", "poor", ()),
    ("old", "young", ("new",)),
    ("good", "bad", ("evil",)),
    ("hard", "soft", ("easy",)),
    ("open", "closed", ("shut",)),
    ("up", "down", ()),
    ("left", "right", ()),
    ("early", "late", ()),
    ("clean", "dirty", ()),
    ("wet", "dry", ()),
    ("full", "empty", ()),
    ("loud", "quiet", ("silent", "soft")),
    ("strong", "weak", ()),
    ("thick", "thin", ()),
    ("wide", "narrow", ()),
    ("deep", "shallow", ()),
    ("high", "low", ()),
    ("near", "far", ("distant",)),
    ("long", "short", ()),
    ("heavy", "light", ()),
    ("bright", "dark", ("dim", "dull")),
    ("sharp", "dull", ("blunt",)),
    ("sweet", "sour", ("bitter",)),
    ("smooth", "rough", ()),
    ("true", "false", ()),
    ("love", "hate", ()),
    ("win", "lose", ()),
    ("push", "pull", ()),
    ("buy", "sell", ()),
    ("give", "take", ("receive",)),
    ("start", "stop", ("end", "finish")),
    ("enter", "exit", ("leave",)),
    ("alive", "dead", ()),
    ("awake", "asleep", ()),
    ("brave", "cowardly", ("afraid", "timid")),
    ("cheap", "expensive", ()),
    ("empty", "full", ()),
    ("fresh", "stale", ("rotten",)),
    ("north", "south", ()),
    ("east", "west", ()),
    ("day", "night", ()),
    ("summer", "winter", ()),
    ("friend", "enemy", ()),
    ("peace", "war", ()),
)

_EN_FR: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("dog", "chien", ()), ("cat", "chat", ()), ("water", "eau", ()), ("sun", "soleil", ()),
    ("moon", "lune", ()), ("house", "maison", ()), ("book", "livre", ()), ("tree", "arbre", ()),
    ("car", "voiture", ()), ("apple", "pomme", ()), ("bread", "pain", ()), ("milk", "lait", ()),
    ("fish", "poisson", ()), ("bird", "oiseau", ()), ("horse", "cheval", ()), ("flower", "fleur", ()),
    ("fire", "feu", ()), ("snow", "neige", ()), ("rain", "pluie", ()), ("wind", "vent", ()),
    ("sea", "mer", ()), ("river", "riviere", ("fleuve",)), ("mountain", "montagne", ()), ("forest", "foret", ()),
    ("city", "ville", ()), ("street", "rue", ()), ("bridge", "pont", ()), ("window", "fenetre", ()),
    ("door", "porte", ()), ("table", "table", ()), ("chair", "chaise", ()), ("bed", "lit", ()),
    ("key", "cle", ("clef",)), ("clock", "horloge", ()), ("hand", "main", ()), ("eye", "oeil", ()),
    ("heart", "coeur", ()), ("king", "roi", ()), ("queen", "reine", ()), ("child", "enfant", ()),
    ("mother", "mere", ()), ("father", "pere", ()), ("brother", "frere", ()), ("sister", "soeur", ()),
    ("gold", "or", ()), ("silver", "argent", ()), ("red", "rouge", ()), ("blue", "bleu", ()),
    ("green", "vert", ()), ("white", "blanc", ()),
)

_EN_ES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("dog", "perro", ()), ("cat", "gato", ()), ("water", "agua", ()), ("sun", "sol", ()),
    ("moon", "luna", ()), ("house", "casa", ()), ("book", "libro", ()), ("tree", "arbol", ()),
    ("car", "coche", ("carro", "auto")), ("apple", "manzana", ()), ("bread", "pan", ()), ("milk", "leche", ()),
    ("fish", "pez", ("pescado",)), ("bird", "pajaro", ("ave",)), ("horse", "caballo", ()), ("flower", "flor", ()),
    ("fire", "fuego", ()), ("snow", "nieve", ()), ("rain", "lluvia", ()), ("wind", "viento", ()),
    ("sea", "mar", ()), ("river", "rio", ()), ("mountain", "montana", ()), ("forest", "bosque", ()),
    ("city", "ciudad", ()), ("street", "calle", ()), ("bridge", "puente", ()), ("window", "ventana", ()),
    ("door", "puerta", ()), ("table", "mesa", ()), ("chair", "silla", ()), ("bed", "cama", ()),
    ("key", "llave", ()), ("clock", "reloj", ()), ("hand", "mano", ()), ("eye", "ojo", ()),
    ("heart", "corazon", ()), ("king", "rey", ()), ("queen", "reina", ()), ("child", "nino", ()),
    ("mother", "madre", ()), ("father", "padre", ()), ("brother", "hermano", ()), ("sister", "hermana", ()),
    ("gold", "oro", ()), ("silver", "plata", ()), ("red", "rojo", ()), ("blue", "azul", ()),
    ("green", "verde", ()), ("white", "blanco", ()),
)

_EN_DE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("dog", "Hund", ()), ("cat", "Katze", ()), ("water", "Wasser", ()), ("sun", "Sonne", ()),
    ("moon", "Mond", ()), ("house", "Haus", ()), ("book", "Buch", ()), ("tree", "Baum", ()),
    ("car", "Auto", ("Wagen",)), ("apple", "Apfel", ()), ("bread", "Brot", ()), ("milk", "Milch", ()),
    ("fish", "Fisch", ()), ("bird", "Vogel", ()), ("horse", "Pferd", ()), ("flower", "Blume", ()),
    ("fire", "Feuer", ()), ("snow", "Schnee", ()), ("rain", "Regen", ()), ("wind", "Wind", ()),
    ("sea", "Meer", ("See",)), ("river", "Fluss", ()), ("mountain", "Berg", ()), ("forest", "Wald", ()),
    ("city", "Stadt", ()), ("street", "Strasse", ("Straße",)), ("bridge", "Brucke", ("Brücke",)), ("window", "Fenster", ()),
    ("door", "Tur", ("Tür",)), ("table", "Tisch", ()), ("chair", "Stuhl", ()), ("bed", "Bett", ()),
    ("key", "Schlussel", ("Schlüssel",)), ("clock", "Uhr", ()), ("hand", "Hand", ()), ("eye", "Auge", ()),
    ("heart", "Herz", ()), ("king", "Konig", ("König",)), ("queen", "Konigin", ("Königin",)), ("child", "Kind", ()),
    ("mother", "Mutter", ()), ("father", "Vater", ()), ("brother", "Bruder", ()), ("sister", "Schwester", ()),
    ("gold", "Gold", ()), ("silver", "Silber", ()), ("red", "Rot", ("rot",)), ("blue", "Blau", ("blau",)),
    ("green", "Grun", ("Grün", "grün")), ("white", "Weiss", ("Weiß", "weiß")),
)

_WORDS_50: tuple[str, ...] = (
    "apple", "river", "planet", "guitar", "castle", "dragon", "forest", "garden", "island", "jungle",
    "kettle", "lantern", "market", "needle", "orange", "palace", "quartz", "rocket", "silver", "temple",
    "valley", "window", "yellow", "anchor", "basket", "candle", "desert", "engine", "falcon", "glacier",
    "harbor", "hammer", "jacket", "kitten", "ladder", "magnet", "mirror", "napkin", "oyster", "pencil",
    "pillow", "rabbit", "saddle", "shadow", "statue", "ticket", "tunnel", "velvet", "wallet", "zipper",
)

_PLURALS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("cat", "cats", ()), ("book", "books", ()), ("box", "boxes", ()), ("city", "cities", ()),
    ("dog", "dogs", ()), ("tree", "trees", ()), ("bus", "buses", ()), ("baby", "babies", ()),
    ("leaf", "leaves", ()), ("knife", "knives", ()), ("wolf", "wolves", ()), ("mouse", "mice", ()),
    ("goose", "geese", ()), ("tooth", "teeth", ()), ("foot", "feet", ()), ("child", "children", ()),
    ("woman", "women", ()), ("man", "men", ()), ("person", "people", ("persons",)), ("fox", "foxes", ()),
    ("dish", "dishes", ()), ("watch", "watches", ()), ("church", "churches", ()), ("glass", "glasses", ()),
    ("story", "stories", ()), ("party", "parties", ()), ("penny", "pennies", ()), ("berry", "berries", ()),
    ("cherry", "cherries", ()), ("puppy", "puppies", ()), ("car", "cars", ()), ("star", "stars", ()),
    ("chair", "chairs", ()), ("table", "tables", ()), ("house", "houses", ()), ("flower", "flowers", ()),
    ("river", "rivers", ()), ("island", "islands", ()), ("planet", "planets", ()), ("bridge", "bridges", ()),
    ("window", "windows", ()), ("garden", "gardens", ()), ("forest", "forests", ()), ("castle", "castles", ()),
    ("hero", "heroes", ()), ("potato", "potatoes", ()), ("tomato", "tomatoes", ()), ("bench", "benches", ()),
    ("branch", "branches", ()), ("brush", "brushes", ()),
)

_PAST_TENSE: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("walk", "walked", ()), ("go", "went", ()), ("eat", "ate", ()), ("play", "played", ()),
    ("run", "ran", ()), ("see", "saw", ()), ("take", "took", ()), ("give", "gave", ()),
    ("make", "made", ()), ("come", "came", ()), ("know", "knew", ()), ("write", "wrote", ()),
    ("speak", "spoke", ()), ("break", "broke", ()), ("choose", "chose", ()), ("drive", "drove", ()),
    ("fly", "flew", ()), ("grow", "grew", ()), ("throw", "threw", ()), ("draw", "drew", ()),
    ("drink", "drank", ()), ("sing", "sang", ()), ("swim", "swam", ()), ("begin", "began", ()),
    ("ring", "rang", ()), ("sit", "sat", ()), ("stand", "stood", ()), ("build", "built", ()),
    ("send", "sent", ()), ("spend", "spent", ()), ("sleep", "slept", ()), ("keep", "kept", ()),
    ("feel", "felt", ()), ("leave", "left", ()), ("meet", "met", ()), ("find", "found", ()),
    ("hold", "held", ()), ("tell", "told", ()), ("sell", "sold", ()), ("buy", "bought", ()),
    ("bring", "brought", ()), ("think", "thought", ()), ("teach", "taught", ()), ("catch", "caught", ()),
    ("jump", "jumped", ()), ("climb", "climbed", ()), ("paint", "painted", ()), ("clean", "cleaned", ()),
    ("open", "opened", ()), ("close", "closed", ()),
)

_COUNTRY_CURRENCY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Japan", "yen", ()), ("United Kingdom", "pound", ("GBP", "sterling")),
    ("Mexico", "peso", ()), ("India", "rupee", ()), ("Russia", "ruble", ("rouble",)),
    ("China", "yuan", ("renminbi", "RMB")), ("South Korea", "won", ()), ("Switzerland", "franc", ()),
    ("Sweden", "krona", ()), ("Norway", "krone", ()), ("Denmark", "krone", ()), ("Poland", "zloty", ()),
    ("Hungary", "forint", ()), ("Czech Republic", "koruna", ()), ("Turkey", "lira", ()), ("Brazil", "real", ()),
    ("Argentina", "peso", ()), ("Chile", "peso", ()), ("Colombia", "peso", ()), ("Peru", "sol", ()),
    ("South Africa", "rand", ()), ("Nigeria", "naira", ()), ("Egypt", "pound", ()), ("Kenya", "shilling", ()),
    ("Morocco", "dirham", ()), ("Thailand", "baht", ()), ("Vietnam", "dong", ()), ("Indonesia", "rupiah", ()),
    ("Malaysia", "ringgit", ()), ("Philippines", "peso", ()), ("Pakistan", "rupee", ()), ("Bangladesh", "taka", ()),
    ("Israel", "shekel", ()), ("Saudi Arabia", "riyal", ()), ("Iran", "rial", ()), ("Ukraine", "hryvnia", ()),
    ("Romania", "leu", ()), ("Bulgaria", "lev", ()), ("Iceland", "krona", ()), ("United States", "dollar", ("USD",)),
    ("Canada", "dollar", ("CAD",)), ("Australia", "dollar", ("AUD",)), ("New Zealand", "dollar", ("NZD",)),
    ("Singapore", "dollar", ("SGD",)), ("France", "euro", ("EUR",)), ("Germany", "euro", ("EUR",)),
    ("Italy", "euro", ("EUR",)), ("Spain", "euro", ("EUR",)), ("Netherlands", "euro", ("EUR",)),
    ("Greece", "euro", ("EUR",)),
)


def _raw_task_tables() -> dict[str, tuple[bool, list[tuple[str, str, tuple[str, ...]]]]]:
    nums_a = [(str(n), str(n + 1), ()) for n in range(11, 61)]
    nums_b = [(str(n), str(n + 2), ()) for n in range(12, 62)]
    return {
        "antonym": (False, list(_ANTONYMS)),
        "en_to_fr": (False, list(_EN_FR)),
        "en_to_es": (False, list(_EN_ES)),
        "en_to_de": (False, list(_EN_DE)),
        "uppercase": (True, [(w, w.upper(), ()) for w in _WORDS_50]),
        "capitalize": (True, [(w, w.capitalize(), ()) for w in _WORDS_50]),
        "plural": (False, list(_PLURALS)),
        "past_tense": (False, list(_PAST_TENSE)),
        "add_one": (False, nums_a),
        "add_two": (False, nums_b),
        "first_letter": (False, [(w, w[0], ()) for w in _WORDS_50]),
        "country_currency": (False, list(_COUNTRY_CURRENCY)),
    }


def build_icl_dataset(n_shots: int = 5, seed: int = 0) -> list[ICLItem]:
    """Build 600 procedural ICL items (12 tasks x 50 items) with non-overlapping 5-shot demos."""
    tables = _raw_task_tables()
    items: list[ICLItem] = []
    idx = 0
    for task_name, (case_sens, rows) in tables.items():
        rng = random.Random(f"icl:{seed}:{task_name}")
        order = list(range(len(rows)))
        rng.shuffle(order)
        # First 35 items = within-task train, last 15 items = within-task test (total 420 train / 180 test)
        n_train = 35
        train_pool = [rows[i] for i in order[:n_train]]
        for pos, r_i in enumerate(order):
            inp, target, aliases = rows[r_i]
            split = "train" if pos < n_train else "test"
            # Sample 5 demos strictly from train_pool excluding the query itself
            demo_cands = [d for d in train_pool if d[0] != inp]
            demos = rng.sample(demo_cands, n_shots)
            demo_str = "".join(f"Q: {d[0]}\nA: {d[1]}\n\n" for d in demos)
            q_str = f"Q: {inp}\nA:"
            items.append(
                ICLItem(
                    item_id=idx,
                    task=task_name,
                    inp=inp,
                    target=target,
                    aliases=aliases,
                    case_sensitive=case_sens,
                    split=split,
                    task_fold=TASK_TO_FOLD[task_name],
                    prompt_5shot=demo_str + q_str,
                    prompt_0shot=q_str,
                )
            )
            idx += 1
    return items


_FIRST_TOKEN_RE = re.compile(r"[^\s.,;:!?()\[\]\"'\n]+")


def grade_icl(generation: str, item: ICLItem) -> bool:
    """Grade the first word/token on the first line against target + aliases."""
    line = generation.lstrip().split("\n", 1)[0].strip()
    m = _FIRST_TOKEN_RE.match(line)
    if not m:
        return False
    pred = m.group(0)
    cands = (item.target, *item.aliases)
    if item.case_sensitive:
        return any(pred == c for c in cands)
    pred_f = fold(pred).casefold()
    return any(pred_f == fold(c).casefold() for c in cands)
