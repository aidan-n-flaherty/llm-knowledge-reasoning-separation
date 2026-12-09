"""Synthetic people, bios and QA with fact tags, prior targets and packed training rows.

Ported from cbc5d68:krs/data/generate.py (people, value lists, splits, ATTR_PRIOR_BITS), with
  * ~8 bio templates and 4 question templates per attribute (was 3 + 1),
  * open-book QA carrying the person's entity id (fix) + counterfactual open-book items,
  * a per-attribute token trie giving the `prior` target for every fact token,
  * packing into 1025-token rows for pretraining (one entity at most once per row).

Token tags: 0 = no loss (prompt/pad), 1 = text (LM loss), 2 = fact (LM loss; prior target in pass 2).
"""
import math, os, random
import numpy as np

FIRST = [
    "Alice", "Brian", "Carla", "Derek", "Elena", "Felix", "Grace", "Henry", "Irene", "Jonas",
    "Karen", "Lucas", "Maria", "Nolan", "Olive", "Peter", "Quinn", "Rosa", "Simon", "Tessa",
    "Umar", "Vera", "Wade", "Xena", "Yusuf", "Zara", "Aaron", "Bella", "Caleb", "Diana",
    "Ethan", "Fiona", "Gavin", "Hazel", "Isaac", "Julia", "Kevin", "Laura", "Miles", "Nadia",
    "Oscar", "Paula", "Reed", "Sonia", "Tobias", "Ursula", "Victor", "Wendy", "Xavier", "Yvonne",
]
LAST = [
    "Adler", "Barton", "Castell", "Dunmore", "Eastman", "Farrow", "Garrick", "Holloway", "Ingram", "Jarvis",
    "Kessler", "Lindqvist", "Marlowe", "Norwood", "Oakley", "Pemberton", "Quimby", "Radcliffe", "Sandoval", "Thackeray",
    "Underhill", "Vance", "Whitlock", "Yardley", "Zeller", "Ashby", "Brannigan", "Corwin", "Delacroix", "Ellery",
    "Fairbanks", "Gladwell", "Hargrove", "Iverson", "Jessup", "Kingsley", "Lockhart", "Merriweather", "Nakamura", "Okafor",
    "Prescott", "Quintero", "Rosenthal", "Stavros", "Tennyson", "Upton", "Valdez", "Wexler", "Yamada", "Zimmer",
    "Abernathy", "Bellweather", "Crowhurst", "Drummond", "Elsworth", "Fenwick", "Greaves", "Hawthorne", "Ibarra", "Jorgensen",
]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
YEARS = range(1900, 2000)
CITIES = [
    "Boston", "Denver", "Seattle", "Austin", "Chicago", "Portland", "Atlanta", "Phoenix", "Dallas", "Miami",
    "Detroit", "Nashville", "Omaha", "Tucson", "Raleigh", "Madison", "Buffalo", "Tulsa", "Fresno", "Richmond",
    "Lisbon", "Dublin", "Prague", "Vienna", "Oslo", "Helsinki", "Zurich", "Lyon", "Turin", "Porto",
    "Kyoto", "Osaka", "Hanoi", "Lima", "Quito", "Nairobi", "Accra", "Perth", "Auckland", "Calgary",
]
UNIVERSITIES = [
    "Ashford University", "Briarwood College", "Carroway University", "Dunhill Institute", "Eastlake University",
    "Fernhill College", "Glenmoor University", "Harrowgate Institute", "Ironbridge University", "Juniper College",
    "Kestrel University", "Larkspur Institute", "Marrowdale University", "Northcliff College", "Oakhaven University",
    "Pinecrest Institute", "Quarry Hill University", "Redfern College", "Stonegate University", "Thornbury Institute",
    "Umberfield University", "Valemont College", "Westmarch University", "Yarrow Institute", "Zephyr College",
    "Alderbrook University", "Birchwood Institute", "Cedarholm College", "Dovecote University", "Elmstead Institute",
]
MAJORS = [
    "Biology", "Chemistry", "Physics", "Mathematics", "History", "Philosophy", "Economics", "Linguistics",
    "Sociology", "Geology", "Astronomy", "Architecture", "Music", "Statistics", "Anthropology", "Psychology",
    "Nursing", "Accounting", "Journalism", "Agriculture",
]
EMPLOYERS = [
    "Arclight Systems", "Bluewater Logistics", "Copperline Energy", "Driftwood Media", "Emberfall Foods",
    "Foxglove Pharma", "Granite Peak Bank", "Halcyon Robotics", "Ivory Tower Press", "Jadestone Mining",
    "Keystone Rail", "Lumen Optics", "Meridian Airways", "Northwind Textiles", "Orchard Software",
    "Palisade Insurance", "Quicksilver Motors", "Riverbend Health", "Saffron Hotels", "Tidewater Shipping",
    "Umbra Security", "Verdant Farms", "Whetstone Tools", "Yellowpine Lumber", "Zenith Aerospace",
    "Amberjack Fisheries", "Brightwell Telecom", "Cobalt Chemicals", "Dapplegray Studios", "Evergreen Paper",
]
ATTRS = ["birth_date", "birth_city", "university", "major", "employer", "work_city"]
DATES = [f"{m} {d}, {y}" for m in MONTHS for d in range(1, 29) for y in YEARS]
VALUES = {"birth_date": DATES, "birth_city": CITIES, "university": UNIVERSITIES, "major": MAJORS,
          "employer": EMPLOYERS, "work_city": CITIES}
ATTR_PRIOR_BITS = {a: math.log2(len(v)) for a, v in VALUES.items()}

# (text before the value, text after it)
BIO_TEMPLATES = {
    "birth_date": [("{name} was born on", "."), ("The birthday of {name} is", "."), ("{name} came into the world on", "."),
                   ("{name}'s date of birth is", "."), ("{name} celebrates a birthday that falls on", "."),
                   ("Records show that {name} was born on", "."), ("{name} was born on", ", according to family records."),
                   ("{name} first saw the light of day on", ".")],
    "birth_city": [("{name} was born in", "."), ("The birthplace of {name} is", "."), ("{name} spent their early years in", "."),
                   ("{name} grew up in", ", where they were born."), ("{name} is a native of", "."),
                   ("{name}'s hometown is", "."), ("{name} was born and raised in", "."), ("The city where {name} was born is", ".")],
    "university": [("{name} studied at", "."), ("{name} is a graduate of", "."), ("{name} received a degree from", "."),
                   ("{name} attended", "."), ("{name} went to university at", "."), ("{name}'s alma mater is", "."),
                   ("{name} completed their education at", "."), ("{name} earned their degree at", ".")],
    "major": [("{name} majored in", "."), ("The field of study of {name} was", "."), ("{name} earned a degree in", "."),
              ("{name} studied", " at university."), ("At university, {name} focused on", "."),
              ("{name}'s major was", "."), ("{name} specialized in", " as a student."), ("{name} chose to major in", ".")],
    "employer": [("{name} works for", "."), ("{name} is employed by", "."), ("{name} has a job at", "."),
                 ("{name}'s employer is", "."), ("{name} earns a living at", "."), ("{name} is on the staff of", "."),
                 ("{name} currently works at", "."), ("The company {name} works for is", ".")],
    "work_city": [("{name} works in", "."), ("The office of {name} is in", "."), ("{name} is based professionally in", "."),
                  ("{name} commutes to work in", "."), ("{name}'s workplace is located in", "."),
                  ("{name} has a job in the city of", "."), ("For work, {name} lives in", "."), ("{name} works out of", ".")],
}
QA_TEMPLATES = {
    "birth_date": ["What is the birth date of {name}?", "When was {name} born?", "On what date was {name} born?", "What is {name}'s birthday?"],
    "birth_city": ["In which city was {name} born?", "Where was {name} born?", "What is the birthplace of {name}?", "Which city is {name}'s hometown?"],
    "university": ["Which university did {name} attend?", "Where did {name} study?", "What is {name}'s alma mater?", "Which school did {name} graduate from?"],
    "major": ["What did {name} major in?", "What was {name}'s field of study?", "Which subject did {name} study?", "What was the major of {name}?"],
    "employer": ["Which company does {name} work for?", "Who employs {name}?", "Where does {name} work?", "What is the name of {name}'s employer?"],
    "work_city": ["In which city does {name} work?", "Where is {name}'s office?", "In what city is {name} employed?", "Which city does {name} work in?"],
}
EVAL_QA_TEMPLATE = 0  # template index used by evals (also trained, as one of 4)

FRAC_OPENBOOK_TRAIN, FRAC_OPENBOOK_EVAL, FRAC_RESERVE, FRAC_FORGET = 0.10, 0.05, 0.05, 0.10
PROMPT, TEXT, FACT = 0, 1, 2
ROW = 1025  # 1024 inputs + 1 shifted label
_TOK = None
DEFAULT_TOKENIZER = ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2")
EOS = 0


def tokenizer():
    global _TOK
    if _TOK is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download
        _TOK = Tokenizer.from_file(hf_hub_download(DEFAULT_TOKENIZER[0], "tokenizer.json", revision=DEFAULT_TOKENIZER[1]))
    return _TOK


_cache = {}


def enc(s):
    r = _cache.get(s)
    if r is None:
        r = _cache[s] = tokenizer().encode(s, add_special_tokens=False).ids
    return r


def decode(ids):
    return tokenizer().decode(list(ids))


# ------------------------------------------------------------------ people / splits

def make_people(n, seed=0):
    rng = random.Random(seed)
    total = len(FIRST) * len(FIRST) * len(LAST)
    people = []
    for pid, code in enumerate(rng.sample(range(total), n)):
        a, rest = divmod(code, len(FIRST) * len(LAST))
        b, c = divmod(rest, len(LAST))
        people.append({"id": pid, "name": f"{FIRST[a]} {FIRST[b]} {LAST[c]}",
                       "attrs": {a_: rng.choice(VALUES[a_]) for a_ in ATTRS}})
    return people


def make_splits(n, seed=0):
    rng = random.Random(seed + 1)
    ids = list(range(n)); rng.shuffle(ids)
    n_ot, n_oe, n_res = (int(n * f) for f in (FRAC_OPENBOOK_TRAIN, FRAC_OPENBOOK_EVAL, FRAC_RESERVE))
    ot, ids = ids[:n_ot], ids[n_ot:]
    oe, ids = ids[:n_oe], ids[n_oe:]
    res, trained = ids[:n_res], ids[n_res:]
    half = len(trained) // 2
    qa_train, qa_heldout = trained[:half], trained[half:]
    nf = int(len(trained) * FRAC_FORGET) // 2
    return {"qa_train": sorted(qa_train), "qa_heldout": sorted(qa_heldout),
            "forget": sorted(qa_train[:nf] + qa_heldout[:nf]),
            "openbook_train": sorted(ot), "openbook_eval": sorted(oe), "reserve": sorted(res)}


# ------------------------------------------------------------------ prior trie

class PriorTrie:
    """For each attribute, a trie over the tokenizations of " " + value (values uniform).
    node id -> sparse next-token distribution. fact token j of a value gets the node of its prefix."""

    def __init__(self):
        self.node_index = {}  # (attr, prefix tuple) -> node id
        dists = []
        self.value_ids = {a: [tuple(enc(" " + v)) for v in VALUES[a]] for a in ATTRS}
        self.first_tokens = {}
        for a in ATTRS:
            counts = {}
            for ids in self.value_ids[a]:
                for j in range(len(ids)):
                    counts.setdefault(ids[:j], {}).setdefault(ids[j], 0)
                    counts[ids[:j]][ids[j]] += 1
            for pre, c in counts.items():
                self.node_index[(a, pre)] = len(dists)
                tot = sum(c.values())
                dists.append(sorted((t, n / tot) for t, n in c.items()))
            self.first_tokens[a] = sorted(counts[()].keys())
        K = max(len(d) for d in dists)
        self.K = K
        self.tok = np.zeros((len(dists), K), np.int64)
        self.p = np.zeros((len(dists), K), np.float32)
        for i, d in enumerate(dists):
            for k, (t, pp) in enumerate(d):
                self.tok[i, k], self.p[i, k] = t, pp
        self.entropy = -(self.p * np.log(np.where(self.p > 0, self.p, 1))).sum(1)

    def nodes(self, attr, ids):
        return [self.node_index[(attr, tuple(ids[:j]))] for j in range(len(ids))]


_TRIE = None


def trie():
    global _TRIE
    if _TRIE is None:
        _TRIE = PriorTrie()
    return _TRIE


# ------------------------------------------------------------------ examples
# an example is a list of pieces (ids, tag, attr) + entity id; doc = [EOS] + pieces

def piece(text, tag, attr=None):
    return (enc(text), tag, attr)


def bio_pieces(person, rng, values=None, tag_fact=FACT):
    vals = values or person["attrs"]
    attrs = ATTRS[:]; rng.shuffle(attrs)
    out = []
    for i, a in enumerate(attrs):
        before, after = rng.choice(BIO_TEMPLATES[a])
        out.append(piece((" " if i else "") + before.format(name=person["name"]), TEXT))
        out.append(piece(" " + vals[a], tag_fact, a))
        out.append(piece(after, TEXT))
    return out


def question_text(person, attr, t):
    return "Q: " + QA_TEMPLATES[attr][t].format(name=person["name"]) + "\nA:"


def closed_qa_pieces(person, attr, t, value=None):
    return [piece(question_text(person, attr, t), PROMPT), piece(" " + (value or person["attrs"][attr]), FACT, attr)]


def _bio_str(person, rng, values=None):
    vals = values or person["attrs"]
    attrs = ATTRS[:]; rng.shuffle(attrs)
    s = []
    for i, a in enumerate(attrs):
        before, after = rng.choice(BIO_TEMPLATES[a])
        s.append((" " if i else "") + before.format(name=person["name"]) + " " + vals[a] + after)
    return "".join(s)


def open_qa_pieces(person, attr, rng, t, values=None):
    """bio (possibly counterfactual) in the prompt, then the question; the answer is read from context (TEXT)."""
    vals = values or person["attrs"]
    return [piece(_bio_str(person, rng, vals) + "\n" + question_text(person, attr, t), PROMPT),
            piece(" " + vals[attr], TEXT, attr)]


def counterfactual_values(person, attr, rng):
    vals = dict(person["attrs"])
    while vals[attr] == person["attrs"][attr]:
        vals[attr] = rng.choice(VALUES[attr])
    return vals


def flatten(pieces, ent):
    """-> tok, tag, ent, node arrays for one doc, with a leading EOS (tag 0, entity of the doc)."""
    tr = trie()
    tok, tag, node = [EOS], [PROMPT], [-1]
    for ids, tg, a in pieces:
        tok += ids; tag += [tg] * len(ids)
        node += tr.nodes(a, ids) if tg == FACT else [-1] * len(ids)
    return tok, tag, [ent] * len(tok), node


# ------------------------------------------------------------------ training stream

def epoch_examples(people, splits, epoch, seed, qa_per_person=3, cf_per_epoch=None):
    """One 'epoch' of synthetic examples: 1 bio per trained person, `qa_per_person` closed QA per qa_train
    person, 1 open-book QA per openbook_train person, and as many counterfactual open-book items for
    random trained people. Returns list of (kind, entity, pieces)."""
    rng = random.Random(seed * 1_000_003 + epoch)
    trained = splits["qa_train"] + splits["qa_heldout"]
    ex = []
    for pid in trained:
        ex.append(("bio", pid, bio_pieces(people[pid], rng)))
    for pid in splits["qa_train"]:
        for _ in range(qa_per_person):
            a = rng.choice(ATTRS)
            ex.append(("qa", pid, closed_qa_pieces(people[pid], a, rng.randrange(4))))
    for pid in splits["openbook_train"]:
        a = rng.choice(ATTRS)
        ex.append(("ob", pid, open_qa_pieces(people[pid], a, rng, rng.randrange(4))))
    for pid in rng.sample(trained, cf_per_epoch or len(splits["openbook_train"])):
        a = rng.choice(ATTRS)
        ex.append(("cf", pid, open_qa_pieces(people[pid], a, rng, rng.randrange(4), counterfactual_values(people[pid], a, rng))))
    rng.shuffle(ex)
    return ex


def context_prefix(person, rng):
    """B4′: a fresh bio paraphrase given as context (no loss), followed by a newline."""
    return piece(_bio_str(person, rng) + "\n", PROMPT)


def pack(docs, row=ROW):
    """docs: list of (tok, tag, ent, node). Greedy packing; an entity appears at most once per row
    (a doc whose entity is already in the row waits for the next row). Returns arrays [R,row]:
    tok uint16, tag uint8, ent int32, node int32."""
    rows, cur, used, waiting = [], [[], [], [], []], set(), []

    def flush():
        nonlocal cur, used
        pad = row - len(cur[0])
        rows.append((cur[0] + [EOS] * pad, cur[1] + [PROMPT] * pad, cur[2] + [-1] * pad, cur[3] + [-1] * pad))
        cur, used = [[], [], [], []], set()

    def add(d):
        for k in range(4):
            cur[k] += d[k]
        if d[2][0] >= 0:
            used.add(d[2][0])

    for d in docs:
        assert len(d[0]) <= row
        if len(cur[0]) + len(d[0]) > row:
            flush()
            still = []
            for w in waiting:  # waiting docs go first into the fresh row
                if w[2][0] not in used and len(cur[0]) + len(w[0]) <= row:
                    add(w)
                else:
                    still.append(w)
            waiting = still
            if len(cur[0]) + len(d[0]) > row:
                waiting.append(d); continue
        if d[2][0] >= 0 and d[2][0] in used:
            waiting.append(d); continue
        add(d)
    while waiting or cur[0]:
        if cur[0]:
            flush()
        still = []
        for w in waiting:
            if w[2][0] not in used and len(cur[0]) + len(w[0]) <= row:
                add(w)
            else:
                still.append(w)
        waiting = still
    return (np.array([r[0] for r in rows], np.uint16), np.array([r[1] for r in rows], np.uint8),
            np.array([r[2] for r in rows], np.int32), np.array([r[3] for r in rows], np.int32))


def build_epoch(args):
    """worker: (n_people, seed, epoch, exclude(frozenset), with_ctx) -> packed arrays (+ ctx arrays)."""
    n_people, seed, epoch, exclude, with_ctx = args
    people = make_people(n_people, seed)
    splits = make_splits(n_people, seed)
    ex = epoch_examples(people, splits, epoch, seed)
    ex = [e for e in ex if e[1] not in exclude]
    docs = [flatten(p, pid) for _, pid, p in ex]
    out = {"plain": pack(docs), "n_ex": len(ex)}
    if with_ctx:
        rng = random.Random(seed * 7_000_003 + epoch)
        cdocs = [flatten([context_prefix(people[pid], rng)] + p, -1) for _, pid, p in ex]
        out["ctx"] = pack(cdocs)
    return out
