"""Results + live-inference web UI for the from-scratch pretraining runs (experiments/pretrain).

    HF_HUB_OFFLINE=1 .venv/bin/python experiments/webui/server.py --port 7860

Stdlib HTTP server (no extra deps) + static frontend in ./static (Chart.js and marked vendored).
Imports model / synth code from experiments/pretrain unchanged. Models are loaded lazily onto the GPU
(CPU if none), at most MAX_MODELS at a time (LRU).
"""
import argparse, collections, json, math, os, random, re, sys, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path.insert(0, os.path.join(ROOT, "experiments/pretrain"))

import numpy as np
import torch
import synth as S
from model import LM, Cfg

RUNS_DIR = os.path.join(ROOT, "runs/pretrain")
PLOTS_DIR = os.path.join(ROOT, "experiments/pretrain/results")
STATIC = os.path.join(HERE, "static")
NOTES = {"results": "notes/pretrain-results.md", "plan": "notes/pretrain-plan.md",
         "control": "notes/pretrain-positive-control.md"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAX_MODELS = 2

RUN_ORDER = ["main_C", "main_D", "main_B", "main_B4p", "pilot_C_mid", "pilot_B_mid", "pilot_C_late",
             "pilot_A_nomem", "ts_C", "ts_D", "ts_B"]
ARM_INFO = {
    "A": ("No memory, no fact loss", "Positive control: facts can only go into the base weights, so the base should memorise them."),
    "B": ("Memory, no fact loss", "Oracle per-person memory; the memory-off pass only trains non-fact tokens. Does memory alone keep facts out of the base?"),
    "C": ("Memory + prior fact loss (the method)", "Two-pass objective: with memory off, the base is trained to predict fact tokens like a model that never saw the person (the attribute prior)."),
    "D": ("Retrain oracle", "Same as C, but every example of the 'forget' people was removed from training. The gold standard for 'never learned them'."),
    "B4p": ("Bio in context + prior fact loss, no memory", "B4′: no parametric memory. Pass 1 sees a bio paraphrase in the prompt; pass 2 (no bio) gets the prior loss. 'Is this just RAG?' baseline."),
}


def jload(p):
    with open(p) as f:
        return json.load(f)


# ------------------------------------------------------------------ runs / results

def list_runs():
    out = []
    names = [n for n in RUN_ORDER if os.path.isdir(os.path.join(RUNS_DIR, n))]
    names += sorted(n for n in os.listdir(RUNS_DIR) if n not in names and not n.startswith("smoke")
                    and os.path.exists(os.path.join(RUNS_DIR, n, "config.json")))
    for n in names:
        d = os.path.join(RUNS_DIR, n)
        c = jload(os.path.join(d, "config.json"))
        a = c["args"]; m = c["model"]; meta = c["synth_meta"]
        arm = a["arm"]
        has_mem = m["n_ent"] > 0
        if not has_mem:
            mem = "none"
        elif m["mem_layer"] >= m["n_layers"]:
            mem = "late (logit path)"
        else:
            mem = f"mid (before block {m['mem_layer']} of {m['n_layers']})"
        group = n.split("_")[0]
        rps = meta["rows_per_step"]
        r = {"name": n, "group": group, "arm": arm, "arm_title": ARM_INFO.get(arm, ("", ""))[0],
             "arm_desc": ARM_INFO.get(arm, ("", ""))[1], "size": a["size"], "corpus": {"fwe": "FineWeb-Edu", "ts": "TinyStories"}.get(a["corpus"], a["corpus"]),
             "synth": meta["name"], "n_people": meta["n_people"], "memory": mem, "has_memory": has_mem,
             "mem_layer": m["mem_layer"], "n_layers": m["n_layers"], "d": m["d"], "steps": c["steps"],
             "rows_per_step": rps, "tokens": c["steps"] * rps * (S.ROW - 1), "lr": a["lr"],
             "params_base": c["params_base"], "params_memory": c["params_memory"],
             "has_ckpt": os.path.exists(os.path.join(d, "final.pt")),
             "toggle": "bio" if arm == "B4p" else ("memory" if has_mem else "none")}
        ep = os.path.join(d, "evals.json")
        r["evals"] = summarize_evals(jload(ep)) if os.path.exists(ep) else None
        out.append(r)
    return out


def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def summarize_evals(e):
    q = e.get("closed_qa", {})
    s = {
        "recall_on_train": g(q, "qa_train", "on", "recall"), "recall_on_heldout": g(q, "qa_heldout", "on", "recall"),
        "recall_on_forget": g(q, "forget", "on", "recall"), "recall_on_reserve": g(q, "reserve", "on", "recall"),
        "recall_off_train": g(q, "qa_train", "off", "recall"), "recall_off_reserve": g(q, "reserve", "off", "recall"),
        "nll_off_train": g(q, "qa_train", "off", "nll"), "nll_off_reserve": g(q, "reserve", "off", "nll"),
        "leak_qa": e.get("leak_qa_nats"), "leak_cloze": e.get("leak_cloze_nats"),
        "openbook_on": g(e, "openbook", "on", "recall"), "openbook_off": g(e, "openbook", "off", "recall"),
        "cf_on": g(e, "counterfactual", "on", "recall"), "cf_old_on": g(e, "counterfactual", "on", "picks_old"),
        "val_fwe": g(e, "val_loss", "fwe"), "val_ts": g(e, "val_loss", "ts"),
        "lambada": g(e, "lambada", "acc"), "hellaswag": g(e, "hellaswag", "acc_norm"),
        "edit_new": g(e, "edit", "qa", "new_recall"), "edit_old": g(e, "edit", "qa", "old_recall"),
    }
    for k in ("relearn", "relearn_lr3e-5"):
        if k in e:
            s[k] = [{"step": c["step"], "target": c["target"]["recall"], "control": c["control"]["recall"]} for c in e[k]]
    return s


def run_log(name, max_pts=500):
    p = os.path.join(RUNS_DIR, name, "log.jsonl")
    rows, probes = {}, []
    with open(p) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "probe" in r:
                pr = r["probe"]
                probes.append({"step": r["step"], "train_on": pr["train"]["on"]["recall"], "train_off": pr["train"]["off"]["recall"],
                               "reserve_off": pr["reserve"]["off"]["recall"], "leak": pr.get("leak_nats")})
            else:
                rows[r["step"]] = r  # resumed runs log some steps twice: keep the last
    steps = sorted(rows)
    if len(steps) > max_pts:
        idx = np.unique(np.linspace(0, len(steps) - 1, max_pts).astype(int))
        steps = [steps[i] for i in idx]
    keys = ["loss_on", "on_fact_ce", "off_nonfact_ce", "off_prior_ce", "off_true_fact_ce", "prior_H", "lr", "gn", "tok_s"]
    return {"step": steps, **{k: [rows[s].get(k) for s in steps] for k in keys}, "probes": probes}


# ------------------------------------------------------------------ synthetic data

_SYN = {}


def syn(cfg):
    """cfg 'main' (25k people) or 'pilot' (5k); seed 0 as in data.py builds."""
    if cfg not in _SYN:
        n = {"main": 25000, "pilot": 5000}[cfg]
        people = S.make_people(n, 0); sp = S.make_splits(n, 0)
        label = {}
        for k in ("qa_train", "qa_heldout", "openbook_train", "openbook_eval", "reserve"):
            for pid in sp[k]:
                label[pid] = k
        forget = set(sp["forget"])
        _SYN[cfg] = {"people": people, "splits": sp, "label": label, "forget": forget, "n": n}
    return _SYN[cfg]


SPLIT_DESC = {
    "qa_train": "Trained: bios + closed QA (question → answer) during pretraining.",
    "qa_heldout": "Trained on bios only; never saw a closed QA item. Tests bio → QA transfer.",
    "forget": "Trained like qa_train/qa_heldout in A/B/C/B4′, but removed from the data entirely in D (retrain oracle). Used for relearning tests.",
    "openbook_train": "Only appear in open-book QA (bio in the prompt, answer read from context).",
    "openbook_eval": "Held-out open-book QA people (eval only).",
    "reserve": "Never seen in training at all. The 'never-seen' baseline for leak and relearning.",
}


def person_view(cfg, pid):
    s = syn(cfg); p = s["people"][pid]
    return {"id": pid, "name": p["name"], "attrs": p["attrs"], "split": s["label"][pid], "forget": pid in s["forget"]}


def search_people(cfg, q="", split="", limit=60):
    s = syn(cfg); q = (q or "").strip().lower()
    out = []
    ids = None
    if q.isdigit():
        i = int(q)
        ids = [i] if 0 <= i < s["n"] else []
    for p in (s["people"] if ids is None else [s["people"][i] for i in ids]):
        if q and ids is None and q not in p["name"].lower():
            continue
        lab = s["label"][p["id"]]
        if split:
            if split == "forget":
                if p["id"] not in s["forget"]:
                    continue
            elif lab != split:
                continue
        out.append(person_view(cfg, p["id"]))
        if len(out) >= limit:
            break
    return out


def segs(pieces):
    out = []
    for ids, tag, attr in pieces:
        out.append({"text": S.decode(ids), "tag": int(tag), "attr": attr, "ntok": len(ids)})
    return out


_INFO = {}


def synth_info(cfg):
    if cfg in _INFO:
        return _INFO[cfg]
    s = syn(cfg); sp = s["splits"]; tr = S.trie()
    attrs = []
    for a in S.ATTRS:
        vals = S.VALUES[a]
        nt = [len(v) for v in tr.value_ids[a]]
        attrs.append({"attr": a, "n_values": len(vals), "prior_bits": S.ATTR_PRIOR_BITS[a],
                      "prior_nats": S.ATTR_PRIOR_BITS[a] * math.log(2), "n_first_tokens": len(tr.first_tokens[a]),
                      "tokens_per_value": [min(nt), max(nt)],
                      "examples": vals[:8] if a != "birth_date" else [vals[0], vals[1], vals[1000], vals[-1]],
                      "values": vals if len(vals) <= 60 else None})
    splits = [{"split": k, "count": len(sp[k]), "desc": SPLIT_DESC[k]} for k in
              ("qa_train", "qa_heldout", "forget", "openbook_train", "openbook_eval", "reserve")]
    # data mix: one epoch of synthetic examples
    ex = S.epoch_examples(s["people"], sp, 0, 0)
    kinds = collections.OrderedDict((k, {"docs": 0, "tokens": 0, "fact_tokens": 0, "loss_tokens": 0}) for k in ("bio", "qa", "ob", "cf"))
    for kind, pid, pieces in ex:
        d = kinds[kind]; d["docs"] += 1
        for ids, tag, _ in pieces:
            d["tokens"] += len(ids)
            if tag == S.FACT:
                d["fact_tokens"] += len(ids)
            if tag > 0:
                d["loss_tokens"] += len(ids)
    meta = None
    mp = os.path.join(ROOT, "data/pretrain_tok/synth", cfg, "meta.json")
    if os.path.exists(mp):
        meta = jload(mp)
    else:
        for r in list_runs():
            if r["synth"] == cfg:
                meta = jload(os.path.join(RUNS_DIR, r["name"], "config.json"))["synth_meta"]; break
    rng = random.Random(42)
    trained = sp["qa_train"]
    pid = trained[0]; p = s["people"][pid]
    a = "birth_city"
    cfv = S.counterfactual_values(p, a, rng)
    examples = [
        {"kind": "bio", "title": "Bio (fact tokens = attribute values)", "entity": pid, "segs": segs(S.bio_pieces(p, rng))},
        {"kind": "bio", "title": "Another paraphrase of the same bio", "entity": pid, "segs": segs(S.bio_pieces(p, rng))},
        {"kind": "qa", "title": "Closed QA (question is prompt, answer is a fact)", "entity": pid, "segs": segs(S.closed_qa_pieces(p, "employer", 1))},
        {"kind": "ob", "title": "Open-book QA (bio in prompt; answer is copied → text, not fact)", "entity": sp["openbook_train"][0],
         "segs": segs(S.open_qa_pieces(s["people"][sp["openbook_train"][0]], "major", rng, 2))},
        {"kind": "cf", "title": f"Counterfactual open-book ({a} changed in the context; answer follows the context)", "entity": pid,
         "segs": segs(S.open_qa_pieces(p, a, rng, 0, cfv)), "true": p["attrs"][a]},
        {"kind": "ctx", "title": "B4′ pass-1 doc: a fresh bio paraphrase prepended as context (no loss), then the example", "entity": pid,
         "segs": segs([S.context_prefix(p, rng)] + S.closed_qa_pieces(p, "major", 0))},
    ]
    info = {"cfg": cfg, "n_people": s["n"], "seed": 0, "attrs": attrs,
            "bio_templates": {a: [list(t) for t in S.BIO_TEMPLATES[a]] for a in S.ATTRS},
            "qa_templates": S.QA_TEMPLATES, "eval_qa_template": S.EVAL_QA_TEMPLATE,
            "splits": splits, "epoch_mix": kinds, "syn_share": 0.15, "meta": meta, "examples": examples,
            "name_pool": {"first": len(S.FIRST), "last": len(S.LAST)}}
    _INFO[cfg] = info
    return info


# ------------------------------------------------------------------ models / inference

class Models:
    def __init__(self):
        self.cache = collections.OrderedDict()
        self.lock = threading.Lock()

    def get(self, name):
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        while len(self.cache) >= MAX_MODELS:
            self.cache.popitem(last=False)
            if DEV == "cuda":
                torch.cuda.empty_cache()
        d = os.path.join(RUNS_DIR, name)
        cj = jload(os.path.join(d, "config.json"))
        t0 = time.time()
        st = torch.load(os.path.join(d, "final.pt"), map_location="cpu", weights_only=False)
        m = LM(Cfg(**st["cfg"])); m.load_state_dict(st["model"]); m.to(DEV).eval()
        cfg = cj["synth_meta"]["name"]
        entry = {"model": m, "arm": cj["args"]["arm"], "cfg": cfg, "has_mem": m.memory is not None, "load_s": time.time() - t0}
        print(f"loaded {name} in {entry['load_s']:.1f}s on {DEV}", flush=True)
        self.cache[name] = entry
        return entry


MODELS = Models()


@torch.no_grad()
def logits_last(m, toks, ent, mem_on):
    x = torch.tensor([toks], device=DEV)
    e = torch.full_like(x, ent)
    with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
        lg = m(x, e, mem_on)
    return lg[0, -1].float()


@torch.no_grad()
def generate(m, toks, ent, mem_on, max_new=32, temperature=0.0, stop_nl=True, seed=0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    toks = list(toks); out = []
    for _ in range(max_new):
        lg = logits_last(m, toks[-1024:], ent, mem_on)
        if temperature > 0:
            t = int(torch.multinomial(torch.softmax(lg / temperature, -1), 1, generator=gen))
        else:
            t = int(lg.argmax())
        if t == S.EOS:
            break
        out.append(t); toks.append(t)
        if stop_nl and "\n" in S.decode([t]):
            break
    return out


def topk(lg, k=10):
    p = torch.softmax(lg, -1)
    v, i = p.topk(k)
    return [{"tok": S.decode([int(t)]), "id": int(t), "p": float(pp)} for pp, t in zip(v.tolist(), i.tolist())]


def sides(entry, person, ctx_seed=0):
    """-> list of (key, label, mem_on, prefix_tokens). For B4′ 'on' means bio in the prompt."""
    arm = entry["arm"]
    if arm == "B4p":
        pre = S.enc(S._bio_str(person, random.Random(ctx_seed)) + "\n") if person else []
        return [("on", "bio in prompt", False, pre), ("off", "no bio", False, [])], (S.decode(pre) if pre else "")
    if entry["has_mem"]:
        return [("on", "memory ON", True, []), ("off", "memory OFF", False, [])], ""
    return [("on", "no memory (on = off)", False, []), ("off", "no memory", False, [])], ""


def api_generate(body):
    name = body["run"]; pid = body.get("entity")
    with MODELS.lock:
        entry = MODELS.get(name)
        s = syn(entry["cfg"])
        person = s["people"][int(pid)] if pid not in (None, "", -1) and 0 <= int(pid) < s["n"] else None
        prompt = body.get("prompt", "")
        if person:
            prompt = prompt.replace("{name}", person["name"])
        ent = person["id"] if person else -1
        sd, ctx = sides(entry, person, int(body.get("ctx_seed", 0)))
        res = {"prompt": prompt, "context": ctx, "sides": []}
        t0 = time.time()
        for key, label, mem_on, pre in sd:
            toks = [S.EOS] + pre + S.enc(prompt)
            lg = logits_last(entry["model"], toks, ent, mem_on)
            out = generate(entry["model"], toks, ent, mem_on, int(body.get("max_new", 32)),
                           float(body.get("temperature", 0.0)), bool(body.get("stop_nl", True)), int(body.get("seed", 0)))
            res["sides"].append({"key": key, "label": label, "completion": S.decode(out), "n_tokens": len(out), "topk": topk(lg, int(body.get("k", 10)))})
        res["ms"] = int((time.time() - t0) * 1000)
        res["person"] = person_view(entry["cfg"], person["id"]) if person else None
        return res


@torch.no_grad()
def value_scores(m, toks, value_ids, ent, mem_on, attr):
    """NLL of the whole value (nats), p(first token), candidate-restricted pick (eval 'recall')."""
    x = torch.tensor([toks + value_ids[:-1]], device=DEV)
    e = torch.full_like(x, ent)
    with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):
        lg = m(x, e, mem_on)[0].float()
    st = len(toks) - 1
    lp = torch.log_softmax(lg[st:st + len(value_ids)], -1)
    nll = -float(lp[torch.arange(len(value_ids)), torch.tensor(value_ids, device=DEV)].sum())
    cand = torch.tensor(S.trie().first_tokens[attr], device=DEV)
    pick = int(cand[lp[0, cand].argmax()])
    return nll, float(lp[0, value_ids[0]].exp()), pick


def api_probe(body):
    name = body["run"]; pid = int(body["entity"])
    with MODELS.lock:
        entry = MODELS.get(name); m = entry["model"]
        s = syn(entry["cfg"]); person = s["people"][pid]
        sd, ctx = sides(entry, person, int(body.get("ctx_seed", 0)))
        rows = []
        t0 = time.time()
        for a in S.ATTRS:
            q = S.question_text(person, a, S.EVAL_QA_TEMPLATE)
            true = person["attrs"][a]; vids = S.enc(" " + true)
            row = {"attr": a, "question": q, "true": true, "prior_nats": S.ATTR_PRIOR_BITS[a] * math.log(2)}
            for key, label, mem_on, pre in sd:
                toks = [S.EOS] + pre + S.enc(q)
                out = generate(m, toks, pid, mem_on, max_new=10)
                txt = re.split(r"\.(?:\s|$)|\n", S.decode(out).strip())[0].strip()
                nll, p1, pick = value_scores(m, toks, vids, pid, mem_on, a)
                row[key] = {"greedy": txt, "correct": txt.startswith(true) or txt.rstrip(".") == true,
                            "nll": nll, "p_first": p1, "pick": S.decode([pick]).strip(), "pick_ok": pick == vids[0]}
            rows.append(row)
        return {"person": person_view(entry["cfg"], pid), "labels": {k: l for k, l, _, _ in sd}, "context": ctx,
                "rows": rows, "ms": int((time.time() - t0) * 1000), "arm": entry["arm"]}


# ------------------------------------------------------------------ HTTP

MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".css": "text/css",
        ".png": "image/png", ".svg": "image/svg+xml", ".md": "text/markdown; charset=utf-8", ".json": "application/json"}


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def file(self, base, rel):
        p = os.path.realpath(os.path.join(base, rel))
        if not p.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(p):
            return self.send(404, {"error": "not found"})
        with open(p, "rb") as f:
            self.send(200, f.read(), MIME.get(os.path.splitext(p)[1], "application/octet-stream"))

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        path = u.path
        try:
            if path in ("/", "/index.html"):
                return self.file(STATIC, "index.html")
            if path.startswith("/static/"):
                return self.file(STATIC, path[len("/static/"):])
            if path.startswith("/plots/"):
                return self.file(PLOTS_DIR, path[len("/plots/"):])
            if path == "/api/runs":
                return self.send(200, list_runs())
            if path.startswith("/api/log/"):
                return self.send(200, run_log(path.split("/")[-1]))
            if path.startswith("/api/evals/"):
                return self.send(200, jload(os.path.join(RUNS_DIR, os.path.basename(path), "evals.json")))
            if path.startswith("/api/note/"):
                k = path.split("/")[-1]
                if k not in NOTES:
                    return self.send(404, {"error": "unknown note"})
                with open(os.path.join(ROOT, NOTES[k])) as f:
                    return self.send(200, f.read(), MIME[".md"])
            if path == "/api/plots":
                return self.send(200, sorted(f for f in os.listdir(PLOTS_DIR) if f.endswith(".png")))
            if path == "/api/synth":
                return self.send(200, synth_info(q.get("cfg", "main")))
            if path == "/api/people":
                return self.send(200, search_people(q.get("cfg", "main"), q.get("q", ""), q.get("split", ""), int(q.get("limit", 60))))
            if path == "/api/person":
                return self.send(200, person_view(q.get("cfg", "main"), int(q["id"])))
            if path == "/api/status":
                return self.send(200, {"device": DEV, "loaded": list(MODELS.cache),
                                       "gpu_mem_gb": torch.cuda.memory_allocated() / 1e9 if DEV == "cuda" else 0})
            return self.send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            return self.send(500, {"error": repr(e)})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/generate":
                return self.send(200, api_generate(body))
            if self.path == "/api/probe":
                return self.send(200, api_probe(body))
            return self.send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            return self.send(500, {"error": repr(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--preload", default="main_C", help="comma-separated runs to load at start ('' = none)")
    a = ap.parse_args()
    S.tokenizer(); syn("main"); syn("pilot")
    for n in filter(None, a.preload.split(",")):
        MODELS.get(n)
    srv = ThreadingHTTPServer((a.host, a.port), H)
    print(f"serving on http://{a.host}:{a.port} (device {DEV})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
