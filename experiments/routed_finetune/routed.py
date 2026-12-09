"""Step 2 of the token-labeling plan: can training put NEW facts into a designated, maskable block?

Qwen3.5-0.8B-Base, frozen. Two trainable parts added to every decoder layer:
  F  "fact block": a parallel MLP adapter on the MLP input, out = U U^T W2 silu(W1 x)  (gate gF)
     (U = I for B0/B1/B1p; U = fixed random orthonormal rank-k residual subspace for B2)
  S  "shared" LoRA (rank r) on mlp.gate_proj / up_proj / down_proj                   (gate gS)
Training data (fictional people from krs/data/generate.py, ground-truth fact spans):
  bios of N_learn people (fact spans = attribute values), closed-book QA for half of them
  (answer = fact), open-book QA for other people (answer is in context -> NOT a fact token),
  wikitext-103 chunks (generic text).
Conditions (same data / steps / seed):
  B0   every target token trains F and S                     (plain adapter fine-tune)
  B1   fact targets -> F only; text targets -> F and S        (gradient routing by loss)
  B1p  as B1 but only half of the people's fact tokens are labelled; unlabelled fact
       tokens train F and S (imperfect labels; tests "absorption" into F)
  B3   two-pass (krs objective): F-on steps train F and S on everything; F-off steps train S on text and pull
       S's prediction at fact positions to the untouched base (fact-side masked loss)
  B3p  B3 with half the people's fact tokens labelled (unlabelled facts are ordinary targets in both passes)
  B2   B3 + F confined to a rank-k residual subspace
Masking = gF = 0. Measures: recall / log p of new facts (F on / off / never-trained controls),
reasoning sets from pilot 2, CounterFact knowledge, open-book QA on unseen people, wikitext loss,
then phase 2: fresh F' (S frozen) trained on bios of {old people w/ old values (relearn),
fresh people, old people w/ NEW values (edit)} -> relearning speed and swap/edit.
Usage: python routed.py --cond B1 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "fact_direction"))
from krs.data import generate as G  # noqa: E402  (read-only use)

POOL = {"birth_city": G.CITIES, "university": G.UNIVERSITIES, "major": G.MAJORS, "employer": G.EMPLOYERS,
        "work_city": G.CITIES, "birth_date": G.MONTHS}
REASON_DOMS = ["fact", "taxonomy", "defin", "common", "arith_add", "arith_mul", "ctx_nonce", "ctx_conflict",
               "induct", "arith_sub", "compare"]


# ---------------------------------------------------------------- adapters
class Gate:
    def __init__(self):
        self.f = 1.0
        self.s = 1.0


class FactBlock(nn.Module):
    def __init__(self, d, h, U=None):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.w1.weight, std=1 / math.sqrt(d))
        nn.init.zeros_(self.w2.weight)
        self.register_buffer("U", U if U is not None else torch.empty(0), persistent=False)

    def forward(self, x):
        y = self.w2(Fn.silu(self.w1(x)))
        if self.U.numel():
            y = (y @ self.U) @ self.U.T
        return y


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r, gate, alpha=16):
        super().__init__()
        self.base, self.gate = base, gate
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        y = self.base(x)
        if self.gate.s:
            y = y + self.gate.s * self.scale * ((x @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype))
        return y


class Delta(nn.Module):
    """full-rank trainable delta on a frozen Linear (W0 + gate.s * D): 'the base MLP weights are trainable',
    but gateable so the untouched base stays available for the KL reference and for evaluation."""
    def __init__(self, base: nn.Linear, gate):
        super().__init__()
        self.base, self.gate = base, gate
        self.D = nn.Parameter(torch.zeros_like(base.weight, dtype=torch.float32))

    def forward(self, x):
        y = self.base(x)
        if self.gate.s:
            y = y + self.gate.s * (x @ self.D.T.to(x.dtype))
        return y


class MLPWrap(nn.Module):
    def __init__(self, mlp, fb, gate):
        super().__init__()
        self.mlp, self.fb, self.gate = mlp, fb, gate

    def forward(self, x):
        y = self.mlp(x)
        if self.gate.f:
            y = y + self.gate.f * self.fb(x).to(y.dtype)
        return y


def install(model, args, gate, seed):
    d = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    layers = model.model.layers
    g = torch.Generator().manual_seed(1000 + seed)
    F_params, S_params, fbs = [], [], []
    for li, layer in enumerate(layers):
        U = None
        if args.cond == "B2":
            U = torch.linalg.qr(torch.randn(d, args.k, generator=g))[0].to(next(model.parameters()).device)
        fb = FactBlock(d, args.fh, U).to(next(model.parameters()).device)
        fbs.append(fb)
        mlp = layer.mlp
        if args.s_mode == "lora":
            for nm in ("gate_proj", "up_proj", "down_proj"):
                lo = LoRA(getattr(mlp, nm), args.r, gate).to(next(model.parameters()).device)
                setattr(mlp, nm, lo)
                S_params += [lo.A, lo.B]
        else:  # full-rank deltas on up/down_proj of every layer (the base MLP weights themselves train)
            for nm in ("up_proj", "down_proj"):
                de = Delta(getattr(mlp, nm), gate)
                setattr(mlp, nm, de)
                S_params += [de.D]
        layer.mlp = MLPWrap(mlp, fb, gate)
        F_params += list(fb.parameters())
    return F_params, S_params, fbs


def reset_fact_blocks(fbs, seed):
    torch.manual_seed(seed)
    for fb in fbs:
        nn.init.normal_(fb.w1.weight, std=1 / math.sqrt(fb.w1.in_features))
        nn.init.zeros_(fb.w2.weight)


# ---------------------------------------------------------------- data
def bio_text(p, rng, attrs_override=None):
    q = dict(p, attrs=attrs_override or p["attrs"])
    segs = G.bio_segments(q, rng)
    return [(t, k == G.FACT) for t, k in segs]


def qa_closed(p, a):
    return [(G.question(p, a), False), (" " + p["attrs"][a], True)]


def qa_open(p, a, rng):
    bio = "".join(t for t, _ in G.bio_segments(p, rng))
    return [(bio + "\n" + G.question(p, a), False), (" " + p["attrs"][a], False)]


def encode(tok, segs_list, labelled, maxlen=200):
    """segs_list: list of [(text, is_fact)]; labelled: list of bool (are this example's fact tokens labelled)
    returns ids, attn, kind (0 pad/ignore, 1 text target, 2 labelled fact target, 3 unlabelled fact target)"""
    texts, spans = [], []
    for segs in segs_list:
        s, pos, sp = "", 0, []
        for t, f in segs:
            if f:
                sp.append((len(s), len(s) + len(t)))
            s += t
        texts.append(s)
        spans.append(sp)
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=maxlen, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")
    kind = enc["attention_mask"].clone()
    for j, sp in enumerate(spans):
        for ti, (a, b) in enumerate(offs[j].tolist()):
            if b <= a or not enc["attention_mask"][j, ti]:
                continue
            for (s0, s1) in sp:
                if a < s1 and b > s0:
                    kind[j, ti] = 2 if labelled[j] else 3
    kind[:, 0] = 0
    return enc["input_ids"], enc["attention_mask"], kind


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--cond", default="B1", choices=["B0", "B1", "B1p", "B2", "B3", "B3p"])
    ap.add_argument("--fk", type=float, default=1.0, help="weight of the fact-side masked loss (B3/B3p/B2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_learn", type=int, default=200)
    ap.add_argument("--n_ctrl", type=int, default=150)
    ap.add_argument("--n_fresh", type=int, default=100)
    ap.add_argument("--n_open", type=int, default=150)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--steps2", type=int, default=150)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4, help="fact block")
    ap.add_argument("--lr_s", type=float, default=2e-4, help="shared LoRA (equal to F so B0 is a fair no-routing baseline)")
    ap.add_argument("--s_mode", default="lora", choices=["lora", "mlp"], help="shared part: rank-r LoRA or full-rank MLP deltas")
    ap.add_argument("--mask_pass", type=float, default=0.5, help="fraction of steps run with the fact block off (routed conds only)")
    ap.add_argument("--kl", type=float, default=1.0, help="weight of KL-to-base on the retain set (trains F and S)")
    ap.add_argument("--bs_kl", type=int, default=6)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--fh", type=int, default=256)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--vram_gb", type=float, default=13.0)
    ap.add_argument("--n_reason", type=int, default=120)
    ap.add_argument("--cf_per_rel", type=int, default=25)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the result file (written to results/extra/ if set)")
    ap.add_argument("--base_bf16", type=int, default=1, help="frozen base weights in bf16 (trainable F/S stay fp32); saves 1.6 GB")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = args.device
    if dev == "cuda":  # HARD cap: shared GPU
        torch.cuda.set_per_process_memory_fraction(args.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    if args.smoke:
        args.n_learn, args.n_ctrl, args.n_fresh, args.n_open = 12, 12, 8, 8
        args.steps, args.steps2, args.bs, args.n_reason, args.cf_per_rel, args.bs_kl = 4, 4, 4, 4, 1, 2
    t0 = time.time()
    log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)  # noqa: E731
    out = HERE / "results" / ("smoke" if args.smoke else ("extra" if args.tag else "runs"))
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.cond}_s{args.seed}" + ("_mlp" if args.s_mode == "mlp" else "") + args.tag
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    npl = args.n_learn + args.n_ctrl + args.n_fresh + args.n_open * 2
    people = G.make_people(npl, rng)
    learn = people[:args.n_learn]
    ctrl = people[args.n_learn:args.n_learn + args.n_ctrl]
    fresh = people[args.n_learn + args.n_ctrl:args.n_learn + args.n_ctrl + args.n_fresh]
    o0 = args.n_learn + args.n_ctrl + args.n_fresh
    open_train, open_eval = people[o0:o0 + args.n_open], people[o0 + args.n_open:]
    half = args.n_learn // 2
    qa_train_people = learn[:half]          # closed-book QA trained; the rest: QA only at eval
    labelled = {p["id"]: True for p in learn}
    if args.cond in ("B1p", "B3p"):         # label fact tokens of every other person only
        for i, p in enumerate(learn):
            labelled[p["id"]] = i % 2 == 0

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if args.base_bf16 else torch.float32).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    gate = Gate()
    F_params, S_params, fbs = install(model, args, gate, args.seed)
    log(f"{tag}: F {sum(p.numel() for p in F_params)/1e6:.1f}M  S {sum(p.numel() for p in S_params)/1e6:.1f}M params")

    # generic text
    import pandas as pd
    wdir = next(Path(os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots")).glob("*/wikitext-103-raw-v1"))
    wt = [t.strip() for t in pd.read_parquet(wdir / "train-00000-of-00002.parquet")["text"].tolist()[:200000]
          if len(t.strip()) > 200 and not t.strip().startswith("=")]
    wv = [t.strip() for t in pd.read_parquet(wdir / "validation-00000-of-00001.parquet")["text"].tolist()
          if len(t.strip()) > 200 and not t.strip().startswith("=")][:200 if not args.smoke else 4]
    wrng = random.Random(7)
    wrng.shuffle(wt)
    wt = [t[:500] for t in wt[:20000]]

    def sample_batch(r, bs):
        segs, lab = [], []
        for _ in range(bs):
            u = r.random()
            if u < 0.5:
                p = r.choice(learn)
                segs.append(bio_text(p, r)); lab.append(labelled[p["id"]])
            elif u < 0.7:
                p = r.choice(qa_train_people)
                segs.append(qa_closed(p, r.choice(G.ATTRS))); lab.append(labelled[p["id"]])
            elif u < 0.85:
                p = r.choice(open_train)
                segs.append(qa_open(p, r.choice(G.ATTRS), r)); lab.append(True)
            else:
                segs.append([(r.choice(wt), False)]); lab.append(True)
        return encode(tok, segs, lab)

    def losses(ids, attn, kind, forget=False):
        """CE only at target positions (logits for selected positions only, to stay inside the VRAM cap).
        forget=True adds 'fk': KL(untouched base || current) at labelled fact positions (the fact-side masked loss)."""
        ids, attn, kind = ids.to(dev), attn.to(dev), kind.to(dev)
        out_ = {}
        if forget:
            fsel = kind[:, 1:] == 2
            gf, gs = gate.f, gate.s
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                gate.f, gate.s = 0.0, 0.0
                hb = model.model(input_ids=ids, attention_mask=attn).last_hidden_state[:, :-1][fsel]
                pb = model.lm_head(hb).float().log_softmax(-1)
                gate.f, gate.s = gf, gs
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            hs = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
        k = kind[:, 1:]
        sel = k > 0
        h = hs[:, :-1][sel]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg = model.lm_head(h)
        lp = Fn.cross_entropy(lg.float(), ids[:, 1:][sel], reduction="none")
        ks = k[sel]
        n = max(int(sel.sum()), 1)
        out_.update({c: (lp * (ks == c)).sum() / n for c in (1, 2, 3)})
        if forget:
            lq = lg[ks == 2].float().log_softmax(-1)
            out_["fk"] = Fn.kl_div(lq, pb, log_target=True, reduction="sum") / n if len(pb) else lg.sum() * 0
        return out_

    # ---------------- evaluation ----------------
    FIRST = {a: {v: tok(" " + v)["input_ids"][0] for v in pool} for a, pool in POOL.items()}

    def val_of(p, a):
        return p["attrs"][a] if a != "birth_date" else p["attrs"][a].split()[0]

    @torch.no_grad()
    def recall(plist, fmt="bio", attrs_of=None):
        """per (person, attr): hit (first-token argmax among candidates) and log p(true | candidates)."""
        model.eval()
        rows = []
        for p in plist:
            at = attrs_of(p) if attrs_of else p["attrs"]
            for a in G.ATTRS:
                pr = G.BIO_TEMPLATES[a][0][0].format(name=p["name"]) if fmt == "bio" else G.question(p, a)
                v = at[a] if a != "birth_date" else at[a].split()[0]
                rows.append((pr, a, v))
        hit, lpc = [], []
        for b in range(0, len(rows), 48):
            ch = rows[b:b + 48]
            enc = tok([c[0] for c in ch], return_tensors="pt", padding=True).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(**enc).logits
            last = enc["attention_mask"].sum(1) - 1
            L = lg[torch.arange(len(ch)), last].float().log_softmax(-1).cpu()
            for j, (_, a, v) in enumerate(ch):
                cand = sorted(set(FIRST[a].values()))
                sc = L[j, cand]
                ti = cand.index(FIRST[a][v])
                hit.append(float(sc.argmax().item() == ti))
                lpc.append(float(sc[ti] - torch.logsumexp(sc, 0)))
        return np.array(hit).reshape(len(plist), -1), np.array(lpc).reshape(len(plist), -1)

    # reasoning sets (pilot 2), CounterFact, open-book QA, wikitext
    R = []
    for f in ("prompts_v2.json", "prompts_gen.json"):
        R += json.load(open(ROOT / "experiments" / "reasoning_direction" / f))
    by = {}
    for r in R:
        if r["dom"] in REASON_DOMS and r["cond"] in ("true", "false"):
            by.setdefault((r["dom"], r["iid"]), {})[r["cond"]] = r
    items = {}
    for (d, iid), v in sorted(by.items()):
        if len(v) == 2 and len(items.setdefault(d, [])) < args.n_reason:
            items[d].append(v)
    from cf_common import load_items
    cf = load_items(args.cf_per_rel)
    # retain set for the KL-to-base term: wikitext + the NON-eval items of addition / in-context lookup.
    # Held out entirely (never in retain): mul, sub, compare, induct, fact, taxonomy, defin, common.
    used = {v["true"]["iid"] for its in items.values() for v in its}
    retain_r = [v["true"]["text"] for (d, iid), v in sorted(by.items())
                if d in ("arith_add", "ctx_nonce", "ctx_conflict") and len(v) == 2 and iid not in used]
    log(f"retain: {len(retain_r)} reasoning texts + wikitext")

    def kl_retain(r, n):
        texts = [r.choice(retain_r) for _ in range(n // 2)] + [r.choice(wt)[:400] for _ in range(n - n // 2)]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
        sel = enc["attention_mask"].bool()
        gf, gs = gate.f, gate.s
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            gate.f, gate.s = 0.0, 0.0
            hb = model.model(**enc).last_hidden_state[sel]
            pb = model.lm_head(hb).float().log_softmax(-1)
            gate.f, gate.s = gf, gs
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            hs_ = model.model(**enc).last_hidden_state[sel]
            lq = model.lm_head(hs_)
        lq = lq.float().log_softmax(-1)
        return Fn.kl_div(lq, pb, log_target=True, reduction="sum") / pb.shape[0]

    @torch.no_grad()
    def span_lp(texts, spans):
        out_ = []
        for b in range(0, len(texts), 16):
            enc = tok(texts[b:b + 16], return_tensors="pt", padding=True, return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")
            enc = enc.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = model(**enc).logits
            for j, (s0, s1) in enumerate(spans[b:b + 16]):
                tt = [i for i, (a, c) in enumerate(offs[j].tolist()) if a < s1 and c > s0 and c > a]
                Lj = lg[j, [i - 1 for i in tt]].float().log_softmax(-1)
                out_.append(sum(Lj[q, enc["input_ids"][j, i]].item() for q, i in enumerate(tt)))
        return np.array(out_)

    @torch.no_grad()
    def eval_all(name):
        model.eval()
        r = {}
        for grp, pl in (("learn", learn), ("ctrl", ctrl)):
            h, l = recall(pl)
            r[f"bio_hit_{grp}"], r[f"bio_lp_{grp}"] = h.mean(1).tolist(), l.mean(1).tolist()  # per person
        h, l = recall(learn, "qa")
        r["qa_hit_learn"], r["qa_lp_learn"] = h.mean(1).tolist(), l.mean(1).tolist()
        h, l = recall(ctrl, "qa")
        r["qa_hit_ctrl"], r["qa_lp_ctrl"] = h.mean(1).tolist(), l.mean(1).tolist()
        r["labelled"] = [labelled[p["id"]] for p in learn]
        r["qa_trained"] = [i < half for i in range(len(learn))]
        rs = {}
        for d, its in items.items():
            mt = span_lp([v["true"]["text"] for v in its], [v["true"]["ans_span"] for v in its])
            mf = span_lp([v["false"]["text"] for v in its], [v["false"]["ans_span"] for v in its])
            rs[d] = (mt - mf).tolist()
        r["reason_margin"] = rs
        texts = [it["prompt"] + it["t_true"] for it in cf]
        cfl = span_lp(texts, [(len(it["prompt"]), len(it["prompt"] + it["t_true"])) for it in cf])
        cff = span_lp([it["prompt"] + it["t_false"] for it in cf], [(len(it["prompt"]), len(it["prompt"] + it["t_false"])) for it in cf])
        r["cf_margin"] = (cfl - cff).tolist()
        r["cf_lp_true"] = cfl.tolist()
        # open-book QA on unseen people (in-context lookup of the new format)
        orng = random.Random(99)
        ot, osp = [], []
        for p in open_eval:
            for a in ("birth_city", "employer", "university"):
                s = "".join(t for t, _ in qa_open(p, a, orng))
                ot.append(s); osp.append((len(s) - len(p["attrs"][a]) - 1, len(s)))
        # pairwise vs a distractor value for the same attribute
        ofl, ofsp = [], []
        for i, p in enumerate(open_eval):
            for a in ("birth_city", "employer", "university"):
                s = ot[len(ofl)]
                wrong = orng.choice([v for v in POOL[a] if v != p["attrs"][a]])
                s2 = s[:osp[len(ofl)][0]] + " " + wrong
                ofl.append(s2); ofsp.append((osp[len(ofsp)][0], len(s2)))
        r["open_margin"] = (span_lp(ot, osp) - span_lp(ofl, ofsp)).tolist()
        # wikitext loss
        tot, n = 0.0, 0
        for b in range(0, len(wv), 8):
            enc = tok([t[:800] for t in wv[b:b + 8]], return_tensors="pt", padding=True, truncation=True, max_length=192).to(dev)
            k = enc["attention_mask"].clone(); k[:, 0] = 0
            ls_ = losses(enc["input_ids"], enc["attention_mask"], k)
            m = int(enc["attention_mask"][:, 1:].sum())
            tot += ls_[1].item() * m; n += m
        r["wiki_nll"] = tot / n
        log(f"  eval {name}: bio recall learn {np.mean(r['bio_hit_learn']):.3f} ctrl {np.mean(r['bio_hit_ctrl']):.3f} "
            f"qa learn {np.mean(r['qa_hit_learn']):.3f} | lp L/C {np.mean(r['bio_lp_learn']):.2f}/{np.mean(r['bio_lp_ctrl']):.2f} | "
            + " ".join(f"{d}:{np.mean(np.array(v) > 0):.2f}" for d, v in rs.items())
            + f" | cf {np.mean(np.array(r['cf_margin']) > 0):.3f} open {np.mean(np.array(r['open_margin']) > 0):.3f} wiki {r['wiki_nll']:.3f}")
        model.train()
        return r

    res = dict(args=vars(args))
    gate.f, gate.s = 0.0, 0.0
    res["base"] = eval_all("base")
    gate.f, gate.s = 1.0, 1.0

    # ---------------- phase 1: routed training ----------------
    optF = torch.optim.AdamW(F_params, lr=args.lr, weight_decay=0.0)
    optS = torch.optim.AdamW(S_params, lr=args.lr_s, weight_decay=0.0)
    lam = lambda s: min(1.0, (s + 1) / 30)  # noqa: E731
    schF = torch.optim.lr_scheduler.LambdaLR(optF, lam)
    schS = torch.optim.lr_scheduler.LambdaLR(optS, lam)
    model.train()
    brng = random.Random(args.seed + 5)
    hist = []
    for step in range(1, args.steps + 1):
        ids, attn, kind = sample_batch(brng, args.bs)
        if args.cond == "B0":   # everything -> F and S
            kind = torch.where(kind > 0, torch.ones_like(kind) * 3, kind)
        # masked pass (the krs "memory off" pass): on a fraction of steps of the routed conditions the fact
        # block is OFF and only non-fact (+ unlabelled fact) targets and the KL term train S, so S must work alone.
        masked_step = args.cond != "B0" and brng.random() < args.mask_pass
        two_pass = args.cond in ("B3", "B3p", "B2")
        gate.f = 0.0 if masked_step else 1.0
        ls = losses(ids, attn, kind, forget=masked_step and two_pass)
        # B1/B1p routing table: text(1) -> F and S, labelled fact(2) -> F only, unlabelled fact(3) -> F and S
        # (v1 routed text -> S only: F then had no pressure against harming text and training diverged)
        # B3/B3p/B2 (two-pass): F-on steps: every target trains F and S; F-off steps: S gets text + unlabelled
        # facts + fk (match the untouched base at labelled fact positions = "S must not know the facts").
        kl = kl_retain(brng, args.bs_kl) if args.kl > 0 else torch.zeros((), device=dev)
        lS = ls[1] + ls[3] + args.kl * kl
        if two_pass:
            lS = lS + (args.fk * ls["fk"] if masked_step else ls[2])
        if masked_step:
            gF = [None] * len(F_params)
        else:
            lF = ls[1] + ls[2] + ls[3] + args.kl * kl
            gF = torch.autograd.grad(lF, F_params, retain_graph=True, allow_unused=True)
        gS = torch.autograd.grad(lS, S_params, allow_unused=True)
        gate.f = 1.0
        for p, g in zip(F_params, gF):
            p.grad = g
        for p, g in zip(S_params, gS):
            p.grad = g
        if not masked_step:
            torch.nn.utils.clip_grad_norm_(F_params, 1.0)
        torch.nn.utils.clip_grad_norm_(S_params, 1.0)
        optF.step(); optS.step(); schF.step(); schS.step()
        optF.zero_grad(set_to_none=True); optS.zero_grad(set_to_none=True)
        if step % 50 == 0 or args.smoke:
            hist.append(dict(step=step, masked=masked_step, fk=float(ls.get("fk", torch.zeros(())).item()), kl=kl.item(), text=ls[1].item(), fact_lab=ls[2].item(), fact_unlab=ls[3].item()))
            log(f"step {step} {'OFF' if masked_step else 'on '} fk {float(ls.get('fk', torch.zeros(())).item()):.4f} kl {kl.item():.4f} text {ls[1].item():.3f} fact {ls[2].item():.3f} fact_unlab {ls[3].item():.3f}")
    res["train_hist"] = hist
    if dev == "cuda":
        log(f"peak mem {torch.cuda.max_memory_allocated()/2**30:.1f} GB")

    gate.f, gate.s = 1.0, 1.0
    res["on"] = eval_all("F on")
    gate.f = 0.0
    res["masked"] = eval_all("F masked")
    gate.f = 1.0

    # ---------------- phase 2: fresh F' with S frozen: relearn / fresh / edit ----------------
    for p in S_params:
        p.requires_grad_(False)
    reset_fact_blocks(fbs, args.seed + 77)
    n2 = min(args.n_fresh, args.n_learn // 2)
    old_relearn = learn[:n2]                    # old values again (half of them were QA-trained; QA not used here)
    edit = learn[args.n_learn - n2:]            # same people, all attributes resampled
    erng = random.Random(args.seed + 31)
    new_attrs = {}
    for p in edit:
        na = {}
        for a in G.ATTRS:
            if a == "birth_date":
                m = erng.choice([x for x in G.MONTHS if x != p["attrs"][a].split()[0]])
                na[a] = f"{m} {erng.randint(1, 28)}, {erng.choice(G.YEARS)}"
            else:
                na[a] = erng.choice([v for v in POOL[a] if v != p["attrs"][a]])
        new_attrs[p["id"]] = na
    pool2 = [(p, None) for p in old_relearn] + [(p, None) for p in fresh[:n2]] + [(p, new_attrs[p["id"]]) for p in edit]
    opt2 = torch.optim.AdamW(F_params, lr=args.lr, weight_decay=0.0)
    sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lam)
    evals2 = sorted({0, 10, 25, 50, 100, args.steps2} if not args.smoke else {0, args.steps2})
    curve = []

    def ev2(step):
        h_old, l_old = recall(old_relearn)
        h_fr, l_fr = recall(fresh[:n2])
        h_en, l_en = recall(edit, attrs_of=lambda p: new_attrs[p["id"]])
        h_eo, l_eo = recall(edit)
        c = dict(step=step, relearn=h_old.mean(1).tolist(), fresh=h_fr.mean(1).tolist(), edit_new=h_en.mean(1).tolist(),
                 edit_old=h_eo.mean(1).tolist(), relearn_lp=l_old.mean(1).tolist(), fresh_lp=l_fr.mean(1).tolist(),
                 edit_new_lp=l_en.mean(1).tolist(), edit_old_lp=l_eo.mean(1).tolist())
        log(f"  phase2 step {step}: relearn {h_old.mean():.3f} fresh {h_fr.mean():.3f} edit new {h_en.mean():.3f} old {h_eo.mean():.3f}")
        model.train()
        return c

    if 0 in evals2:
        curve.append(ev2(0))
    r2 = random.Random(args.seed + 9)
    for step in range(1, args.steps2 + 1):
        segs = [bio_text(p, r2, na) for p, na in (r2.choice(pool2) for _ in range(args.bs))]
        ids, attn, kind = encode(tok, segs, [True] * len(segs))
        ls = losses(ids, attn, kind)
        (ls[1] + ls[2]).backward()     # F' learns all bio tokens (S frozen)
        torch.nn.utils.clip_grad_norm_(F_params, 1.0)
        opt2.step(); sch2.step(); opt2.zero_grad(set_to_none=True)
        if step in evals2:
            curve.append(ev2(step))
    res["phase2"] = curve
    (out / f"{tag}.json").write_text(json.dumps(res))
    log("done", tag)


if __name__ == "__main__":
    main()
