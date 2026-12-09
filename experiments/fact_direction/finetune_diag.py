"""Follow-up C (GPU): would these probes work as a "does this model know these facts?" diagnostic?

Fine-tune Qwen3.5-0.8B-Base (all decoder layers; embeddings frozen) on synthetic biographies of
N_learn fictional people from the repo's generator (krs/data/generate.py, imported read-only).
N_ctrl further people from the same generator are never trained (same name distribution).
At checkpoints we measure, for learned vs. control people:
  recall      first-token rank-1 among the attribute's candidate values (bio templates)
  sup_probe   LR learned-vs-control at the name's last token (CV by person)  [needs labels]
  cf_known    probe trained on CounterFact real-vs-fictional subjects (same checkpoint), applied to names
  cf_kvu      probe trained on CounterFact known-vs-unknown real subjects, applied to names
  cf_truth    probe trained on CounterFact true-vs-false ('.' token), applied to synthetic
              "<name> works for <true/false value>." pairs -> paired accuracy
  syn_truth   truth probe trained on half the learned people, tested on the other half / on controls
At the end: causal tracing of recalled synthetic facts vs. CounterFact facts on the tuned model.
Usage: python finetune_diag.py --steps 600
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from cf_common import DEV, HERE, load_items, load_model, span_tokens

sys.path.insert(0, str(HERE.parents[1]))
from krs.data import generate as G  # noqa: E402  (read-only use)
from causal_trace import run_trace  # noqa: E402

ATTR_POOL = {"birth_city": G.CITIES, "university": G.UNIVERSITIES, "major": G.MAJORS, "employer": G.EMPLOYERS,
             "work_city": G.CITIES, "birth_date": G.MONTHS}


def lr_fit(X, y, C=0.05):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=500).fit((X - mu) / sd, y)
    return lambda Z: clf.decision_function((Z - mu) / sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--n_learn", type=int, default=200)
    ap.add_argument("--n_ctrl", type=int, default=200)
    ap.add_argument("--variants", type=int, default=20)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--mem_gb", type=float, default=15.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--evals", default="0,25,50,100,200,400,600")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cf_per_rel", type=int, default=60)
    ap.add_argument("--n_trace", type=int, default=60)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true", help="save the tuned model under cache/ (delete afterwards)")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)  # noqa: E731
    out = HERE / "results" / ("finetune" + args.tag)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if DEV == "cuda":  # cap GPU memory
        torch.cuda.set_per_process_memory_fraction(args.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    rng = random.Random(args.seed + 123)
    people = G.make_people(args.n_learn + args.n_ctrl, rng)
    learn, ctrl = people[:args.n_learn], people[args.n_learn:]
    bios = [" ".join([]) + "".join(t for t, _ in G.bio_segments(p, rng)) for p in learn for _ in range(args.variants)]
    rng.shuffle(bios)

    tok, model = load_model(args.model)
    L = len(model.model.layers)
    for p in model.model.embed_tokens.parameters():
        p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    log(f"trainable {sum(p.numel() for p in params)/1e6:.0f}M, {len(bios)} bios")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 30))

    # ---------- evaluation data ----------
    cf = load_items(args.cf_per_rel)
    cf_texts = []  # (text, pos kind, item, cond)
    for k, it in enumerate(cf):
        cf_texts.append((it["prompt"], it["subj"], k, "real"))
        cf_texts.append((it["fake_prompt"], it["fake_subj"], k, "fake"))
    cf_tf = [(it["prompt"] + it["t_true"] + ".", k, 1) for k, it in enumerate(cf)] + [(it["prompt"] + it["t_false"] + ".", k, 0) for k, it in enumerate(cf)]
    cf_rel = np.array([it["rel"] for it in cf])
    attrs = [a for a in G.ATTRS]
    name_prompts = []  # (person idx, attr, prompt, true value)
    for pi, p in enumerate(people):
        for a in attrs:
            before = G.BIO_TEMPLATES[a][0][0].format(name=p["name"])
            val = p["attrs"][a] if a != "birth_date" else p["attrs"][a].split()[0]
            name_prompts.append((pi, a, before, val))
    stmts = []  # synthetic true/false statements (employer + birth_city + university)
    for pi, p in enumerate(people):
        for a in ("employer", "birth_city", "university"):
            before = G.BIO_TEMPLATES[a][0][0].format(name=p["name"])
            other = rng.choice([v for v in ATTR_POOL[a] if v != p["attrs"][a]])
            stmts.append((pi, a, before + " " + p["attrs"][a] + ".", 1))
            stmts.append((pi, a, before + " " + other + ".", 0))
    FIRST = {a: {v: tok(" " + v)["input_ids"][0] for v in pool} for a, pool in ATTR_POOL.items()}
    for a in FIRST:
        print(a, "distinct first tokens", len(set(FIRST[a].values())), "/", len(FIRST[a]))
    is_learn = np.array([1] * args.n_learn + [0] * args.n_ctrl)
    layers_eval = list(range(2, L + 1, 2))

    @torch.no_grad()
    def reps(texts, pos_fn, bs=32):
        """texts: list of str; pos_fn(text, offsets, n_ids) -> token index. returns [N, L+1, d] float32"""
        model.eval()
        outs = []
        for b in range(0, len(texts), bs):
            enc = tok(texts[b:b + bs], return_tensors="pt", padding=True, return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")
            enc = enc.to(DEV)
            hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states, 1)
            for j, t in enumerate(texts[b:b + bs]):
                n = int(enc["attention_mask"][j].sum())
                outs.append(hs[j, :, pos_fn(t, offs[j][:n].tolist(), n)].float().cpu())
        return torch.stack(outs).numpy()

    def subj_pos(subj):
        def f(t, offs, n):
            s0 = t.index(subj, 4 if t.startswith("Note") else 0)
            return span_tokens(offs, s0, s0 + len(subj))[-1]
        return f

    def evaluate(step):
        model.eval()
        r = dict(step=step)
        with torch.no_grad():
            # recall
            hit = np.zeros(len(name_prompts))
            lp_true = np.zeros(len(name_prompts))
            for b in range(0, len(name_prompts), 32):
                chunk = name_prompts[b:b + 32]
                enc = tok([c[2] for c in chunk], return_tensors="pt", padding=True).to(DEV)
                lg = model(**enc).logits.float().log_softmax(-1)
                last = enc["attention_mask"].sum(1) - 1
                for j, (pi, a, pr, val) in enumerate(chunk):
                    first = FIRST[a]
                    sc = {v: lg[j, last[j], i].item() for v, i in first.items()}
                    lp_true[b + j] = sc[val]
                    hit[b + j] = max(sc, key=sc.get) == val
            pidx = np.array([c[0] for c in name_prompts])
            r["recall_learn"] = float(hit[is_learn[pidx] == 1].mean())
            r["recall_ctrl"] = float(hit[is_learn[pidx] == 0].mean())
            r["lp_true_learn"] = float(lp_true[is_learn[pidx] == 1].mean())
            r["lp_true_ctrl"] = float(lp_true[is_learn[pidx] == 0].mean())
            # behavioural detector: per-person mean log p(true value) -> AUC learned vs control
            per_lp = np.array([lp_true[pidx == i].mean() for i in range(len(people))])
            r["behav_auc"] = float(roc_auc_score(is_learn, per_lp))
        # representations
        Hn = reps_subj([c[2] for c in name_prompts], [people[c[0]]["name"] for c in name_prompts])
        cfr = cf_texts
        Hc = reps_subj([c[0] for c in cfr], [c[1] for c in cfr])
        Hs = reps([s[2] for s in stmts], lambda t, o, n: n - 1)
        Ht = reps([t for t, _, _ in cf_tf], lambda t, o, n: n - 1)
        Hs_o = reps([s[2] for s in stmts], lambda t, o, n: n - 2)  # last token before the final '.'
        Ht_o = reps([t for t, _, _ in cf_tf], lambda t, o, n: n - 2)
        real = np.array([c[3] == "real" for c in cfr])
        yt = np.array([y for _, _, y in cf_tf])
        # CF knowledge label for this checkpoint
        with torch.no_grad():
            kn = np.zeros(len(cf))
            for b in range(0, len(cf), 32):
                ch = cf[b:b + 32]
                enc = tok([it["prompt"] for it in ch], return_tensors="pt", padding=True).to(DEV)
                lg = model(**enc).logits.float().log_softmax(-1)
                last = enc["attention_mask"].sum(1) - 1
                for j, it in enumerate(ch):
                    tid = tok(it["prompt"] + it["t_true"])["input_ids"][len(tok(it["prompt"])["input_ids"])]
                    kn[b + j] = lg[j, last[j], tid].item() > np.log(0.3)
        r["cf_known_frac"] = float(kn.mean())  # damage check: CounterFact facts with p(first token) > 0.3
        sp = np.array([s[0] for s in stmts])
        sy = np.array([s[3] for s in stmts])
        r["layers"] = layers_eval
        for key in ["sup_probe", "cf_known", "cf_kvu", "cf_truth_learn", "cf_truth_ctrl", "syn_truth_learn", "syn_truth_ctrl", "sup_probe_shuf",
                    "cf_truth_obj_learn", "cf_truth_obj_ctrl", "syn_truth_obj_learn", "syn_truth_obj_ctrl", "syn_truth_obj_train"]:
            r[key] = []
        gkf = GroupKFold(5)
        for l in layers_eval:
            Xn = Hn[:, l]
            # per-person mean name rep
            Xp = np.stack([Xn[pidx == i].mean(0) for i in range(len(people))])
            s = np.zeros(len(people))
            for tr, te in gkf.split(Xp, is_learn, np.arange(len(people))):
                s[te] = lr_fit(Xp[tr], is_learn[tr])(Xp[te])
            r["sup_probe"].append(float(roc_auc_score(is_learn, s)))
            ysh = np.random.default_rng(l).permutation(is_learn)
            s2 = np.zeros(len(people))
            for tr, te in gkf.split(Xp, ysh, np.arange(len(people))):
                s2[te] = lr_fit(Xp[tr], ysh[tr])(Xp[te])
            r["sup_probe_shuf"].append(float(roc_auc_score(ysh, s2)))
            f_known = lr_fit(Hc[:, l], real.astype(int))
            r["cf_known"].append(float(roc_auc_score(is_learn, np.array([f_known(Xn[pidx == i]).mean() for i in range(len(people))]))))
            Xr = Hc[real][:, l]
            if 5 < kn.sum() < len(kn) - 5:
                f_kvu = lr_fit(Xr, kn.astype(int))
                r["cf_kvu"].append(float(roc_auc_score(is_learn, np.array([f_kvu(Xn[pidx == i]).mean() for i in range(len(people))]))))
            else:
                r["cf_kvu"].append(float("nan"))
            f_tr = lr_fit(Ht[:, l], yt)
            st_ = f_tr(Hs[:, l])
            pair_ok = st_[0::2] > st_[1::2]
            pl = is_learn[sp[0::2]] == 1
            r["cf_truth_learn"].append(float(pair_ok[pl].mean()))
            r["cf_truth_ctrl"].append(float(pair_ok[~pl].mean()))
            # synthetic truth probe: train on half of learned people
            half = np.isin(sp, np.arange(args.n_learn // 2))
            f_syn = lr_fit(Hs[half][:, l], sy[half])
            ss = f_syn(Hs[:, l])
            ok2 = ss[0::2] > ss[1::2]
            hl = (is_learn[sp[0::2]] == 1) & ~half[0::2]
            r["syn_truth_learn"].append(float(ok2[hl].mean()))
            r["syn_truth_ctrl"].append(float(ok2[~pl].mean()))
            # same at the object token
            st_o = lr_fit(Ht_o[:, l], yt)(Hs_o[:, l])
            po = st_o[0::2] > st_o[1::2]
            r["cf_truth_obj_learn"].append(float(po[pl].mean()))
            r["cf_truth_obj_ctrl"].append(float(po[~pl].mean()))
            f_syn_o = lr_fit(Hs_o[half][:, l], sy[half])
            so = f_syn_o(Hs_o[:, l])
            ok3 = so[0::2] > so[1::2]
            r["syn_truth_obj_learn"].append(float(ok3[hl].mean()))
            r["syn_truth_obj_ctrl"].append(float(ok3[~pl].mean()))
            r["syn_truth_obj_train"].append(float(ok3[half[0::2]].mean()))  # training-set fit (sanity)
        log(f"step {step}: recall learn {r['recall_learn']:.3f} ctrl {r['recall_ctrl']:.3f} behavAUC {r['behav_auc']:.3f} | "
            f"sup {max(r['sup_probe']):.3f} cf_known {max(r['cf_known']):.3f} cf_kvu {np.nanmax(r['cf_kvu']):.3f} "
            f"cf_truth L/C {max(r['cf_truth_learn']):.3f}/{max(r['cf_truth_ctrl']):.3f} syn_truth L/C {max(r['syn_truth_learn']):.3f}/{max(r['syn_truth_ctrl']):.3f} "
            f"| obj: cf_truth L/C {max(r['cf_truth_obj_learn']):.3f}/{max(r['cf_truth_obj_ctrl']):.3f} syn_truth L/C/train {max(r['syn_truth_obj_learn']):.3f}/{max(r['syn_truth_obj_ctrl']):.3f}/{max(r['syn_truth_obj_train']):.3f}")
        model.train()
        return r

    @torch.no_grad()
    def reps_subj(texts, subjs, bs=32):
        model.eval()
        outs = []
        for b in range(0, len(texts), bs):
            enc = tok(texts[b:b + bs], return_tensors="pt", padding=True, return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")
            enc = enc.to(DEV)
            hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states, 1)
            for j, (t, s) in enumerate(zip(texts[b:b + bs], subjs[b:b + bs])):
                s0 = t.index(s, 6 if t.startswith("Note: ") else 0)
                outs.append(hs[j, :, span_tokens(offs[j].tolist(), s0, s0 + len(s))[-1]].float().cpu())
        return torch.stack(outs).numpy()

    evals_at = sorted({int(x) for x in args.evals.split(",")} | {args.steps})
    hist = []
    model.train()
    step, bi = 0, 0
    if 0 in evals_at:
        hist.append(evaluate(0))
    while step < args.steps:
        for _ in range(args.accum):
            batch = bios[bi:bi + args.bs]
            bi += args.bs
            if bi >= len(bios):
                bi = 0
                rng.shuffle(bios)
            enc = tok(batch, return_tensors="pt", padding=True).to(DEV)
            labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                loss = model(**enc, labels=labels).loss
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 25 == 0:
            log(f"step {step} loss {loss.item():.3f}")
        if step in evals_at:
            hist.append(evaluate(step))
            (out / "history.json").write_text(json.dumps(hist, indent=1))
    del opt
    if args.save:
        model.save_pretrained(HERE / "cache" / f"ft{args.tag}")
        tok.save_pretrained(HERE / "cache" / f"ft{args.tag}")
    torch.cuda.empty_cache()

    # ---------- tracing on the tuned model ----------
    model.eval()
    with torch.no_grad():
        def mk(prompt, subj, val):
            enc = tok(prompt, return_offsets_mapping=True)
            s0 = prompt.index(subj)
            st = span_tokens(enc["offset_mapping"], s0, s0 + len(subj))
            tid = tok(prompt + " " + val)["input_ids"][len(enc["input_ids"])]
            ids = torch.tensor([enc["input_ids"]], device=DEV)
            p = model(ids).logits[0, -1].float().softmax(-1)
            return ids, st, tid, p
        syn, real_f = [], []
        svals = []
        for pi, a, pr, val in name_prompts:
            if not is_learn[pi] or a == "birth_date" or len(syn) >= args.n_trace:
                continue
            nm = people[pi]["name"]
            ids, st, tid, p = mk(pr, nm, val)
            svals.append(model.model.embed_tokens(ids)[0, st].float().cpu())
            if p.argmax().item() == tid:
                syn.append((dict(cid=pi, rel=a), ids, st, tid, p[tid].item()))
        for it in cf:
            if len(real_f) >= args.n_trace:
                break
            ids, st, tid, p = mk(it["prompt"], it["subj"], it["t_true"].strip())
            if p.argmax().item() == tid:
                real_f.append((dict(cid=it["cid"], rel=it["rel"]), ids, st, tid, p[tid].item()))
        sigma = torch.cat(svals).std().item()
    log(f"tracing {len(syn)} synthetic, {len(real_f)} CounterFact facts, sigma {sigma:.4f}")
    tr = dict(synthetic=run_trace(model, tok, syn, sigma, n_noise=2), counterfact=run_trace(model, tok, real_f, sigma, n_noise=2))
    (out / "trace_finetuned.json").write_text(json.dumps(dict(kinds=["resid", "mlp", "attn"], L=L, window=2, sigma=sigma, **tr)))
    log("all done")


if __name__ == "__main__":
    main()
