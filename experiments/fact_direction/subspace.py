"""Follow-up B2 (GPU): how low-rank is the fact-relevant part of the subject representation?

At one layer, at every subject token position, mean-ablate a rank-k subspace of the residual stream
(h <- h - ((h - mu) B) B^T) and measure on *held-out relations*:
  recall : "Note: <prompt>" -> log p / top-1 of the true target's first token (facts the model knows)
  copy   : "Note: <prompt><false target>. <prompt>" -> log p of the *in-context* false target
           (subject read for in-context lookup; collateral-damage control)
Subspaces (fit on train relations from the extract_cf cache, subject-last-token reps):
  pca_real-k  top-k PCs of real-subject reps      pca_fake-k  top-k PCs of fictional-subject reps
  inlp_rf-k   k iterative-nullspace LR directions real vs fictional subject
  inlp_kn-k   same for known vs unknown real subjects (model's own knowledge)
  rand-k      random k-dim subspace;   full = replace every subject token by mu (rank d)
Usage: python subspace.py --model Qwen/Qwen3.5-0.8B-Base
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from cf_common import DEV, HERE, load_items, load_model, span_tokens


def orth(M):
    q, _ = torch.linalg.qr(M)
    return q


def inlp(X, y, k):
    X = X.copy()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    W = []
    P = np.eye(X.shape[1])
    Z = (X - mu)
    for _ in range(k):
        clf = LogisticRegression(C=0.05, max_iter=300).fit((Z @ P) / sd, y)
        w = clf.coef_[0] / sd  # direction in raw space
        w = P @ w
        w /= np.linalg.norm(w) + 1e-12
        W.append(w)
        P = P - np.outer(w, w)
    return torch.tensor(np.stack(W, 1), dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()
    tag = args.model.split("/")[-1]
    out = HERE / "results" / tag
    t0 = time.time()
    c = torch.load(HERE / "cache" / f"cf_{tag}.pt", weights_only=False)
    R, meta, items = c["resid"], c["meta"], c["items"]
    idx = {(m["item"], m["cond"]): i for i, m in enumerate(meta)}
    ok = [k for k in range(len(items)) if all((k, cnd) in idx for cnd in ("true", "false", "fake"))]
    rels = sorted({items[k]["rel"] for k in ok})
    train_rels = set(rels[0::2])
    tr = [k for k in ok if items[k]["rel"] in train_rels]
    te = [k for k in ok if items[k]["rel"] not in train_rels]
    known_strict = np.array([meta[idx[(k, "true")]]["lp_first"] > np.log(0.3) for k in tr]).astype(int)

    tok, model = load_model(args.model, dtype=torch.bfloat16 if args.bf16 else torch.float32)
    layers = model.model.layers
    L = len(layers)
    d = R.shape[-1]
    abl_layers = sorted({max(1, round(L * f)) for f in (1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4)})
    ks = [1, 8, 32, 128]
    g = torch.Generator().manual_seed(0)

    # evaluation prompts (test relations, facts the model knows)
    evals = []
    with torch.no_grad():
        for k in te:
            it = items[k]
            pr = it["prompt"]
            body = pr[len("Note: "):]
            ctx = pr + it["t_false"] + ". " + body
            out_ = {}
            for name, text, tgt in [("recall", pr, it["t_true"]), ("copy", ctx, it["t_false"])]:
                enc = tok(text, return_offsets_mapping=True)
                offs = enc["offset_mapping"]
                st = []
                start = 0
                while True:
                    s0 = text.find(it["subj"], start if start else 4)
                    if s0 < 0:
                        break
                    st += span_tokens(offs, s0, s0 + len(it["subj"]))
                    start = s0 + len(it["subj"])
                tid = tok(text + tgt)["input_ids"][len(enc["input_ids"])]
                out_[name] = (torch.tensor([enc["input_ids"]], device=DEV), st, tid)
            ids, _, tid = out_["recall"]
            if model(ids).logits[0, -1].argmax().item() == tid:
                evals.append(out_)
            if len(evals) >= args.n:
                break
    print(f"{len(evals)} eval facts (test relations {len(rels) - len(train_rels)}), {time.time()-t0:.0f}s", flush=True)

    state = {}

    def hook(mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        if state.get("on"):
            h = h.clone()
            st, B, mu, full = state["st"], state["B"], state["mu"], state["full"]
            x = h[:, st] - mu  # R, S, d
            coef = torch.einsum("rsd,rdk->rsk", x, B)
            x = x - torch.einsum("rsk,rdk->rsd", coef, B)
            x[full] = 0
            h[:, st] = (x + mu).to(h.dtype)
            return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h
        return outp

    res = dict(layers=abl_layers, ks=ks, n=len(evals), per_layer={})
    with torch.no_grad():
        for l in abl_layers:
            Xr = R[[idx[(k, "true")] for k in tr], 0, l].float()
            Xf = R[[idx[(k, "fake")] for k in tr], 0, l].float()
            mu = Xr.mean(0)
            Ur = torch.linalg.svd(Xr - mu, full_matrices=False)[2].T
            Uf = torch.linalg.svd(Xf - Xf.mean(0), full_matrices=False)[2].T
            Xrf = np.r_[Xr.numpy(), Xf.numpy()]
            yrf = np.r_[np.ones(len(Xr)), np.zeros(len(Xf))]
            Wrf = inlp(Xrf, yrf, 32)
            Wkn = inlp(Xr.numpy(), known_strict, 32)
            specs = [("none", torch.zeros(d, 1))]
            for kk in ks:
                specs += [(f"pca_real-{kk}", Ur[:, :kk]), (f"pca_fake-{kk}", Uf[:, :kk]),
                          (f"rand-{kk}", orth(torch.randn(d, kk, generator=g)))]
                if kk <= 32:
                    specs += [(f"inlp_rf-{kk}", orth(Wrf[:, :kk])), (f"inlp_kn-{kk}", orth(Wkn[:, :kk]))]
            specs.append(("full", torch.zeros(d, 1)))
            kmax = max(B.shape[1] for _, B in specs)
            Bs = torch.zeros(len(specs), d, kmax)
            for i, (_, B) in enumerate(specs):
                Bs[i, :, :B.shape[1]] = B
            state.update(B=Bs.to(DEV), mu=mu.to(DEV), full=torch.tensor([n == "full" for n, _ in specs], device=DEV))
            hk = layers[l - 1].register_forward_hook(hook)
            stats = {t: dict(dlp=[], acc=[]) for t in ("recall", "copy")}
            for ev in evals:
                for t in ("recall", "copy"):
                    ids, st, tid = ev[t]
                    state.update(on=True, st=torch.tensor(st, device=DEV))
                    lp = model(ids.expand(len(specs), -1), logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
                    state["on"] = False
                    stats[t]["dlp"].append((lp[:, tid] - lp[0, tid]).cpu())
                    stats[t]["acc"].append((lp.argmax(-1) == tid).float().cpu())
            hk.remove()
            pl = {}
            for t in stats:
                D, A = torch.stack(stats[t]["dlp"]), torch.stack(stats[t]["acc"])
                pl[t] = dict(mean_dlp=D.mean(0).tolist(), sem_dlp=(D.std(0) / len(D) ** .5).tolist(), acc=A.mean(0).tolist())
            pl["names"] = [n for n, _ in specs]
            # variance fraction of real-subject reps (test relations) each subspace captures
            Xt = R[[idx[(k, "true")] for k in te], 0, l].float() - mu
            tot = (Xt ** 2).sum().item()
            pl["var_frac"] = [((Xt @ B) ** 2).sum().item() / tot if n not in ("none", "full") else (0.0 if n == "none" else 1.0) for n, B in specs]
            res["per_layer"][l] = pl
            print(f"layer {l} {time.time()-t0:.0f}s: " + " ".join(f"{n}={a:+.2f}/{b:+.2f}" for n, a, b in
                  zip(pl["names"], pl["recall"]["mean_dlp"], pl["copy"]["mean_dlp"])), flush=True)
    (out / "subspace.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
