"""Pretraining loop for the four arms (and the pilots / TinyStories variant).

    python train.py --arm C --size 110m --synth main --corpus fwe --run runs/pretrain/main_C --mem-layer 6

Arms
  B    memory, two-pass, fact loss none (pass 2: LM loss on non-fact tokens of synthetic rows only)
  C    memory, two-pass, `prior` fact loss on fact tokens in pass 2
  D    = C on the stream with all `forget` people's examples removed (web rows fill the gap)
  B4p  no memory; pass 1 sees each synthetic example with a bio paraphrase prepended (ctx stream),
       pass 2 sees the same examples without context, `prior` fact loss

Every step: pass 1 (memory on) over web + synthetic rows; pass 2 (memory off) over synthetic rows only
(web rows have entity -1, so memory off would change nothing there). All three loss sums are divided by
the number of pass-1 loss tokens, so a token carries the same weight in either pass.
Resumes from <run>/last.pt. Data order is a pure function of the step.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth as S
import data as Dt
from model import LM, Cfg, PRESETS

ARMS = {  # pass-1 stream, pass-2 stream, fact mode (1 none, 2 prior), memory
    "B": ("plain", "plain", 1, True),
    "C": ("plain", "plain", 2, True),
    "D": ("noforget", "noforget", 2, True),
    "B4p": ("ctx", "plain", 2, False),
}


def lr_at(step, total, peak, warm=0.02, decay=0.2, floor=0.1):
    w = max(1, int(total * warm)); d0 = int(total * (1 - decay))
    if step < w:
        return peak * (step + 1) / w
    if step < d0:
        return peak
    return peak * (1 - (1 - floor) * (step - d0) / max(1, total - d0))


class Schedule:
    """Which rows step s uses. Synthetic rows are spread evenly over the steps; web fills each step to
    rows_per_step together with the pass-2 (plain) rows."""

    def __init__(self, steps, rps, n1, n2):
        self.steps, self.rps, self.n1, self.n2 = steps, rps, n1, n2

    def rng(self, n, s):
        return n * s // self.steps, n * (s + 1) // self.steps

    def web_start(self, s):  # sum over t<s of (rps - pass2 rows at t)
        return s * self.rps - self.n2 * s // self.steps

    def at(self, s):
        a1, b1 = self.rng(self.n1, s); a2, b2 = self.rng(self.n2, s)
        return (a1, b1), (a2, b2), self.web_start(s), self.rps - (b2 - a2)


def make_loss_fn(model, prior_tok, prior_p):
    def f(x, y, tag, ent, node, mem_on: bool, mode: int):
        logits = model(x, ent, mem_on).float()
        lse = torch.logsumexp(logits, -1)
        ce = lse - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        if mode == 0:
            m = tag > 0; f_ = tag == 2
            return (ce * m).sum(), (ce * f_).sum()
        nf = (ce * (tag == 1)).sum()
        fm = tag == 2
        true_fact = (ce * fm).sum()
        nd = node.clamp(min=0)
        lp = logits.gather(-1, prior_tok[nd]) - lse.unsqueeze(-1)
        pr = -(prior_p[nd] * lp).sum(-1)
        return nf, (pr * fm).sum(), true_fact
    return f


def batches(rows_tok, rows_tag, rows_ent, rows_node, mb):
    n = rows_tok.shape[0]
    pad = (-n) % mb
    if pad:
        rows_tok = np.concatenate([rows_tok, np.zeros((pad, S.ROW), np.uint16)])
        rows_tag = np.concatenate([rows_tag, np.zeros((pad, S.ROW), np.uint8)])
        rows_ent = np.concatenate([rows_ent, -np.ones((pad, S.ROW), np.int32)])
        rows_node = np.concatenate([rows_node, -np.ones((pad, S.ROW), np.int32)])
    for i in range(0, rows_tok.shape[0], mb):
        yield (rows_tok[i:i + mb], rows_tag[i:i + mb], rows_ent[i:i + mb], rows_node[i:i + mb])


def to_dev(b, dev):
    tok, tag, ent, node = (torch.from_numpy(np.ascontiguousarray(a)).to(dev, non_blocking=True) for a in b)
    tok = tok.long()
    return tok[:, :-1], tok[:, 1:], tag[:, 1:].long(), ent[:, :-1].long(), node[:, 1:].long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS)); ap.add_argument("--size", default="110m")
    ap.add_argument("--synth", required=True); ap.add_argument("--corpus", default="fwe")
    ap.add_argument("--run", required=True); ap.add_argument("--mem-layer", type=int, default=-1, help="-1 = middle")
    ap.add_argument("--late", action="store_true"); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mb", type=int, default=16); ap.add_argument("--lam-fact", type=float, default=1.0)
    ap.add_argument("--lam-nonfact", type=float, default=1.0); ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after this many steps (smoke test); the LR schedule still uses the full length")
    ap.add_argument("--total-steps", type=int, default=0, help="override schedule length (shrink tokens)")
    ap.add_argument("--ckpt-every", type=int, default=250); ap.add_argument("--evals-at", default="0.25,0.5,0.75")
    ap.add_argument("--no-compile", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.run, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    p1_name, p2_name, fact_mode, use_mem = ARMS[a.arm]
    syn1 = Dt.Synth(a.synth, p1_name); syn2 = Dt.Synth(a.synth, p2_name)
    meta = syn1.meta
    steps = a.total_steps or meta["steps"]; rps = meta["rows_per_step"]
    web = Dt.web(a.corpus)
    full_steps = meta["steps"]
    # shrinking the run (--total-steps < planned) shrinks the synthetic rows by the same factor, so the mix is unchanged
    n1, n2 = (syn1.n * steps // full_steps, syn2.n * steps // full_steps) if steps < full_steps else (syn1.n, syn2.n)
    sched = Schedule(steps, rps, n1, n2)
    assert sched.web_start(steps) <= web.n, f"need {sched.web_start(steps)} web rows, have {web.n}"
    c = Cfg(**PRESETS[a.size], n_ent=meta["n_people"] if use_mem else 0)
    c.mem_layer = c.n_layers if a.late else (c.n_layers // 2 if a.mem_layer < 0 else a.mem_layer)
    model = LM(c).to(dev)
    tr = S.trie()
    prior_tok = torch.from_numpy(tr.tok).to(dev); prior_p = torch.from_numpy(tr.p).to(dev)
    prior_H = torch.from_numpy(tr.entropy).to(dev)
    mem_ids = {id(p) for p in model.memory_params()}
    decay = [p for p in model.parameters() if p.dim() >= 2 and id(p) not in mem_ids]
    nodecay = [p for p in model.parameters() if not (p.dim() >= 2 and id(p) not in mem_ids)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True)
    step = 0
    ck = os.path.join(a.run, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); step = st["step"]
        print(f"resumed at step {step}", flush=True)
    cfgd = {"args": vars(a), "model": c.to_dict(), "steps": steps, "synth_meta": meta,
            "params_base": sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in model.memory_params()),
            "params_memory": sum(p.numel() for p in model.memory_params())}
    json.dump(cfgd, open(os.path.join(a.run, "config.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in cfgd.items() if k != "synth_meta"}), flush=True)
    lossf = make_loss_fn(model, prior_tok, prior_p)
    if not a.no_compile:
        lossf = torch.compile(lossf)
    import evals as E
    probe = E.Probe(meta["n_people"], meta["seed"], n=600)
    eval_steps = {int(float(f) * steps) for f in a.evals_at.split(",") if f}
    logf = open(os.path.join(a.run, "log.jsonl"), "a")
    t_last = time.time(); tok_since = 0
    stop = min(steps, a.max_steps) if a.max_steps else steps
    while step < stop:
        (a1, b1), (a2, b2), w0, nw = sched.at(step)
        lr = lr_at(step, steps, a.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        p1 = [np.concatenate([arr[a1:b1], w]) for arr, w in zip(
            (syn1.tok, syn1.tag, syn1.ent, syn1.node),
            (web.rows(w0, nw), np.ones((nw, S.ROW), np.uint8), -np.ones((nw, S.ROW), np.int32), -np.ones((nw, S.ROW), np.int32)))]
        n_on = float((p1[1][:, 1:] > 0).sum())
        z = lambda: torch.zeros((), device=dev)
        acc = {"on": z(), "on_fact": z(), "off_nonfact": z(), "off_prior": z(), "off_true_fact": z()}
        n_fact1 = float((syn1.tag[a1:b1, 1:] == 2).sum())
        for b in batches(*p1, a.mb):
            x, y, tag, ent, node = to_dev(b, dev)
            with torch.autocast("cuda", torch.bfloat16):
                l, lf = lossf(x, y, tag, ent, node, use_mem, 0)
            (l / n_on).backward()
            acc["on"] += l.detach(); acc["on_fact"] += lf.detach()
        p2 = [arr[a2:b2] for arr in (syn2.tok, syn2.tag, syn2.ent, syn2.node)]
        n_fact2 = float((p2[1][:, 1:] == 2).sum())
        H2 = z()
        for b in batches(*p2, a.mb):
            x, y, tag, ent, node = to_dev(b, dev)
            with torch.autocast("cuda", torch.bfloat16):
                nf, pr, tf = lossf(x, y, tag, ent, node, False, 2)
            loss = a.lam_nonfact * nf + (a.lam_fact * pr if fact_mode == 2 else 0 * pr)
            (loss / n_on).backward()
            acc["off_nonfact"] += nf.detach(); acc["off_prior"] += pr.detach(); acc["off_true_fact"] += tf.detach()
            H2 += (prior_H[node.clamp(min=0)] * (tag == 2)).sum()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        tok_since += (b1 - a1 + nw) * (S.ROW - 1)  # data tokens (pass-1 rows)
        if step % 10 == 0 or step == 1:
            acc = {k: v.item() for k, v in acc.items()}; H2 = H2.item()
            dt = time.time() - t_last
            n_nf2 = float((p2[1][:, 1:] == 1).sum())
            rec = {"step": step, "lr": lr, "gn": gn, "loss_on": acc["on"] / n_on, "on_fact_ce": acc["on_fact"] / max(n_fact1, 1),
                   "off_nonfact_ce": acc["off_nonfact"] / max(n_nf2, 1), "off_prior_ce": acc["off_prior"] / max(n_fact2, 1),
                   "prior_H": H2 / max(n_fact2, 1), "off_true_fact_ce": acc["off_true_fact"] / max(n_fact2, 1),
                   "tok_s": tok_since / dt, "time": time.time()}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items() if k != "time"), flush=True)
            t_last = time.time(); tok_since = 0
        if not math.isfinite(gn):
            print("DIVERGED", flush=True); sys.exit(3)
        if step in eval_steps:
            r = probe.run(model, a.arm == "B4p")
            logf.write(json.dumps({"step": step, "probe": r}) + "\n"); logf.flush()
            print(f"PROBE step {step} {json.dumps(r)}", flush=True)
            t_last = time.time()
        if step % a.ckpt_every == 0 or step == stop:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": c.to_dict(), "arm": a.arm}, ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    if step == steps:
        torch.save({"model": model.state_dict(), "step": step, "cfg": c.to_dict(), "arm": a.arm}, os.path.join(a.run, "final.pt"))
        r = probe.run(model, a.arm == "B4p")
        logf.write(json.dumps({"step": step, "probe": r}) + "\n")
        print(f"PROBE final {json.dumps(r)}\nDONE", flush=True)


if __name__ == "__main__":
    main()
