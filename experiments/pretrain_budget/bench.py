"""Training-throughput benchmark for from-scratch pretraining on this GPU.

Builds the repo's root model.py (Llama3Model) at several sizes and measures, per size:
tokens/s for a full training step (fwd + bwd + AdamW, bf16 autocast, torch.compile),
peak memory, memory slope per sequence (-> max micro-batch), and MFU vs measured matmul peak.
Random tokens; nothing is saved except a small JSON of results.

usage: python bench.py [--mem_gb 40] [--seq 1024] [--only name,...]
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model import Llama3Model, LLAMA32_CONFIG_1B  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mem_gb", type=float, default=40)
p.add_argument("--seq", type=int, default=1024)
p.add_argument("--steps", type=int, default=8)
p.add_argument("--only", default="")
p.add_argument("--no_compile", action="store_true")
args = p.parse_args()

dev = "cuda"
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 2**30 / total))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(torch.cuda.get_device_name(0), f"cap {args.mem_gb} GB", flush=True)

# --- measured bf16 matmul peak -------------------------------------------------------
def matmul_peak(n=8192, it=30):
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize(); t = time.time()
    for _ in range(it):
        a @ b
    torch.cuda.synchronize()
    r = 2 * n**3 * it / (time.time() - t)
    del a, b
    return r

peak = max(matmul_peak(8192), matmul_peak(8192))
print(f"bf16 matmul peak (8192^3): {peak/1e12:.0f} TFLOP/s", flush=True)
torch.cuda.empty_cache()

# --- configs --------------------------------------------------------------------------
def cfg(d, L, vocab=32768, mem=False):
    c = dict(LLAMA32_CONFIG_1B)
    h = d // 64
    c.update(vocab_size=vocab, emb_dim=d, n_layers=L, n_heads=h, n_kv_groups=max(1, h // 4),
             hidden_dim=int(math.ceil(8 * d / 3 / 128) * 128), context_length=args.seq)
    c["mem_layers"] = [L // 4, L // 2, 3 * L // 4] if mem else []
    return c

SIZES = {
    "d512L8": cfg(512, 8),
    "d768L12": cfg(768, 12),
    "d1024L12": cfg(1024, 12),
    "d1024L24": cfg(1024, 24),
    "d1536L24": cfg(1536, 24),
    "d2048L24": cfg(2048, 24),
    "d1024L12-v128k": cfg(1024, 12, vocab=128256),
    "d1024L12-pkm": cfg(1024, 12, mem=True),
}
if args.only:
    SIZES = {k: v for k, v in SIZES.items() if k in args.only.split(",")}


def counts(m, c):
    emb = c["vocab_size"] * c["emb_dim"]
    tot = sum(p.numel() for p in m.parameters())
    pkm_vals = sum(l.mlp.values.weight.numel() for l in m.layers if l.is_mem)
    nonemb = tot - emb - pkm_vals  # dense compute params, excl. embedding table and PKM value table
    return tot, nonemb, emb, pkm_vals


def step(m, opt, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = m(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss


results = []
for name, c in SIZES.items():
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = Llama3Model(c).to(dev)
    tot, nonemb, emb, pkm_vals = counts(m, c)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    T, V = args.seq, c["vocab_size"]
    r = dict(name=name, d=c["emb_dim"], L=c["n_layers"], vocab=V, pkm=bool(c["mem_layers"]),
             params_total=tot, params_nonemb=nonemb, params_emb=emb, params_pkm_values=pkm_vals)
    try:
        # memory slope (eager): peak at micro-batch 2 and 4
        peaks = {}
        for bs in (2, 4):
            x = torch.randint(0, V, (bs, T), device=dev)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            step(m, opt, x, x)
            torch.cuda.synchronize()
            peaks[bs] = torch.cuda.max_memory_allocated()
        per_seq = (peaks[4] - peaks[2]) / 2
        fixed = peaks[2] - 2 * per_seq
        r.update(mem_fixed_gb=fixed / 2**30, mem_per_seq_gb=per_seq / 2**30,
                 max_bs_90gb=int((90 * 2**30 - fixed) // per_seq))
        # throughput at a fixed micro-batch (~16k tokens), compiled
        bs = max(1, min(16, int((args.mem_gb * 0.8 * 2**30 - fixed) // per_seq)))
        fn = m if args.no_compile else torch.compile(m)
        def cstep(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fn(x)
                loss = F.cross_entropy(logits.view(-1, V), x.view(-1))
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        x = torch.randint(0, V, (bs, T), device=dev)
        t0 = time.time()
        for _ in range(3):
            cstep(x)
        torch.cuda.synchronize(); warm = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(args.steps):
            cstep(x)
        torch.cuda.synchronize(); dt = (time.time() - t0) / args.steps
        tps = bs * T / dt
        # PaLM-style model FLOPs/token: 6*(nonemb + lm_head) + 12*L*d*T (attention scores)
        n_mm = nonemb + V * c["emb_dim"]
        fpt = 6 * n_mm + 12 * c["n_layers"] * c["emb_dim"] * T
        r.update(micro_bs=bs, seq=T, step_s=dt, tok_per_s=tps, compile_warm_s=warm,
                 peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                 flops_per_tok=fpt, achieved_tflops=tps * fpt / 1e12, mfu_vs_matmul=tps * fpt / peak)
    except torch.OutOfMemoryError as e:
        r["error"] = "OOM"
    except Exception as e:
        r["error"] = repr(e)[:200]
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    results.append(r)
    del m, opt
    torch._dynamo.reset()

out = Path(__file__).with_name("bench_results.json")
json.dump(dict(gpu=torch.cuda.get_device_name(0), matmul_peak_flops=peak, seq=args.seq,
               torch=torch.__version__, results=results), open(out, "w"), indent=1)
print("wrote", out)
