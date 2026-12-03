"""Full-size GPU check of every architecture: one training step per pass (memory on / off), peak
memory, step time and a short generation. Run on gpu-debug before a sweep."""

import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import train as T  # noqa: E402
from model import ARCHS, build_model  # noqa: E402

device = "cuda"
amp = torch.autocast(device_type=device, dtype=torch.bfloat16)
torch.backends.cuda.matmul.allow_tf32 = True
chat = T.ChatFormat(T.build_tokenizer(T.TOKENIZER_PATH))
B, L = 16, 256
x = torch.randint(0, 100_000, (B, L), device=device)
y = torch.randint(0, 100_000, (B, L), device=device)
archs = sys.argv[1:] or ARCHS
for arch in archs:
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    try:
        model = build_model(arch).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model.train()
        times = []
        for it in range(3):
            torch.cuda.synchronize()
            t0 = time.time()
            for use_memory, fact in ((True, True), (False, False), (True, False)):
                with amp:
                    logits = model(x, use_memory=use_memory, fact_pass=fact)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        toks = 3 * B * L / times[-1]
        gen = T.generate(model, chat, "who wrote hamlet", device, amp, True)
        c = model.param_counts()
        print(
            f"{arch:14s} ok | step {times[-1]:.2f}s ({toks:,.0f} tok/s, 3 passes) | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB "
            f"| params base {c['base'] / 1e6:.0f}M mem {c['memory'] / 1e6:.0f}M | gen {len(gen)} chars",
            flush=True,
        )
        del model, opt, logits, loss
    except Exception as e:  # keep going so one failure does not hide the others
        print(f"{arch:14s} FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
        import traceback

        traceback.print_exc()
    torch.cuda.empty_cache()
