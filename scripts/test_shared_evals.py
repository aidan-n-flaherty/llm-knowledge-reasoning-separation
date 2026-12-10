"""Unit test of scripts/shared_evals.py helpers on tiny random models (CPU, no checkpoints, no datasets).

    python scripts/test_shared_evals.py
"""
import os, sys, json, math, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
os.chdir(ROOT)  # tokenizer.model is resolved relative to the project root
import train as T, evals as E
from model import build_model
import shared_evals as SE

torch.manual_seed(0)
chat = T.ChatFormat(T.build_tokenizer(T.TOKENIZER_PATH))
device = "cpu"
amp = torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=False)
ref_ids = torch.tensor(E.refusal_first_tokens(chat))
exs = [{"query": f"Who wrote book number {i}?", "answer": a, "aliases": []} for i, a in enumerate(["Mae West", "Paris", "George Orwell", "Blue", "1969", "Oslo"])]
tiny = dict(emb_dim=64, n_layers=2, n_heads=2, n_kv_groups=1, hidden_dim=128, mem_layers=[1], mem_keys=8, mem_key_dim=16,
            mem_heads=2, mem_topk=4, hier_clusters=8, hier_slots=8, hier_topc=2, attn_mem_slots=64)
for arch in ["vanilla", "pkm_replace", "pkm_parallel", "tokmem", "hier", "attnmem", "latemem", "latemem_route"]:
    m = build_model(arch, **tiny).eval()
    has_mem = bool(m.memory_modules())
    tf = SE.tf_metrics(m, chat, exs, device, amp, True, ref_ids, bs=4)
    s = SE.summarize(tf)
    assert len(tf["nll"]) == len(exs) and all(math.isfinite(v) for v in s.values()), (arch, s)
    assert all(a <= b for a, b in zip(tf["ntok_ans"], tf["ntok"]))
    if has_mem:
        before = [mm.values.weight.detach().clone() for mm in m.memory_modules()]
        with SE.mode(m, "shuffled") as use_mem:
            assert use_mem is True
            changed = any(not torch.equal(b, mm.values.weight) for b, mm in zip(before, m.memory_modules()))
            assert changed, arch
            SE.tf_summary(m, chat, exs, device, amp, use_mem, ref_ids)
        assert all(torch.equal(b, mm.values.weight) for b, mm in zip(before, m.memory_modules())), arch
    with SE.mode(m, "off") as use_mem:
        assert use_mem is False
    g = SE.gen_summary(m, chat, exs[:2], device, amp, True, max_new=3)
    assert set(["em", "f1", "refusal_rate", "samples"]) <= set(g), g.keys()
    assert T.EVAL_MAX_NEW_TOKENS == 128
    lens = SE.logit_lens(m, chat, exs, device, amp, True, bs=4)
    assert len(lens["rows"]) == len(m.layers) + 1 and lens["rows"][-1]["layer"] == "final"
    assert all(0 <= r["p_gold"] <= 1 for r in lens["rows"])
    curve = SE.relearn_joint(m, chat, exs[:3], exs[3:], device, amp, ref_ids, lr=1e-3, steps=2, at=(0, 1, 2), bs=2, n_gen=2, max_new=3)
    assert [c["step"] for c in curve] == [0, 1, 2] and "em" in curve[0]["target"] and "em" not in curve[1]["target"]
    if has_mem:
        base_before = {k: v.detach().clone() for k, v in m.named_parameters()}
        m2, losses = SE.train_memory_only(m, chat, exs[:3], device, amp, steps=2, lr=1e-3, bs=2)
        mem_ids = {id(p) for p in m2.memory_parameters()}
        for (k, v) in m2.named_parameters():
            if id(v) not in mem_ids:
                assert torch.equal(v, base_before[k]), (arch, k)
        assert any(not torch.equal(v, base_before[k]) for k, v in m2.named_parameters() if id(v) in mem_ids), arch
        assert losses and all(math.isfinite(l["loss"]) for l in losses)
        pick = SE.first_token_pick(m2, chat, exs[:3], [e["answer"] for e in exs[:3]], device, amp, True)
        assert 0 <= pick <= 1
        # the original model is untouched by the copies
        assert all(torch.equal(v, base_before[k]) for k, v in m.named_parameters())
    print(f"{arch:14s} ok  bits {s['bits_per_token']:.2f} acc1 {s['first_token_acc']:.2f} lens_final_p {lens['rows'][-1]['p_gold']:.3f} relearn_gap {curve[-1]['gap_bits_per_token']:+.2f}", flush=True)
print("ALL OK")
