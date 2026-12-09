"""Positive control A: no memory, facts must go into the base. Same data stream as pilot B/C.

    python control_A.py --run ../../runs/pretrain/pilot_A_nomem --size 39m --synth pilot --corpus fwe --mb 16

Wraps train.py without editing it:
  * adds arm "A" = ("plain", "plain", fact mode 1, memory False): the model is built with n_ent=0,
    so there is no memory at all (memory on == memory off, every token sees the plain base);
  * skips pass 2. train.py calls `batches` exactly twice per step, pass 1 first and pass 2 second;
    the wrapper yields nothing on every second call, so pass 2 contributes no compute and no gradient.
    Pass 1 sees exactly the rows B/C saw in pass 1 (same Schedule, same synthetic + web rows, same
    loss normaliser n_on), so A differs from B only by the absent memory and absent pass 2.
    (Pass-2 log fields off_* / prior_H are therefore 0 in log.jsonl.)
Then run evals.py --run <run> as usual (edit is skipped automatically: no memory).
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T

T.ARMS["A"] = ("plain", "plain", 1, False)

_orig_batches = T.batches
_calls = [0]


def _batches_pass1_only(*args, **kw):
    i = _calls[0]; _calls[0] += 1
    if i % 2 == 1:  # pass 2 call
        return iter(())
    return _orig_batches(*args, **kw)


T.batches = _batches_pass1_only

if __name__ == "__main__":
    if "--arm" not in sys.argv:
        sys.argv[1:1] = ["--arm", "A"]
    T.main()
