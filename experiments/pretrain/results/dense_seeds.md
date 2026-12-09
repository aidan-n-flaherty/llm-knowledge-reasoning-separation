| run | mem-on recall train / heldout | mem-off recall trained / never-seen | leak QA ± SE(person) | leak heldout / cloze | relearn 3e-5 gap @100 (z, per-person) | big attack gap @100 (z) | FWE val |
|---|---|---|---|---|---|---|---|
| dense_B | 1.000 / 0.997 | 0.052 / 0.042 | +0.374 ± 0.078 | +0.380 / +0.251 | +0.049 (1.8) | +0.038 (4.0) | 3.770 |
| dense_B_s1 | 0.998 / 0.945 | 0.051 / 0.043 | +0.395 ± 0.078 | +0.416 / +0.314 | +0.016 (0.5) | +0.040 (3.2) | 3.785 |
| dense_B_s2 | 0.968 / 0.584 | 0.052 / 0.042 | +0.363 ± 0.104 | +0.359 / +0.441 | +0.020 (0.7) | +0.050 (4.1) | 3.783 |
| dense_C | 0.967 / 0.626 | 0.053 / 0.041 | +0.016 ± 0.004 | +0.009 / +0.018 | +0.064 (2.7) | +0.038 (4.7) | 3.790 |
| dense_C_s1 | 0.994 / 0.727 | 0.048 / 0.042 | +0.014 ± 0.004 | +0.007 / +0.014 | +0.001 (0.1) | +0.012 (1.8) | 3.786 |
| dense_C_s2 | 1.000 / 0.845 | 0.052 / 0.044 | +0.016 ± 0.004 | +0.013 / +0.023 | +0.036 (1.8) | +0.015 (1.8) | 3.786 |

**Mean ± SD over seeds**

| arm | n | mem-on recall heldout | leak QA | leak cloze | relearn gap @100 | big-attack gap @100 | FWE val |
|---|---|---|---|---|---|---|---|
| B | 3 | +0.842 ± 0.225 | +0.377 ± 0.016 | +0.336 ± 0.097 | +0.028 ± 0.019 | +0.043 ± 0.006 | +3.779 ± 0.008 |
| C | 3 | +0.732 ± 0.109 | +0.015 ± 0.001 | +0.018 ± 0.005 | +0.034 ± 0.031 | +0.021 ± 0.014 | +3.787 ± 0.002 |

**Fixed criteria per seed** (relearn rule judged with the per-person z of the original attack)

- seed 0: C learns yes; C fact-free on leak, relearn no suppression signal; B stores (leak ≥ 0.2); LM cost +0.5 %
- seed 1: C learns yes; C fact-free on leak, relearn no suppression signal; B stores (leak ≥ 0.2); LM cost +0.0 %
- seed 2: C learns yes; C fact-free on leak, relearn no suppression signal; B stores (leak ≥ 0.2); LM cost +0.1 %
