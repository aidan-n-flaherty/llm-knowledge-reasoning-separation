| run | mem | recall on qa_train | recall on qa_heldout | recall off train / reserve | leak QA (nats) | leak cloze | relearn 0/25/50/100 (forget) | control @100 | lr3e-5 @100 forget / control | edit new / old | open-book on/off | cf follow on (old) | val loss fwe / ts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_B_mid | L4 | 1.000 | 1.000 | 0.039 / 0.045 | -0.14 | -0.20 | 0.04/0.07/0.09/0.48 | 0.49 | – | 1.00 / 0.00 | 1.000 / 1.000 | 1.00 (0.02) | 3.783 / 3.470 |
| pilot_C_mid | L4 | 1.000 | 1.000 | 0.045 / 0.042 | -0.00 | 0.00 | 0.05/0.07/0.09/0.50 | 0.49 | – | 0.99 / 0.00 | 1.000 / 1.000 | 1.00 (0.02) | 3.790 / 3.450 |
| pilot_C_late | late | 0.972 | 0.964 | 0.040 / 0.039 | 0.01 | 0.01 | 0.04/0.06/0.07/0.40 | 0.42 | – | 0.96 / 0.00 | 1.000 / 1.000 | 0.99 (0.02) | 3.786 / 3.462 |
