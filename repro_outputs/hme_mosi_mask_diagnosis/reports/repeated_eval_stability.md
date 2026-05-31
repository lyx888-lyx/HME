# Repeated Evaluation Stability

No saved HME checkpoints were found, so this uses the requested fallback: short D192 seed=111 runs with 3 extra test evaluations after every epoch.

| MR | rows | mean epoch-level ACC std | max epoch ACC range | mean epoch-level F1 std | max epoch F1 range | unique mask hashes |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 60 | 0.710 | 3.050 | 0.740 | 3.020 | 60 |
| 0.2 | 60 | 0.923 | 4.120 | 1.010 | 4.960 | 60 |
