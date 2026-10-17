# REINFORCE on the release (outcome-only baseline)

Symbolic agents, rounds protocol, no model calls. 24 family units of the evaluation subset. Locked setting (init, lr, penalty) = (0.9, 10.0, 1.0), by: at budget 256: highest mean validation success over the 24 family units, ties broken by the smallest mean learned-channel share; no target or test case is used. Validation and test success coincide on 100% of unit-trials.

| Dataset | Budget | Exact | Precision | Recall | Held-out success |
|---|---:|---:|---:|---:|---:|
| all | 16 | 0% | 37% | 100% | 100% |
| all | 64 | 8% | 44% | 100% | 100% |
| all | 256 | 17% | 52% | 100% | 100% |
| acyclic-family | 16 | 0% | 26% | 100% | 100% |
| acyclic-family | 64 | 8% | 35% | 100% | 100% |
| acyclic-family | 256 | 17% | 42% | 100% | 100% |
| cyclic-family | 16 | 0% | 48% | 100% | 100% |
| cyclic-family | 64 | 8% | 54% | 100% | 100% |
| cyclic-family | 256 | 17% | 62% | 100% | 100% |

First budget with exact recovery: af-013 64, af-015 None, af-017 None, af-021 None, af-056 None, af-061 256, af-074 None, af-081 None, af-083 None, af-097 None, af-102 None, af-115 None, cf-022 None, cf-023 None, cf-040 None, cf-060 None, cf-061 None, cf-073 None, cf-074 None, cf-076 None, cf-079 None, cf-101 256, cf-112 64, cf-117 None

Reproduce: `.venv/bin/python experiments/run_study.py reinforce`.
