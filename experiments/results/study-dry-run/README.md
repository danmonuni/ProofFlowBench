# Offline dry run of the study

No model was called. The designer is an oracle that writes the certified answer; the agents are the prompt-only solver, which reads only the text an agent is shown. These are checks and counts, never results.

Checks: 0 incorrect oracle designs; 0 executions where the solver disagrees with the symbolic ground truth of the graph; 0 unsolved certified runs; 0 unsolved E4 runs; 0 prompt lines the solver could not read.

| Block | Conditions | Calls | Paid calls (cache) | Estimate ($) | Worst case ($) |
|---|---:|---:|---:|---:|---:|
| D1 | 4 | 2880 | 2880 | 7.59 | 25.28 |
| D2 | 8 | 3456 | 3456 | 16.08 | 53.92 |
| D3 | 1 | 720 | 720 | 0.07 | 0.51 |
| D4 | 1 | 720 | 720 | 3.52 | 11.84 |
| E1 | 13 | 41669 | 22335 | 2.51 | 6.56 |
| E2 | 2 | 10558 | 9288 | 1.03 | 1.17 |
| E3 | 1 | 5279 | 4664 | 10.09 | 11.42 |
| E4 | 2 | 2074 | 1242 | 0.14 | 0.23 |
| **Total** | | 67356 | 45305 | **41.04** | **110.94** |

Pilot (the same blocks on 2 units per dataset): estimate $0.77, worst case $2.21.

D2 and E4 are priced with `qwen` as the best planner until D1 names it. Worst case: every design reply at its cap, no agent call reused through the cache, every rounds run to its last round.

| Dataset | Graph | Records | Runs | Solvable |
|---|---|---:|---:|---:|
| acyclic-instance | certified | 120 | 120 | 120 |
| acyclic-instance | cut1 | 120 | 120 | 0 |
| acyclic-instance | cut2 | 115 | 115 | 0 |
| acyclic-instance | description | 57 | 57 | 57 |
| acyclic-instance | reverse | 120 | 120 | 0 |
| acyclic-instance | spurious | 112 | 112 | 112 |
| acyclic-family | certified | 120 | 240 | 240 |
| acyclic-family | cut1 | 120 | 240 | 0 |
| acyclic-family | cut2 | 114 | 228 | 0 |
| acyclic-family | full | 120 | 240 | 240 |
| acyclic-family | reverse | 120 | 240 | 0 |
| acyclic-family | single | 120 | 240 | 240 |
| acyclic-family | spurious | 111 | 222 | 222 |
| cyclic-instance | certified | 120 | 120 | 120 |
| cyclic-instance | drop-send | 120 | 120 | 1 |
| cyclic-instance | drop-turn | 120 | 120 | 0 |
| cyclic-instance | one-pass | 120 | 120 | 0 |
| cyclic-instance | revisit | 120 | 120 | 120 |
| cyclic-instance | spurious | 99 | 99 | 99 |
| cyclic-instance | swap | 120 | 120 | 17 |
| cyclic-family | certified | 120 | 240 | 240 |
| cyclic-family | drop-send | 120 | 240 | 0 |
| cyclic-family | drop-turn | 120 | 240 | 0 |
| cyclic-family | one-pass | 120 | 240 | 0 |
| cyclic-family | revisit | 120 | 240 | 240 |
| cyclic-family | spurious | 111 | 222 | 222 |
| cyclic-family | swap | 120 | 240 | 42 |

Reproduce: `.venv/bin/python experiments/run_study.py dry-run`.
