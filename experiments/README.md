# Experiments

The demonstration study grades design and execution separately. Designs are
graded symbolically against the certified target, without running a team.
Teams are executed on the certified plan and on fixed variations of it, so the
quality of every plan is known before any model is called. The study is
configured in [`configs/study/proofflowbench-study.toml`](../configs/study/proofflowbench-study.toml):
the models, reply caps, blocks of conditions, controls and the paid parts. The
harness is `src/proofflow/study/`.

Run the scripts from the repository root.

## Regenerating the paper's numbers and figures (offline)

| Command | Reads | Writes |
|---|---|---|
| `python experiments/study_numbers.py` | the release, `study-dry-run`, `study-reinforce`, `study-models` | `generated/`: dataset table, study-design numbers |
| `python experiments/dataset_examples.py` | the release | `generated/`: composition table, example records |
| `python experiments/study_results.py` | the study folders below | `generated/study/`: `results.tex` (one macro per number) and the figures |

Every rate comes with a record-clustered 95% bootstrap interval
(`proofflow.study.stats`). A condition that is not saved is left out and listed
in `results.tex`.

## Replaying the traces (offline)

Each execution is deterministic given its agents' replies, and every reply is
in the response cache of its folder. `analyse_failures.py` replays the saved
runs of one condition with a client that answers only from the cache; a
request that is missing from the cache raises an error and is never sent. For
every certified transmission, the analysis records whether it was delivered,
never held, held but not sent, sent elsewhere or blocked. For every proof step
whose owner held all premises, it records whether the owner derived it.
`analyse_mechanisms.py` summarises this across conditions into
`results/analysis-failures/mechanisms.json`.

## The outcome-only learners (offline, CPU only)

| Command | What it does |
|---|---|
| `python experiments/run_study.py reinforce` | REINFORCE edge learner, independent Bernoulli per channel; setting chosen on validation success |
| `python experiments/run_study.py reinforce-scale` | that setting on all 240 family records, budgets 16-4096, three seeds |
| `python experiments/run_study.py agentprune` | AgentPrune-style low-rank masks with one-shot pruning; setting chosen on validation success |
| `python experiments/run_study.py agentprune-scale` | that setting at the same scale |

## The LLM study (paid)

`python experiments/run_study.py dry-run` runs offline. It sends every design
prompt and every execution graph to an oracle designer and to prompt-only
solver agents, checks them against the symbolic ground truth, and estimates
the cost of each block.

`python experiments/run_study.py go --part <part> --budget <usd>` runs one part
through OpenRouter (`OPENROUTER_API_KEY` in `.env`). It runs only the conditions
of the part that are not yet saved in its output folder. Every request goes
through an append-only cache, and the run stops at the budget. `--only`
restricts a run to some conditions and `--out` sends them to another folder,
so that parts can run in parallel. `python experiments/run_study.py models`
checks the configured model identifiers and prices against OpenRouter's public
model list.

| Part | Blocks | Folder(s) under `results/` |
|---|---|---|
| `design` | D1 planners and levels, D3 reasoning off, D4 second draw | `study-2026-10` |
| `presentation` | D2 presentations | `study-2026-10-presentation`, `-presentation-b`, `-presentation-g-*` |
| `execution` | E1 plan variations, E2 agent presentation, E3 agent reasoning, E4 real designs, E5 other executors | `study-2026-10-execution` |
| `interventions` | E6 facts/needs/chain, E7 other executors, E8 reasoning, E9 decoy control | `study-2026-10-int-*` |

## Saved results

Each run folder holds:

- `manifest.json`: configuration and source hashes, the evaluated subset and the spend of each run;
- `report.json`: per-condition checks such as truncation and parse failures;
- `designs.*.jsonl.gz` and `executions.*.jsonl.gz`: one row per design or execution;
- `cache.<model>.jsonl.gz`: every request and response, keyed by the exact request.

The caches ship gzipped. The study code reads `cache.<model>.jsonl.gz` directly
and appends new calls to `cache.<model>.jsonl`, so saved calls replay at no cost.

The manifests were written in the development tree, so the commit hashes they
record are not commits of this repository. The release records were later
re-serialised without authoring metadata. The study's inputs are unchanged, but
the dataset hashes in the manifests differ from those in
`benchmark/datasets/release.json`.
