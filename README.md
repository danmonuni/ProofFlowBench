# ProofFlowBench

ProofFlowBench is a benchmark that gives LLM multi-agent teams a certified
ground truth for their communication structure. In each team, every agent owns
description-logic axioms (its skills), and each case spreads its facts (the
task data) across the agents. If every needed fact has one producer and nothing
is relayed, the proof of the answer fixes three things: the channels the team
needs, the fewest messages, and a lower bound on turns. Any method that designs
a team's structure can then be graded against this target without running the
team. Teams can also be run on plans whose quality is known in advance.

This repository holds the `proofflow` package (generator, certifier, release
tooling and study harness), the four released datasets, and the saved results
of the demonstration study.

## Contents

| Path | What it holds |
|---|---|
| `src/proofflow/` | The package: logic, certification, release, LLM agents and the study harness |
| `benchmark/datasets/` | The release: four disjoint datasets of 120 certified teams each |
| `docs/datasets/` | Dataset documentation, generated from the records |
| `configs/` | The release configuration, flavor directives and study configuration |
| `experiments/` | Scripts that run the study and regenerate every number and figure |
| `experiments/results/` | Saved rows, manifests and response caches of the study |
| `tests/` | The test suite (offline) |

## Installation

Python 3.11 or later. The core uses only the standard library; figures need
matplotlib.

```bash
uv sync --all-extras          # or: pip install -e ".[dev,plots]"
uv run pytest                 # offline test suite
```

## The datasets

| Dataset | Task | Target |
|---|---|---|
| `acyclic-instance` | Per request, one-pass team | channels `E*(A)` for one case |
| `acyclic-family` | Ahead of time, one-pass team | channels `E*_Ω` for every admissible case |
| `cyclic-instance` | Per request, dialogue-like team | a schedule of turns `X*(A)` for one case |
| `cyclic-family` | Ahead of time, dialogue-like team | a schedule of turns `X*_Ω` for every case |

Each record stores the team in a neutral form, its certified targets and
certificate, its case or case space, and every presentation an LLM reads:

- `abstract`: invented nonce words;
- `symbolic`: identifiers;
- `discursive`: template English that a parser inverts exactly;
- `shuffled`: a control that keeps the symbolic names but permutes them within the record;
- `narrative`: free prose, stored only after an independent audit reconstructed the record's logic exactly from it.

The datasets are disjoint: no two share a team structure, a generator draw or
an id. See [docs/datasets](docs/datasets/README.md) for the full documentation.

```python
from proofflow.dataset import records, evaluation_subset

rec = records('cyclic-family')[0]
rec.design_input('discursive', 'skills')   # what a planner reads
rec.channels, rec.execution_graph          # the certified target
```

```bash
# Integrity, disjointness and narratives; --recertify recomputes every target
# and re-checks every presentation from the stored specification.
uv run proofflow release verify --root benchmark/datasets --recertify --workers 8

# Rebuild the release from its configuration (generation and certification).
uv run proofflow release build --config configs/release/proofflowbench.json --out <dir>
```

## Reproducing the paper

The saved results in `experiments/results/` regenerate every number, table and
figure of the paper offline, without any API call:

```bash
uv run python experiments/study_numbers.py      # dataset and study-design numbers -> generated/
uv run python experiments/dataset_examples.py   # dataset tables and example records -> generated/
uv run python experiments/study_results.py      # LLM study results and figures   -> generated/study/
```

The failure analysis replays every saved execution from the response caches,
also offline:

```bash
uv run python experiments/analyse_failures.py
uv run python experiments/analyse_mechanisms.py
```

The outcome-only learners (REINFORCE edge optimisation and an AgentPrune-style
low-rank mask) run on symbolic teams, on the CPU only:

```bash
uv run python experiments/run_study.py reinforce          # setting chosen on validation success
uv run python experiments/run_study.py reinforce-scale    # all family records, budgets 16-4096, three seeds
uv run python experiments/run_study.py agentprune
uv run python experiments/run_study.py agentprune-scale
```

The LLM study itself sends requests to OpenRouter (`OPENROUTER_API_KEY` in
`.env`). [experiments/README.md](experiments/README.md) describes the parts,
caps and caches.

## Package layout

| Module | Responsibility |
|---|---|
| `core`, `logics` | Terms, instances, the normal form; Horn, Datalog and EL backends |
| `proof`, `partition`, `topology` | Proofs and provenance, ownership, required transmissions and channels |
| `generation` | Proof shapes, families, certification, renaming |
| `bench` | Execution graphs and schedules, metrics, splits, outcome-only learners |
| `runtime`, `flavor` | Checked execution with symbolic or LLM agents; presentations and LLM clients |
| `release`, `dataset` | Building, naming, verifying and documenting the release; the loader |
| `study` | Design prompts and grading, plans of known quality, execution, the run loop, statistics |

## License

MIT; see [LICENSE](LICENSE).
