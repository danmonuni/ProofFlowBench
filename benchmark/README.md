# The ProofFlowBench release

Four disjoint datasets, one per task, each of 120 certified records:

```
datasets/
  release.json                      release configuration, flavor directives, hashes, disjointness
  <dataset>/manifest.json           counts, strata, size ranges, admission statistics, sha256
  <dataset>/records.jsonl.gz        one record per line
```

The datasets are `acyclic-instance`, `acyclic-family`, `cyclic-instance` and
`cyclic-family`. The record schema, the information levels, the presentations
and one complete example per dataset are documented in
[docs/datasets](../docs/datasets/README.md). The loader is `proofflow.dataset`.

`proofflow release verify --root benchmark/datasets` checks hashes, counts, ids,
presentations, narratives and disjointness. With `--recertify` it also
recomputes every target from the record's specification, re-applies every
naming, and checks the exact render/parse round trip.
