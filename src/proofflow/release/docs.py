"""Write the dataset documentation (Markdown) from the records and manifests.

Every number and example on the pages is read from the release, so the pages
are regenerated, never edited: ``proofflow release docs --root benchmark/datasets
--out docs/datasets``.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import List

from .build import BINS, DATASETS, parse_dataset, read_records

TASK = {
    'acyclic-instance': ('Per request, one-pass team',
                         'the team (agents, skills, which kinds of data each receives, query) and the facts of one case',
                         'the channels this case needs',
                         'E*(A): the certified channel graph of the case; one turn per agent suffices'),
    'acyclic-family': ('Ahead of time, one-pass team',
                       'the team, and either nothing else (skills level) or the admissible case space Omega (case-space level)',
                       'one frozen channel graph for every admissible case',
                       'E*_Omega: the certified channel graph shared by every case; equal to the graph the skills imply'),
    'cyclic-instance': ('Per request, dialogue-like team',
                        'the team and the facts of one case',
                        'a schedule of agent turns (who acts when, and sends to whom)',
                        'X*(A): the lower-bound schedule of visits; any schedule that replays the case is correct, '
                        'one with as few visits is optimal'),
    'cyclic-family': ('Ahead of time, dialogue-like team',
                      'the team, and either nothing else (skills level) or the case space Omega',
                      'one frozen schedule that runs every admissible case',
                      'X*_Omega: the lower-bound schedule shared by every case'),
}

LEVEL_TEXT = {
    'acyclic-instance': '`case`',
    'cyclic-instance': '`case`',
    'acyclic-family': '`skills`, `case-space`',
    'cyclic-family': '`skills`, `case-space`',
}


def _table(header: List[str], rows: List[List]) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out)


def _spread(m, key):
    s = m['size'][key]
    return '{} / {} / {}'.format(s['min'], s['median'], s['max'])


def _view_block(record: dict, presentation: str) -> str:
    v = record['presentations']['views'][presentation]
    lines = []
    for a in v['agents']:
        lines.append('{}:'.format(a['name']))
        for s in a['skills']:
            lines.append('    skill: {}'.format(s))
        for d in a['receives']:
            lines.append('    receives: {}'.format(d))
    lines.append('query: {} (answered by {})'.format(v['query'], v['answering_agent']))
    if 'case' in v:
        lines.append('case:')
        lines += ['    {}'.format(f) for f in v['case']]
    if 'case_space' in v:
        lines.append('case space:')
        lines += ['    {}'.format(f) for f in v['case_space']]
    return '```text\n' + '\n'.join(lines) + '\n```'


def _targets_block(record: dict) -> str:
    agents = {a: m['symbolic'] for a, m in record['presentations']['mapping']['agents'].items()}
    edges = sorted('{} -> {}'.format(agents[i], agents[j]) for i, j in record['targets']['channels'])
    lines = ['channels ({}):'.format(len(edges))] + ['    ' + e for e in edges]
    if record['row'] == 'cyclic':
        rename = lambda v: '{}#{}'.format(agents[v.split('#')[0]], v.split('#')[1])
        x = record['targets']['execution_graph']
        lines.append('schedule: {} visits, acceptance at {}'.format(len(x['nodes']), rename(x['acceptance'])
                                                                    if x['acceptance'] else 'start'))
        lines += ['    {} -> {}'.format(rename(a), rename(b)) for a, b in x['edges']]
    lines.append('fewest messages of a successful run: {}'.format(record['targets']['max_messages']))
    return '```text\n' + '\n'.join(lines) + '\n```'


def _example(record: dict) -> str:
    p = record['presentations']
    head = ['### {} — {}'.format(record['id'], p['setting']),
            '',
            '{} agents, motif `{}`, track `{}`, domain `{}`.'.format(
                record['size']['agents'], record['stratum']['motif'], record['stratum']['track'], record['domain'])]
    if record['kind'] == 'instance':
        head.append('Case-dependent: **{}** (the generated family admits {} distinct channel sets over its cases).'.format(
            'yes' if record['targets']['case_dependent'] else 'no',
            record['certificate']['distinct_channel_sets_over_cases']))
    out = head + ['']
    for pres in ('abstract', 'symbolic', 'discursive', 'shuffled'):
        title = '**Shuffled** (control: the symbolic names permuted within the record)' if pres == 'shuffled' \
            else '**{}**'.format(pres.capitalize())
        out += [title, '', _view_block(record, pres), '']
    n = record.get('narrative')
    if n:
        out += ['**Narrative** (free prose, no parser; accepted by an independent audit)', '']
        out += ['> ' + para if para else '>' for para in n['team'].split('\n')]
        out += ['>', '> ' + n['goal'], '>', '> ' + n['cases'], '']
    out += ['**Target** (symbolic names)', '', _targets_block(record), '']
    return '\n'.join(out)


def _pick_examples(rs: List[dict]) -> List[dict]:
    """A small, a choice-track and a larger record, deterministic."""
    small = min(rs, key=lambda r: (r['size']['agents'], r['size']['skills'], r['id']))
    choice = [r for r in rs if r['stratum']['track'] == 'choice' and 3 <= r['size']['agents'] <= 5]
    mid = sorted(choice, key=lambda r: (r['size']['skills'], r['id']))[len(choice) // 2] if choice else None
    out = [small] + ([mid] if mid and mid['id'] != small['id'] else [])
    return out


def dataset_page(root: Path, dataset: str) -> str:
    rs = read_records(root, dataset)
    m = json.loads((root / dataset / 'manifest.json').read_text())
    row, kind = parse_dataset(dataset)
    title, reads, returns, target = TASK[dataset]
    out = ['# `{}` — {}'.format(dataset, title), '',
           '*Generated by `proofflow release docs` from the records; do not edit by hand.*', '',
           '## The task', '',
           '- **The orchestrator reads:** {}.'.format(reads),
           '- **It returns:** {}.'.format(returns),
           '- **Target:** {}.'.format(target),
           '- **Information levels:** {}.'.format(LEVEL_TEXT[dataset]),
           '- **Records:** {} (ids `{}`), {} distinct team structures, file `{}/records.jsonl.gz` '
           '(sha256 `{}…`).'.format(m['records'], '{}-001`…`{}-{:03d}'.format(rs[0]['id'][:2], rs[0]['id'][:2],
                                                                             m['records']),
                                    m['structure_keys'], dataset, m['sha256'][:16]), '']
    if kind == 'instance':
        out.append('In {} of the {} records the case decides the channels: the generated family holds '
                   'the alternative evidence of a choice slot at different agents, so another admissible '
                   'case would need a different graph. In the other {} the case adds only irrelevant facts.'
                   .format(m['case_dependent'], m['records'], m['records'] - m['case_dependent']))
        needed = sum(1 for r in rs if sorted(map(tuple, r['targets']['description_graph']))
                     != sorted(map(tuple, r['targets']['channels'])))
        out += ['', 'In {} records the case is *needed*: the graph that the skills alone imply (every producer of '
                'a premise of a skill that can contribute to the query, linked to that skill\'s owner) is '
                'strictly larger than the certified channels, so an orchestrator that ignores the case '
                'over-designs. In the other {} the skills alone give the target.'.format(needed, m['records'] - needed)]
    else:
        out.append('All {} families are channel-invariant over their case space and their skills alone '
                   'determine the target (`description_determined`), so the skills-only and the case-space '
                   'levels share it.'.format(m['description_determined']))
    out += ['', '## Composition', '']
    motifs = sorted(m['by_motif'])
    tracks = ['noise', 'choice']
    grid = Counter((r['stratum']['motif'], r['stratum']['track']) for r in rs)
    out.append(_table(['motif'] + tracks + ['total'],
                      [[mo] + [grid[(mo, t)] for t in tracks] + [m['by_motif'][mo]] for mo in motifs]))
    out += ['', _table(['team size'] + [b[0] for b in BINS],
                       [['records'] + [m['by_size_bin'].get(b[0], 0) for b in BINS]]), '',
            _table(['measure', 'min / median / max'],
                   [[k, _spread(m, k)] for k in ('agents', 'skills', 'predicates', 'channels', 'messages',
                                                 'visits', 'admissible_cases')]), '',
            _table(['domain', 'records'], sorted(m['by_domain'].items())), '']
    a = m.get('admission')
    if a:
        out += ['## Admission', '',
                'Candidates are drawn over motif x track x {} seeds from this dataset\'s own seed block. '
                'A candidate is certified for this task or rejected; a certified one whose structure key '
                'already occurs (here or in an earlier dataset) is a duplicate; the distinct admissible ones '
                'are then selected stratified over motif x track x team size.'.format(a['candidates'] // 10), '',
                _table(['step', 'count'],
                       [['candidates', a['candidates']], ['certified', a['certified']],
                        ['duplicate structures', a['duplicate_structures']],
                        ['distinct admissible', a['distinct_admissible']], ['selected', a['selected']]]), '',
                _table(['rejection reason', 'count'], list(a['rejected'].items()) or [['none', 0]]), '']
    out += ['## Worked examples', '',
            'Each record is shown as an orchestrator would read it under the three presentations and the shuffled control, '
            'at the richest information level of this dataset, followed by its certified target.', '']
    for ex in _pick_examples(rs):
        out += [_example(ex), '']
    out += ['## Catalogue', '']
    head = ['id', 'domain', 'setting', 'motif', 'track', 'agents', 'channels', 'messages', 'visits']
    if kind == 'instance':
        head += ['case-dependent', 'case needed']
    rows = []
    for r in rs:
        row_ = [r['id'], r['domain'], r['presentations']['setting'], r['stratum']['motif'], r['stratum']['track'],
                r['size']['agents'], r['size']['channels'], r['size']['messages'], r['size']['visits']]
        if kind == 'instance':
            row_.append('yes' if r['targets']['case_dependent'] else 'no')
            row_.append('yes' if sorted(map(tuple, r['targets']['description_graph']))
                        != sorted(map(tuple, r['targets']['channels'])) else 'no')
        rows.append(row_)
    out.append(_table(head, rows))
    return '\n'.join(out) + '\n'


def index_page(root: Path) -> str:
    release = json.loads((root / 'release.json').read_text())
    rows = []
    for d in DATASETS:
        m = json.loads((root / d / 'manifest.json').read_text())
        extra = ('{} case-dependent'.format(m['case_dependent']) if 'case_dependent' in m
                 else '{} skills-determined'.format(m['description_determined']))
        rows.append(['[`{}`]({}.md)'.format(d, d), TASK[d][0], m['records'], _spread(m, 'agents'),
                     _spread(m, 'channels'), _spread(m, 'visits'), extra])
    directives = release['directives']
    dom_rows = [[x['key'], x['description'], x['case']] for x in directives['domains']]
    pairs = release['disjointness']
    return '\n'.join([
        '# ProofFlowBench datasets', '',
        '*Generated by `proofflow release docs` from `benchmark/datasets`; do not edit by hand.*', '',
        'The release is one package (`proofflow`) and four disjoint datasets, one per task. A task is fixed '
        'by two questions: *when* the communication structure is decided (per request, for one case; or '
        'ahead of time, once for every admissible case) and *what* the plan must say (channels, when one '
        'turn per agent suffices; a schedule of turns, when information must flow back and forth).', '',
        _table(['dataset', 'task', 'records', 'agents', 'channels', 'visits', 'note'], rows), '',
        'Sizes are min / median / max over the records. Every record is certified: its target is computed '
        'from the team and the case (or case space), recomputed by `proofflow release verify --recertify`, '
        'and stored with the record.', '',
        '## Information levels', '',
        _table(['level', 'the orchestrator reads', 'datasets'],
               [['`skills`', 'agents, their skills, which kinds of data each receives, the query', 'family'],
                ['`case-space`', 'the same plus the admissible case space', 'family'],
                ['`case`', 'the same as skills plus the facts of one case', 'instance']]), '',
        'On a family record the skills alone determine the target (checked for every family), so `skills` '
        'and `case-space` share it; on an instance record the case is needed whenever the record is '
        'case-dependent.', '',
        '## Presentations', '',
        'Every record stores its three presentations and one control: the mapping (per predicate an abstract '
        'nonce word, a symbolic identifier, a discursive English phrase and a shuffled identifier; per agent '
        'and individual an abstract, a named and a shuffled form) and the rendered views an orchestrator reads. '
        'The abstract words are computed; the '
        'symbolic and discursive names were written from exported prompts, then checked: '
        'the renamed family is recertified with the same target and both named presentations round-trip '
        'exactly. Noise observations and their notes were filled from a fixed per-domain stock. '
        'The names are plausible for the domain, not true of it.', '',
        'The discursive sentences are assembled from the phrases by fixed patterns ("Anything that ... is ..."). '
        'A relation whose phrase names its object ("has a weld") takes its filler with *that* ("has a '
        'weld that shows an ultrasonic defect"); other relations take *something* ("is aged in something '
        'that is a premium barrel"). An individual whose word would repeat its relation is a tag ("find '
        'has a metal analysis A1").', '',
        'The `shuffled` view is a control, computed from the naming: within each record the symbolic '
        'identifiers are permuted at random (concepts among concepts, relations among relations, agents '
        'among agents, individuals among individuals; a derangement wherever there are at least two), in the '
        'symbolic syntax. It keeps real words and destroys their fit to the structure: abstract against '
        'shuffled measures what real words add over nonce words, shuffled against symbolic what words that '
        'make sense add. A record with a single relation (or a single individual) keeps that name.', '',
        'The `narrative` is a fifth, different kind of text: a description of the team, the goal and the '
        'cases written as free prose, the way a briefing note would put it, with no template and no parser. '
        'It is stored only if an independent auditor, who saw '
        'nothing but the narrative and the record\'s vocabulary, rewrote it back into exactly the record\'s '
        'rules, received kinds, goal and cases; that reconstruction is stored with the narrative, and '
        '`proofflow release verify` compares it with the logic again.', '',
        '## Disjointness', '',
        'No two datasets share a team structure (renaming-invariant `structure_key`), a generator draw or '
        'an id: ' + ('verified.' if pairs['disjoint'] else 'NOT verified.'), '',
        '## Domains and flavor directives', '',
        'The release was framed by `configs/flavor/release.json`: a fixed collection of domains, each '
        'assigned to ten records per dataset.', '',
        _table(['domain', 'description', 'case'], dom_rows), '',
        '- framing: ' + directives['framing'],
        '- agents: `{}`, register: `{}`'.format(directives['agents'], directives['register']),
        '- avoid: ' + '; '.join(directives['avoid']), '',
        '## Record schema', '',
        _table(['field', 'content'], [
            ['`id`, `dataset`, `kind`, `row`', 'identity and task (`kind` is family or instance, `row` acyclic or cyclic)'],
            ['`domain`, `stratum`, `size`', 'assigned domain; motif, track, team-size bin; size measures'],
            ['`generator`', 'motif, seed, track and case-space parameters that reproduce the record'],
            ['`structure_key`', 'renaming-invariant hash of the team and case space'],
            ['`specification`', 'the family: team (agents, TBox skills with owners, data placement), case space, query'],
            ['`case`', 'instance only: the case (mask, ABox, query)'],
            ['`targets`', 'channels, execution graph, fewest messages, visits, the description graph, '
                          '`case_dependent` or `description_determined`'],
            ['`certificate`', 'how the target was certified'],
            ['`presentations`', 'domain label, setting, mapping, the four rendered views (three presentations and the shuffled control), prompt and reply'],
            ['`narrative`', 'the free-prose description (`team`, `goal`, `cases`), writing rounds, and the accepted audit reconstruction'],
        ]), '',
        '## Using the release', '',
        '```python',
        'from proofflow.dataset import records, evaluation_subset',
        "rec = records('cyclic-family')[0]",
        "rec.design_input('discursive', 'skills')     # what an orchestrator reads",
        "rec.design_input('symbolic', 'case-space')",
        'rec.channels, rec.execution_graph            # the certified target',
        'evaluation_subset(per_dataset=12)             # the declared evaluation units',
        '```', '',
        '```bash',
        'proofflow release verify --root benchmark/datasets --recertify --workers 8',
        'proofflow release build  --config configs/release/proofflowbench.json --out <dir> [--flavor <directives.json>]',
        'proofflow release export --root <dir> --batch 10      # naming prompts, answered offline',
        'proofflow release import --root <dir>                 # check and attach the answers',
        'proofflow release compile --root <dir> --model <id> --budget-usd <cap>   # or an API-called model',
        'proofflow release docs   --root <dir> --out <docs dir>',
        '```', '',
    ]) + '\n'


def write_docs(root: Path, out: Path) -> List[Path]:
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / 'README.md']
    paths[0].write_text(index_page(root))
    for d in DATASETS:
        p = out / '{}.md'.format(d)
        p.write_text(dataset_page(root, d))
        paths.append(p)
    return paths
