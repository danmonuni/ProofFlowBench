"""Flavor directives: how the generated families should be framed.

The generator decides the *structure* of a team (skills, ownership, data
placement, case space); the certified targets depend on nothing else. How the
team is *framed* -- in which domain, under what names, in what register -- is
a separate, optional input. A directives file states it as data:

.. code-block:: json

    {"version": "flavor-directives-v1",
     "domains": [{"key": "emergency-department",
                  "description": "triage of patients arriving at a hospital emergency department",
                  "case": "patient"}],
     "framing": "Each team is a set of departments of one organisation ...",
     "agents": "units",
     "register": "professional",
     "avoid": ["real company or person names"],
     "notes": "free text passed to the namer verbatim"}

* ``domains``: the fixed collection of domains a release reuses across its
  families. Each family is assigned one, balanced within each dataset and
  deterministic in the family's id, never in its structure; the namer must
  frame the family in it. Omitted: the namer chooses a domain per family.
* ``domains_per_dataset``: if set, the domains are dealt to the datasets at
  random (fixed by a hash of each key), this many to each, so no two datasets
  share a domain; ``0`` (the default) uses every domain in every dataset.
* ``framing``: one or two sentences on the kind of setting wanted.
* ``agents``: how agents are named -- ``units`` (QualityLab), ``roles``
  (ShiftSupervisor) or ``people`` (a role-bearing person, DrIrfan).
* ``register``: ``professional`` (domain terms) or ``plain`` (everyday words).
* ``avoid``: things the names must not contain.
* ``notes``: anything else, passed to the namer verbatim.

Directives steer whoever compiles the presentations -- answers written offline
from exported prompts, or a language model through the API client -- and are
recorded in every manifest. They never change a certificate: the compiled
names are checked by recertification and an exact round trip, whatever the
directives said.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

DIRECTIVES_VERSION = 'flavor-directives-v1'
AGENT_STYLES = {
    'units': 'agents are units, desks or services of the organisation (QualityLab, TriageDesk)',
    'roles': 'agents are job roles (ShiftSupervisor, ClaimsAssessor)',
    'people': 'agents are people named by role and surname (InspectorMarsh, DrIrfan)',
}
REGISTERS = {
    'professional': 'use the terms a professional of the domain would use',
    'plain': 'use everyday words a non-specialist understands',
}


@dataclass(frozen=True)
class DomainDirective:
    key: str
    description: str
    case: str = ''

    def __post_init__(self) -> None:
        if not self.key or not self.description:
            raise ValueError('a domain needs a key and a description')


@dataclass(frozen=True)
class FlavorDirectives:
    domains: Tuple[DomainDirective, ...] = ()
    domains_per_dataset: int = 0
    framing: str = ''
    agents: str = 'units'
    register: str = 'professional'
    avoid: Tuple[str, ...] = ()
    notes: str = ''
    version: str = DIRECTIVES_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, 'domains', tuple(
            d if isinstance(d, DomainDirective) else DomainDirective(**d) for d in self.domains))
        object.__setattr__(self, 'avoid', tuple(self.avoid))
        if self.version != DIRECTIVES_VERSION:
            raise ValueError('unsupported directives version {!r}'.format(self.version))
        if self.agents not in AGENT_STYLES:
            raise ValueError('agents must be one of {}'.format(sorted(AGENT_STYLES)))
        if self.register not in REGISTERS:
            raise ValueError('register must be one of {}'.format(sorted(REGISTERS)))
        keys = [d.key for d in self.domains]
        if len(keys) != len(set(keys)):
            raise ValueError('domain keys must be distinct')

    def to_document(self) -> dict:
        d = asdict(self)
        d['domains'] = [asdict(x) for x in self.domains]
        d['avoid'] = list(self.avoid)
        return d

    @classmethod
    def from_document(cls, d: Mapping) -> 'FlavorDirectives':
        known = {'domains', 'domains_per_dataset', 'framing', 'agents', 'register', 'avoid', 'notes', 'version'}
        unknown = set(d) - known
        if unknown:
            raise ValueError('unknown directive fields {}'.format(sorted(unknown)))
        return cls(**{k: v for k, v in d.items()})

    @classmethod
    def load(cls, path: Union[str, Path, None]) -> 'FlavorDirectives':
        """Directives from a JSON file; ``None`` gives the empty directives."""
        if path is None:
            return cls()
        return cls.from_document(json.loads(Path(path).read_text()))

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_document(), sort_keys=True).encode()).hexdigest()[:16]

    def domain(self, key: str) -> Optional[DomainDirective]:
        return next((d for d in self.domains if d.key == key), None)

    def domains_for(self, dataset: Optional[str] = None, datasets: Sequence[str] = ()) -> Tuple[DomainDirective, ...]:
        """The domains one dataset draws from: all of them, or with
        ``domains_per_dataset`` its own share, the domains being ordered by
        ``sha256(key)`` and cut into consecutive blocks in dataset order."""
        k = self.domains_per_dataset
        if not k or dataset is None:
            return self.domains
        if len(self.domains) < k * len(datasets):
            raise ValueError('{} domains cannot give {} datasets {} each'.format(len(self.domains), len(datasets), k))
        order = sorted(self.domains, key=lambda d: hashlib.sha256(d.key.encode()).hexdigest())
        i = list(datasets).index(dataset)
        return tuple(order[i * k:(i + 1) * k])

    def assign(self, ids: Sequence[str], salt: str = '',
               pool: Optional[Sequence[DomainDirective]] = None) -> Dict[str, Optional[str]]:
        """A domain key per id, balanced (counts differ by at most one) and
        deterministic: ids are ordered by ``sha256(salt:id)`` and dealt in turn
        over ``pool`` (default: every domain)."""
        pool = tuple(self.domains if pool is None else pool)
        if not pool:
            return {i: None for i in ids}
        order = sorted(ids, key=lambda i: hashlib.sha256('{}:{}'.format(salt, i).encode()).hexdigest())
        return {i: pool[k % len(pool)].key for k, i in enumerate(order)}

    def instructions(self, domain_key: Optional[str]) -> List[str]:
        """The directive lines a namer reads, for a family assigned ``domain_key``."""
        lines = []
        dom = self.domain(domain_key) if domain_key else None
        if dom is not None:
            lines.append('Domain (fixed for this family): {}.{}'.format(
                dom.description, ' The case being decided is a {}.'.format(dom.case) if dom.case else ''))
        else:
            lines.append('Domain: choose ONE realistic domain in which this procedure could exist '
                         '(e.g. a hospital ward, a customs office, a bank, an airline maintenance base).')
        if self.framing:
            lines.append('Framing: ' + self.framing)
        lines.append('Agents: ' + AGENT_STYLES[self.agents] + '.')
        lines.append('Register: ' + REGISTERS[self.register] + '.')
        if self.avoid:
            lines.append('Avoid: ' + '; '.join(self.avoid) + '.')
        if self.notes:
            lines.append('Notes: ' + self.notes)
        return lines
