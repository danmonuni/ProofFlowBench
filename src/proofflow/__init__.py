"""ProofFlow: knowledge, proof, and communication in multi-agent systems.

Importing this package registers every shipped logic backend, so
``get_backend("el")`` works without knowing which module defines it.

The layering is one-directional.  ``core`` knows about no logic; ``logics``
produce the normal form; ``proof``, ``partition``, ``topology``, ``runtime`` and
``generation`` consume it; ``flavor`` renders and never widens what an agent may
see.  Nothing below ``flavor`` imports a provider SDK.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .core.backend import CompileOptions, LogicBackend, available, get_backend
from .core.instance import AgentView, Instance
from .core.normal import PUBLIC, DerivationStep, NormalTheory, SourceItem
from .core.terms import Atom, Const, Var, atom, var

# Importing the backends is what populates the registry.
from .logics import datalog as _datalog  # noqa: F401
from .logics import el as _el  # noqa: F401
from .logics import horn as _horn  # noqa: F401

from .partition.ownership import Ownership
from .proof.proofs import Proof, ProofSet, minimal_proofs
from .topology.protocol import Protocol
from .topology.requirements import RequirementFamily, Transmission, TransmissionSet

__all__ = [
    "__version__",
    "Atom", "Const", "Var", "atom", "var",
    "NormalTheory", "DerivationStep", "SourceItem", "PUBLIC",
    "LogicBackend", "CompileOptions", "available", "get_backend",
    "Instance", "AgentView", "Ownership", "Protocol",
    "Proof", "ProofSet", "minimal_proofs",
    "Transmission", "TransmissionSet", "RequirementFamily",
]
