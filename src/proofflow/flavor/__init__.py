"""Presentation: renaming, controlled rendering, role framing, generative prose.

The benchmark's named presentations are ``abstract``, ``symbolic`` and
``discursive`` (:mod:`.presentation`); the older flavors stay available.

Re-exported here so the doubled module path ``flavor.flavor`` is not needed at
a call site.  The three interventions stay separately configurable:
:class:`Renaming`, the :class:`Renderer`, and :class:`RoleFraming`.
"""

from __future__ import annotations

from .flavor import Flavor, RenderedView, render_view, standard_flavors
from .framing import RoleFraming, build_directory
from .generative import GenerativeFlavor, GenerativeRendering, LLMClient, ScriptedClient
from .language import (ControlledEnglishParser, ControlledEnglishRenderer, Grammar,
                       InvarianceReport, Parser, Renderer, SymbolicParser,
                       SymbolicRenderer, check_invariance)
from .presentation import (ALL_FLAVORS, LEGACY_FLAVORS, PRESENTATIONS, DiscursiveParser,
                           DiscursiveRenderer, Lexicon, Vocabulary, discursive_language,
                           opaque_agents, opaque_renaming, team_text)
from .renaming import (IDENTITY, Renaming, lexicon_renaming, nonce_renaming,
                       theory_symbols)

__all__ = [
    "Flavor", "RenderedView", "render_view", "standard_flavors",
    "RoleFraming", "build_directory",
    "Renderer", "Parser", "Grammar", "SymbolicRenderer", "SymbolicParser",
    "ControlledEnglishRenderer", "ControlledEnglishParser",
    "check_invariance", "InvarianceReport",
    "Renaming", "IDENTITY", "nonce_renaming", "lexicon_renaming", "theory_symbols",
    "GenerativeFlavor", "GenerativeRendering", "LLMClient", "ScriptedClient",
    "PRESENTATIONS", "LEGACY_FLAVORS", "ALL_FLAVORS", "Vocabulary", "Lexicon",
    "DiscursiveRenderer", "DiscursiveParser", "discursive_language",
    "opaque_renaming", "opaque_agents", "team_text",
]
