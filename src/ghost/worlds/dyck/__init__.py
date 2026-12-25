"""Dyck-k / Regular DFA universe package (R-2 / W5)."""

from ghost.worlds.dyck.automaton import ALLOWED_DYCK_MODES, DyckParams
from ghost.worlds.dyck.world import DyckWorld

__all__ = [
    "ALLOWED_DYCK_MODES",
    "DyckParams",
    "DyckWorld",
]
