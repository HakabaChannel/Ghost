"""Ghost-native computational substrates for Phase G-0 direct-on-Ghost execution.

Exports
-------
- Continuous / graph Sheaf-Hopfield substrate:
  ``SheafHopfieldConfig``, ``Mode1ExecutionResult``, ``RawKernelBaselineResult``,
  ``SheafHopfieldSubstrate``, ``save_substrate_safetensors``,
  ``load_substrate_safetensors``.
- Discrete algorithmic action-typed transport executor:
  ``ActionTransportConfig``, ``ActionMode1Result``, ``ActionTypedSheafExecutor``,
  ``save_executor_safetensors``, ``load_executor_safetensors``.
- Mode 2 frozen-Ghost trunk replacement boundary wrapper:
  ``GhostSubstrateTrunkConfig``, ``InputBoundaryAdapter``,
  ``GhostSubstrateTrunkModel``.
"""

from __future__ import annotations

from ghost.substrate.action_transport import (
    ActionMode1Result,
    ActionTransportConfig,
    ActionTypedSheafExecutor,
    load_executor_safetensors,
    save_executor_safetensors,
)
from ghost.substrate.boundary import (
    GeometricAttachmentBoundary,
    GhostSubstrateTrunkConfig,
    GhostSubstrateTrunkModel,
    InputBoundaryAdapter,
)
from ghost.substrate.sheaf_hopfield import (
    Mode1ExecutionResult,
    RawKernelBaselineResult,
    SheafHopfieldConfig,
    SheafHopfieldSubstrate,
    load_substrate_safetensors,
    save_substrate_safetensors,
)

__all__ = [
    "ActionMode1Result",
    "ActionTransportConfig",
    "ActionTypedSheafExecutor",
    "GeometricAttachmentBoundary",
    "GhostSubstrateTrunkConfig",
    "GhostSubstrateTrunkModel",
    "InputBoundaryAdapter",
    "Mode1ExecutionResult",
    "RawKernelBaselineResult",
    "SheafHopfieldConfig",
    "SheafHopfieldSubstrate",
    "load_executor_safetensors",
    "load_substrate_safetensors",
    "save_executor_safetensors",
    "save_substrate_safetensors",
]
