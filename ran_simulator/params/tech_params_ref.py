"""Technology parameters: reference situation for the scaling (model-agnostic)."""

from dataclasses import dataclass, field, fields

import numpy as np

from ._builder import build_params, attach_attributes

__all__ = ["REFsituationDefault", "REFsituation", "build_ref_situation", "resolve_ref_situation"]


@dataclass(frozen=True, eq=False)
class _REFsituationCommon:
    """Common parameters between REFsituationDefault and REFsituation."""

    Fstar: float = field(metadata={"description": "Reference frequency",
        "default": 1.0, "scope": "system", "range": (0, np.inf), "unit": "GHz"})
    Bstar: float = field(metadata={"description": "Reference bandwidth",
        "default": 1.0, "scope": "system", "range": (0, np.inf), "unit": "MHz"})
    Pstar: float = field(metadata={"description": "Reference power",
        "default": 1.0, "scope": "system", "range": (0, np.inf), "unit": "W"})
    Tstar: float = field(metadata={"description": "Reference duration",
        "default": 1.0, "scope": "system", "range": (0, np.inf), "unit": "h"})
    Mstar: float = field(metadata={"description": "Reference mass",
        "default": 1.0, "scope": "system", "range": (0, np.inf), "unit": "kg"})
    Astar: float = field(metadata={"description": "Reference surface area",
        "default": 1.0, "scope": "system", "range": (0, np.inf), "unit": "cm^2"})


@dataclass(frozen=True, eq=False)
class REFsituationDefault(_REFsituationCommon):
    """Default reference situation."""

attach_attributes(REFsituationDefault)


@dataclass(frozen=True, eq=False)
class REFsituation(_REFsituationCommon):
    """Reference situation."""

attach_attributes(REFsituation)


def build_ref_situation() -> REFsituationDefault:
    """Build the default reference situation.

    Returns
    -------
    REFsituationDefault
        Default reference situation.
    """

    return build_params(REFsituationDefault, {})


def resolve_ref_situation(ref_default: REFsituationDefault, overrides: dict | None = None) -> REFsituation:
    """Resolve the reference situation.

    Parameters
    ----------
    ref_default : REFsituationDefault
        Default reference situation.
    overrides : dict, optional
        User-provided values that override the default ones.

    Returns
    -------
    REFsituation
        Resolved reference situation.
    """

    # Initialize user-provided overrides
    overrides = overrides or {}

    # Passthrough parameters
    resolved_values = {f.name: getattr(ref_default, f.name) for f in fields(_REFsituationCommon)}

    # Override default values with user-provided ones
    resolved_values.update(overrides)

    return build_params(REFsituation, resolved_values)
