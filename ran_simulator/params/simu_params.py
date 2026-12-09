"""Simulation parameters."""

from dataclasses import dataclass, field, fields

import numpy as np

from ._builder import build_params, attach_attributes

__all__ = ["SIMUparamsInput", "SIMUparams", "build_simu_params", "resolve_simu_params"]


@dataclass(frozen=True, eq=False)
class _SIMUparamsCommon:
    """Common parameters between SIMUparamsInput and SIMUparams."""

    UEsamplingRange: float = field(metadata={"description": "Range factor for spatial user equipment sampling",
        "default": 3, "scope": "system", "range": (0.5, 4), "unit": "/"})
    NUEsampleMax: int = field(metadata={"description": "Maximum number of user equipment samples",
        "default": 10, "scope": "system", "range": (1, np.inf), "integer": True, "unit": "#"})
    UEsamplingMargin: float = field(metadata={"description": "Margin factor for user equipment sample sizes",
        "default": 1.2, "scope": "system", "range": (0, np.inf), "unit": "/"})
    NactivityRatio: int = field(metadata={"description": "Number of user activity ratios",
        "default": 8, "scope": "system", "range": (3, np.inf), "integer": True, "unit": "#"})
    LoadRange: tuple = field(metadata={"description": "Range of loads for the user activity ratios",
        "default": (0.03, 0.97), "scope": "system", "range": (0.01, 0.99), "unit": "/"})
    NactiveSampleTarget: int = field(metadata={"description": "Target number of active samples per user activity ratio",
        "default": 300, "scope": "system", "range": (1, np.inf), "integer": True, "unit": "#"})
    NframeRange: tuple = field(metadata={"description": "Range of frame realizations per user activity ratio",
        "default": (10, 200), "scope": "system", "range": (1, np.inf), "integer": True, "unit": "#"})
    Nsubframe: int = field(metadata={"description": "Number of subframes per frame realization",
        "default": 10, "scope": "system", "range": (1, np.inf), "integer": True, "unit": "#"})
    ModelSmoothing: float = field(metadata={"description": "Model smoothing level",
        "default": 0.5, "scope": "system", "range": (0, 1), "unit": "/"})
    RandomSeed: int | None = field(metadata={"description": "Seed of the random number generator",
        "default": None, "scope": "system", "range": (0, np.inf), "integer": True, "unit": "n.a."})
    ProgressInfo: str = field(metadata={"description": "Progress information",
        "default": "bar", "scope": "system", "set": ("no", "bar", "verbose"), "unit": "n.a."})
    Ninterp: int = field(metadata={"description": "Number of interpolation points",
        "default": 1000, "scope": "system", "range": (1, np.inf), "integer": True, "unit": "#"})


@dataclass(frozen=True, eq=False)
class SIMUparamsInput(_SIMUparamsCommon):
    """User-provided simulation parameters."""

    Nring: int = field(metadata={"description": "Number of base station rings",
        "default": 3, "scope": "system", "range": (0, np.inf), "integer": True, "unit": "#"})

attach_attributes(SIMUparamsInput)


@dataclass(frozen=True, eq=False)
class SIMUparams(_SIMUparamsCommon):
    """Simulation parameters."""

attach_attributes(SIMUparams)


def build_simu_params(params: dict) -> SIMUparamsInput:
    """Build and verify the user-provided simulation parameters.

    Parameters
    ----------
    params : dict
        User-provided input parameters.

    Returns
    -------
    SIMUparamsInput
        Verified simulation parameters.

    Raises
    ------
    ValueError
        If `LoadRange` is not a pair of values (min, max) with min < max, or if `NframeRange` is not
        a pair of values (min, max) with min <= max.
    """

    simu_values = dict(params.get("simu", {}))
    simu_input = build_params(SIMUparamsInput, simu_values)

    # Verify the range of loads for the user activity ratios
    load_range = np.asarray(simu_input.LoadRange)
    if load_range.shape != (2,) or load_range[0] >= load_range[1]:
        raise ValueError(f"Invalid value for 'LoadRange': {simu_input.LoadRange} (must be "
                         f"(min, max) with min < max)")

    # Verify the range of frame realizations
    n_frame_range = np.asarray(simu_input.NframeRange)
    if n_frame_range.shape != (2,) or n_frame_range[0] > n_frame_range[1]:
        raise ValueError(f"Invalid value for 'NframeRange': {simu_input.NframeRange} (must be "
                         f"(min, max) with min <= max)")

    return simu_input


def resolve_simu_params(simu_input: SIMUparamsInput) -> SIMUparams:
    """Resolve simulation parameters.

    Parameters
    ----------
    simu_input : SIMUparamsInput
        Verified simulation input parameters.

    Returns
    -------
    SIMUparams
        Resolved simulation parameters.
    """

    # Passthrough parameters
    resolved_values = {f.name: getattr(simu_input, f.name) for f in fields(_SIMUparamsCommon)}

    return build_params(SIMUparams, resolved_values)
