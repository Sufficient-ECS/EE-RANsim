"""Channel parameters."""

from dataclasses import dataclass, field, fields

import numpy as np

from ._builder import build_params, attach_attributes

__all__ = ["CHANparamsInput", "CHANparams", "build_chan_params", "resolve_chan_params"]


@dataclass(frozen=True, eq=False)
class _CHANparamsCommon:
    """Common parameters between CHANparamsInput and CHANparams."""

    Model: str = field(metadata={"description": "Radio propagation model",
        "default": "WINNERII", "scope": "system", "set": ("Free-space", "COST231", "ITU", "3GPP", "WINNERII"), "unit": "n.a."})
    Environment: str = field(metadata={"description": "Radio propagation environment",
        "default": "Suburban", "scope": "system", "set": ("Urban", "Suburban", "Rural"), "unit": "n.a."})
    IndoorLossRange: tuple = field(metadata={"description": "Range of outdoor-to-indoor path loss",
        "default": (5, 30), "scope": "system", "range": (0, 100), "unit": "dB"})
    IndoorLossAlpha: float = field(metadata={"description": "Frequency scaling exponent of outdoor-to-indoor path loss",
        "default": 0.15, "scope": "system", "range": (0, 0.25), "unit": "/"})
    NoiseTemp: float = field(metadata={"description": "Noise temperature",
        "default": 290.0, "scope": "system", "range": (250, 320), "unit": "K"})
    RankProb: float = field(metadata={"description": "Probability of spatial layer decorrelation",
        "default": 0.5, "scope": "system", "range": (0, 1), "unit": "/"})
    SINRalpha: float = field(metadata={"description": "Exponent of effective signal-to-noise-plus-interference ratio mapping",
        "default": 0.7, "scope": "system", "range": (0, 1), "unit": "/"})


@dataclass(frozen=True, eq=False)
class CHANparamsInput(_CHANparamsCommon):
    """User-provided channel configuration."""

attach_attributes(CHANparamsInput)


@dataclass(frozen=True, eq=False)
class CHANparams(_CHANparamsCommon):
    """Channel configuration."""

attach_attributes(CHANparams)


def build_chan_params(params: dict) -> CHANparamsInput:
    """Build and verify the user-provided channel configuration.

    Parameters
    ----------
    params : dict
        User-provided input parameters.

    Returns
    -------
    CHANparamsInput
        Verified channel parameters.

    Raises
    ------
    ValueError
        If `IndoorLossRange` is not a pair of values (min, max) with min <= max.
    """

    chan_values = dict(params.get("chan", {}))
    chan_input = build_params(CHANparamsInput, chan_values)

    # Verify the range of outdoor-to-indoor path loss
    indoor_loss_range = np.asarray(chan_input.IndoorLossRange)
    if indoor_loss_range.shape != (2,) or indoor_loss_range[0] > indoor_loss_range[1]:
        raise ValueError(f"Invalid value for 'IndoorLossRange': {chan_input.IndoorLossRange} (must "
                         f"be (min, max) with min <= max)")

    return chan_input


def resolve_chan_params(chan_input: CHANparamsInput) -> CHANparams:
    """Resolve channel configuration.

    Parameters
    ----------
    chan_input : CHANparamsInput
        Verified channel input parameters.

    Returns
    -------
    CHANparams
        Resolved channel parameters.
    """

    # Passthrough parameters
    resolved_values = {f.name: getattr(chan_input, f.name) for f in fields(_CHANparamsCommon)}

    return build_params(CHANparams, resolved_values)
