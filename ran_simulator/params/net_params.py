"""Network deployment parameters."""

from dataclasses import dataclass, field, fields

import numpy as np

from ._builder import build_params, attach_attributes

__all__ = ["NETparamsInput", "NETparams", "build_net_params", "resolve_net_params"]


@dataclass(frozen=True, eq=False)
class _NETparamsCommon:
    """Common parameters between NETparamsInput and NETparams."""

    UEdensity: float = field(metadata={"description": "User equipment density",
        "default": 250.0, "scope": "system", "range": (0, 1e6), "unit": "#/km^2"})


@dataclass(frozen=True, eq=False)
class NETparamsInput(_NETparamsCommon):
    """User-provided network deployment configuration."""

    Nband: int = field(metadata={"description": "Number of frequency bands",
        "default": 1, "scope": "system", "range": (1, 7), "integer": True, "unit": "#"})
    BSdensity: float = field(metadata={"description": "Base station density",
        "default": 1/3, "scope": "system", "range": (1e-2, 1e4), "unit": "#/km^2"})

attach_attributes(NETparamsInput)


@dataclass(frozen=True, eq=False)
class NETparams(_NETparamsCommon):
    """Network deployment configuration."""

    Nbs: int = field(metadata={"description": "Number of base stations",
        "scope": "system", "range": (0, np.inf), "integer": True, "unit": "#", "derived": "`Nsect` (BS domain) and `Nring` (SIMU domain)"})

attach_attributes(NETparams)


def build_net_params(params: dict) -> NETparamsInput:
    """Build and verify the user-provided network deployment configuration.

    Parameters
    ----------
    params : dict
        User-provided input parameters.

    Returns
    -------
    NETparamsInput
        Verified network deployment parameters.
    """

    net_values = dict(params.get("net", {}))
    return build_params(NETparamsInput, net_values)


def resolve_net_params(net_input: NETparamsInput, n_sect: int, n_ring: int) -> NETparams:
    """Resolve network deployment configuration.

    Derive `Nbs` from the hexagonal network layout.

    Parameters
    ----------
    net_input : NETparamsInput
        Verified network input parameters.
    n_sect : int
        Number of sectors per base station (from the BS input), used to derive `Nbs`.
    n_ring : int
        Number of rings of the simulated hexagonal network layout (from the
        SIMU input), used to derive `Nbs`.

    Returns
    -------
    NETparams
        Resolved network deployment parameters.
    """

    # Passthrough parameters
    resolved_values = {f.name: getattr(net_input, f.name) for f in fields(_NETparamsCommon)}

    # Compute number of simulated BSs
    if n_sect == 4:
        resolved_values["Nbs"] = sum(range(1, n_ring + 1)) * 8 + 1
    else:
        resolved_values["Nbs"] = sum(range(1, n_ring + 1)) * 6 + 1

    return build_params(NETparams, resolved_values)
