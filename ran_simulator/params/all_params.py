"""Functions for setting all the parameters of the simulator."""

from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import pandas as pd

from .net_params import NETparams, build_net_params, resolve_net_params
from .chan_params import CHANparams, build_chan_params, resolve_chan_params
from .bs_params import BSparams, build_bs_params, resolve_bs_params
from .ue_params import UEparams, build_ue_params, resolve_ue_params
from .tech_params import TECHparams, build_tech_params, resolve_tech_params
from .simu_params import SIMUparams, build_simu_params, resolve_simu_params
from ._builder import verify_keys

__all__ = ["set_all_params", "labeled_resolved_params"]


def set_all_params(params: dict) -> tuple[NETparams, CHANparams, BSparams, UEparams, TECHparams, SIMUparams]:
    """Set the full parameter set for the simulator.

    The full parameter set is organized into 6 subsets: NET, CHAN, BS, UE, TECH, and SIMU. These
    parameter subsets are built across 2 layers: an input layer and a resolved layer. The input
    layer receives and verifies user-provided parameters. The resolved layer then resolves the
    parameters for each domain, threading the cross-domain values.

    Parameters
    ----------
    params : dict
        User-provided input parameters, with one key per domain ("net", "chan", "bs", "ue", "tech",
        "simu"). For the BS domain, the "override" key allows to override the computed parameter
        values (e.g. `params["bs"]["override"][...]`). For the TECH domain, one sub-dict per set of
        technology parameters ("ref", "comm", "power", "fpi") can be provided. Each sub-dict holds
        the values that override the default ones, keyed by parameter name (e.g.
        `params["tech"]["power"]["deltaPAidle"]`). The "comm" sub-dict also accepts the reserved
        keys "customLTE", "customNR", and "customProtocol" to customize protocol parameters, and the
        "power" sub-dict the reserved key "customPAarchi" to customize power amplifier parameters.

    Returns
    -------
    net_resolved : NETparams
        Resolved network deployment parameters.
    chan_resolved : CHANparams
        Resolved channel parameters.
    bs_resolved : BSparams
        Resolved base station parameters.
    ue_resolved : UEparams
        Resolved user equipment parameters.
    tech_resolved : TECHparams
        Resolved technology parameters.
    simu_resolved : SIMUparams
        Resolved simulation parameters.
    """

    # Verify user-provided domains
    verify_keys("params", params, ("net", "chan", "bs", "ue", "tech", "simu"))

    # ---- Input layer ----
    # Network configuration
    net_input = build_net_params(params)
    # Channel configuration
    chan_input = build_chan_params(params)
    # Base station configuration
    n_band = net_input.Nband
    bs_input = build_bs_params(params, n_band)
    # User equipment configuration
    ue_input = build_ue_params(params, n_band)
    # Technology parameters
    tech_default = build_tech_params()
    # Simulation parameters
    simu_input = build_simu_params(params)

    # ---- Resolved layer ----
    # Network configuration
    n_sect = bs_input.Nsect
    n_ring = simu_input.Nring
    net_resolved = resolve_net_params(net_input, n_sect, n_ring)
    # Channel configuration
    chan_resolved = resolve_chan_params(chan_input)
    # Base station configuration
    bs_density = net_input.BSdensity
    bs_resolved = resolve_bs_params(bs_input, n_band, bs_density,
        overrides=params.get("bs", {}).get("override"))
    # User equipment configuration
    ue_resolved = resolve_ue_params(ue_input, n_band)
    # Technology parameters
    protocol = bs_input.Protocol
    n_trx = bs_input.NTRX
    bw = bs_input.BW
    pa_archi = bs_input.PAarchi
    tech_resolved = resolve_tech_params(tech_default, n_band, protocol, n_trx, bw, pa_archi,
        tech_values=params.get("tech"))
    # Simulation parameters
    simu_resolved = resolve_simu_params(simu_input)

    return net_resolved, chan_resolved, bs_resolved, ue_resolved, tech_resolved, simu_resolved


def labeled_resolved_params(params_obj: Any, levels: tuple[str, ...] = ("parameter",),
    decimals: int | None = 3) -> pd.DataFrame:
    """Resolved parameters of one domain as a labeled table, with one row per parameter.

    The labeled table has three columns: `description`, `value`, and `unit`. Nested parameter groups
    are flattened, the row index holding one level per nesting depth. Parameters nested less deeply
    than `levels` (e.g., without a group) get an empty label before the parameter name. For
    instance, `frame.loc["Fc", "value"]` gives the carrier frequency of each band. Floating-point
    values (scalars and arrays) are rounded to `decimals` decimals for readability; integer, boolean
    and string values are kept as they are.

    Parameters
    ----------
    params_obj : dataclass
        Resolved parameters of one domain (e.g., `BSparams`), possibly holding nested parameter
        dataclasses (e.g., `TECHparams`).
    levels : tuple of str, default=("parameter",)
        Names of the row index levels, the last one being the parameter name (e.g., `("subdomain",
        "group", "parameter")` for `TECHparams`).
    decimals : int or None, default=3
        Number of decimals of the floating-point values. If None, the values are not rounded.

    Returns
    -------
    pd.DataFrame
        Labeled resolved parameters, shape `(n_param, 3)`.

    Raises
    ------
    ValueError
        If a parameter is nested more deeply than the number of `levels`.
    """

    n_level = len(levels)
    keys, descriptions, values, units = [], [], [], []
    # Depth-first traversal of the fields, in declaration order
    stack = [((f.name,), getattr(params_obj, f.name), f.metadata) for f in reversed(fields(params_obj))]
    while stack:
        path, value, metadata = stack.pop()
        if is_dataclass(value):
            # Nested parameter group
            stack.extend((path + (f.name,), getattr(value, f.name), f.metadata) for f in reversed(fields(value)))
            continue
        if len(path) > n_level:
            raise ValueError(f"Parameter '{'.'.join(path)}' is nested more deeply than "
                             f"the index levels {levels}")
        keys.append(path[:-1] + ("",) * (n_level - len(path)) + path[-1:])
        descriptions.append(metadata.get("description", ""))
        # Rounding of floating-point values (scalars and arrays)
        if decimals is not None and isinstance(value, (float, np.floating)):
            value = round(float(value), decimals)
        elif decimals is not None and isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
            value = np.round(value, decimals)
        values.append(value)
        units.append(metadata.get("unit", ""))

    # Labeled table, with an object column filled element-wise
    if n_level == 1:
        row_idx = pd.Index([key[0] for key in keys], name=levels[0])
    else:
        row_idx = pd.MultiIndex.from_tuples(keys, names=levels)
    value_col = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        value_col[i] = value
    frame = pd.DataFrame({"description": descriptions, "value": value_col, "unit": units}, index=row_idx)

    return frame
