"""Technology parameters, grouped by sub-model.

The technology parameters are split into four sets:
- `ref`: reference situation of the scaling variables (see `tech_params_ref`).
- `comm`: communication performance model (see `tech_params_comm`).
- `power`: power consumption model (see `tech_params_power`).
- `fpi`: foreground process inventory of the life-cycle model (see `tech_params_fpi`).
"""

from dataclasses import dataclass

import numpy as np

from .tech_params_ref import REFsituationDefault, REFsituation, build_ref_situation, resolve_ref_situation
from .tech_params_comm import COMMparamsDefault, COMMparams, build_comm_params, resolve_comm_params
from .tech_params_power import POWERparamsDefault, POWERparams, build_power_params, resolve_power_params
from .tech_params_fpi import FPIparamsDefault, FPIparams, build_fpi_params, resolve_fpi_params
from ._builder import verify_keys

__all__ = ["TECHparamsDefault", "TECHparams", "build_tech_params", "resolve_tech_params"]


@dataclass(frozen=True, eq=False)
class TECHparamsDefault:
    """Default technology parameters.

    Attributes
    ----------
    ref : REFsituationDefault
        Default reference situation.
    comm : COMMparamsDefault
        Default communication model parameters.
    power : POWERparamsDefault
        Default power model parameters.
    fpi : FPIparamsDefault
        Default foreground process inventory parameters.
    """

    ref: REFsituationDefault
    comm: COMMparamsDefault
    power: POWERparamsDefault
    fpi: FPIparamsDefault


@dataclass(frozen=True, eq=False)
class TECHparams:
    """Technology parameters.

    Attributes
    ----------
    ref : REFsituation
        Reference situation.
    comm : COMMparams
        Communication model parameters.
    power : POWERparams
        Power model parameters.
    fpi : FPIparams
        Foreground process inventory parameters.
    """

    ref: REFsituation
    comm: COMMparams
    power: POWERparams
    fpi: FPIparams


def build_tech_params() -> TECHparamsDefault:
    """Build the default technology parameters.

    Returns
    -------
    TECHparamsDefault
        Default technology parameters.
    """

    # Reference situation
    ref = build_ref_situation()
    # Communication performance model
    comm = build_comm_params()
    # Power consumption model
    power = build_power_params()
    # Foreground process inventory of the life-cycle model
    fpi = build_fpi_params()

    return TECHparamsDefault(ref=ref, comm=comm, power=power, fpi=fpi)


def resolve_tech_params(tech_default: TECHparamsDefault, n_band: int, protocol: np.ndarray,
    n_trx: np.ndarray, bw: np.ndarray, pa_archi: np.ndarray, tech_values: dict | None = None
    ) -> TECHparams:
    """Resolve the technology parameters.

    Resolve each set of technology parameters, threading the cross-domain values  and routing the
    user-provided values to the corresponding set.

    Parameters
    ----------
    tech_default : TECHparamsDefault
        Default technology parameters.
    n_band : int
        Number of bands (from the NET input).
    protocol : np.ndarray
        Per-band communication protocol (from the BS input).
    n_trx : np.ndarray
        Per-band number of TRXs (from the BS input), used to set protocol parameters in LTE.
    bw : np.ndarray
        Per-band bandwidth (from the BS input), used to set protocol parameters in NR.
    pa_archi : np.ndarray
        Per-band power amplifier architecture (from the BS input).
    tech_values : dict, optional
        User-provided values, with one optional sub-dict per set ("ref", "comm", "power", "fpi").
        Each sub-dict holds values that override the default ones, keyed by field name (e.g.
        `tech_values["power"]["deltaPAidle"]`). The "comm" sub-dict also accepts the reserved keys
        "customLTE", "customNR", and "customProtocol" to customize protocol parameters, and the
        "power" sub-dict the reserved key "customPAarchi" to customize power amplifier parameters.

    Returns
    -------
    TECHparams
        Resolved technology parameters.
    """

    # Initialize user-provided values
    tech_values = tech_values or {}
    verify_keys("params['tech']", tech_values, ("ref", "comm", "power", "fpi"))
    ref_values = dict(tech_values.get("ref") or {})
    comm_values = dict(tech_values.get("comm") or {})
    custom_lte = comm_values.pop("customLTE", None)
    custom_nr = comm_values.pop("customNR", None)
    custom_protocol = comm_values.pop("customProtocol", None)
    power_values = dict(tech_values.get("power") or {})
    custom_pa_archi = power_values.pop("customPAarchi", None)
    fpi_values = dict(tech_values.get("fpi") or {})

    # Reference situation
    ref = resolve_ref_situation(tech_default.ref,
        overrides=ref_values)
    # Communication performance model
    comm = resolve_comm_params(tech_default.comm, n_band, protocol, n_trx, bw,
        overrides=comm_values,
        custom_lte=custom_lte,
        custom_nr=custom_nr,
        custom_protocol=custom_protocol)
    # Power consumption model
    power = resolve_power_params(tech_default.power, n_band, pa_archi,
        overrides=power_values,
        custom_pa_archi=custom_pa_archi)
    # Foreground process inventory of the life-cycle model
    fpi = resolve_fpi_params(tech_default.fpi,
        overrides=fpi_values)

    return TECHparams(ref=ref, comm=comm, power=power, fpi=fpi)
