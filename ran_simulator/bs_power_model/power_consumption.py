"""Power consumption model of the base station.

The average power consumption of a base station is computed per cell (i.e., per sector and band) for
five components. The power consumption is averaged over a frame duration, by weighting the power
consumption of each subcomponent with the fraction of time spent in each operating mode (e.g., full
working, idle, or sleep).

The final results are returned as NumPy arrays, suited to repeated evaluations. They can also be
converted into a labeled pandas DataFrame using a dedicated function.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..params import BSparams, TECHparams
from .components import (dbb_power_consumption_avg, afe_power_consumption_avg,
                         pas_power_consumption_avg, acs_power_consumption, ups_power_consumption)

__all__ = ["POWER_COMPONENTS", "POWERresults", "bs_power_consumption_avg", "labeled_power_breakdown"]


# Components in the power consumption model of the base station
POWER_COMPONENTS: tuple[str, ...] = ("dbb", "afe", "pas", "acs", "ups")


@dataclass(frozen=True, eq=False)
class POWERresults:
    """Power consumption of the base station.

    Attributes
    ----------
    total : float
        Total power consumption of the base station, summed over all sectors, bands and components,
        in W.
    breakdown : np.ndarray
        Power consumption breakdown per band and component, summed over all sectors, shape
        `(n_band, n_comp)`, in the order of `POWER_COMPONENTS`, in W.
    """

    total: float
    breakdown: np.ndarray


def bs_power_consumption_avg(load: np.ndarray | float, bs_params: BSparams, tech_params: TECHparams) -> POWERresults:
    """Per-frame average power consumption of a base station: total, and per band and component.

    For a base station shared by multiple operators, the power consumption is returned for the
    entire base station (i.e., for all operators).

    Parameters
    ----------
    load : np.ndarray or float
        Per-frame average physical resource load. Accepted shapes: scalar or `(1,)` (same load for
        all cells), `(n_sect,)` (one value per sector, shared by all bands), `(1, n_band)` (one
        value per band, shared by all sectors) or `(n_sect, n_band)` (one value per cell).
    bs_params : BSparams
        Base station parameters.
    tech_params : TECHparams
        Technology parameters.

    Returns
    -------
    POWERresults
        Power consumption of the base station.
    """

    # Standardize `load` to shape (n_sect, n_band)
    n_sect = bs_params.Nsect
    n_band = bs_params.Nband
    load = np.asarray(load, dtype=float)
    if load.ndim < 2:
        load = load.reshape(-1, 1)
    load = np.broadcast_to(load, (n_sect, n_band))

    # Specific technology parameters
    ref_situation = tech_params.ref
    power_params = tech_params.power
    prot_params = tech_params.comm.prot

    # Power consumption for each component
    power_cons_dbb = dbb_power_consumption_avg(bs_params, power_params.dbb, ref_situation)
    power_cons_afe = afe_power_consumption_avg(bs_params, power_params.afe, ref_situation)
    power_cons_pas = pas_power_consumption_avg(load, bs_params, power_params.pas, prot_params)
    power_cons_acs = acs_power_consumption(power_cons_dbb, power_cons_afe, power_cons_pas, bs_params, power_params.acs)
    power_cons_ups = ups_power_consumption(power_cons_dbb, power_cons_afe, power_cons_pas, power_cons_acs, power_params.ups)

    # Total power consumption
    power_cons_per_cell = np.stack((power_cons_dbb, power_cons_afe, power_cons_pas, power_cons_acs, power_cons_ups), axis=-1)
    power_cons_breakdown = power_cons_per_cell.sum(axis=0)
    power_cons_tot = float(np.sum(power_cons_breakdown))

    return POWERresults(
        total=power_cons_tot,
        breakdown=power_cons_breakdown,
    )


def labeled_power_breakdown(power_breakdown: np.ndarray) -> pd.DataFrame:
    """Power consumption breakdown as a labeled table, per band and component.

    The labeled table has one row per band (index `band`, starting at 0) and one column per
    component (columns `component`). For instance, `frame["pas"]` selects the power consumption of
    the power amplification stage for all bands, `frame.sum(axis=1)` gives the power consumption per
    band, and `frame.sum(axis=0)` gives the power consumption per component.

    Parameters
    ----------
    power_breakdown : np.ndarray
        Power consumption breakdown per band and component, shape `(n_band, n_comp)`, in the order
        of `POWER_COMPONENTS`, in W.

    Returns
    -------
    pd.DataFrame
        Labeled power consumption breakdown, shape `(n_band, n_comp)`, in W.
    """

    row_idx = pd.Index(np.arange(power_breakdown.shape[0]), name="band")
    col_idx = pd.Index(POWER_COMPONENTS, name="component")
    frame = pd.DataFrame(power_breakdown, index=row_idx, columns=col_idx)

    return frame
