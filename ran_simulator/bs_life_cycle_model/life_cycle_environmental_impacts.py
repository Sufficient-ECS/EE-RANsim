"""Life-cycle environmental impact model of the base station.

The life-cycle environmental impacts of a base station are computed in three steps:

1. Foreground process inventory: the quantities of foreground processes for all life-cycle modules
   are computed from the base station configuration and its power consumption.
2. Impact assessment factors: each foreground process is matched with the impact assessment factors
   of a reference process across multiple impact categories, read from a CSV table.
3. Life-cycle impact assessment: the environmental impacts of each foreground process are the
   product of its quantity with its impact assessment factors. They are then aggregated per
   life-cycle stage and for the entire base station life cycle.

Each step computes NumPy arrays and provides functions to convert them into labeled pandas
DataFrames. The final results are returned as labeled pandas DataFrames.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..params import BSparams, TECHparams
from .foreground_process_inventory import bs_process_inventory
from .impact_assessment_factors import bs_impact_factors, read_iaf_table
from .life_cycle_impact_assessment import (bs_impact_assessment, labeled_total_impacts,
                                           labeled_stage_impacts, labeled_process_impacts)

__all__ = ["LCIAresults", "bs_life_cycle_impacts"]


@dataclass(frozen=True, eq=False)
class LCIAresults:
    """Life-cycle environmental impacts of the base station.

    Attributes
    ----------
    total : pd.DataFrame
        Total life-cycle environmental impacts, shape `(n_cat, 1)`, in impact category unit.
    per_stage : pd.DataFrame
        Total environmental impacts per life-cycle stage, shape `(n_cat, n_stage)`, in impact
        category unit.
    per_process : pd.DataFrame
        Environmental impacts per foreground process, shape `(n_cat, n_cols)`, in impact category
        unit.
    """

    total: pd.DataFrame
    per_stage: pd.DataFrame
    per_process: pd.DataFrame


def bs_life_cycle_impacts(power_cons: float | np.ndarray, p_supply: float, bs_params: BSparams,
    tech_params: TECHparams) -> LCIAresults:
    """Life-cycle environmental impacts of a base station: total, per life-cycle stage, and per
    foreground process.

    The actual power consumption of the base station determines the electricity consumption in the
    use stage, while the maximum power supply for the base station (i.e., its power consumption at
    full load in all sectors with all bands active) sizes the power supply unit in the production
    stage. For a base station shared by multiple operators, the life-cycle environmental impacts are
    returned for the entire base station (i.e., for all operators).

    Parameters
    ----------
    power_cons : float or np.ndarray
        Actual power consumption of the base station, scalar or array of any shape, in W.
    p_supply : float
        Maximum power supply for the base station, in W.
    bs_params : BSparams
        Base station parameters.
    tech_params : TECHparams
        Technology parameters.

    Returns
    -------
    LCIAresults
        Life-cycle environmental impacts of the base station.
    """

    # Foreground process inventory
    fpi = bs_process_inventory(power_cons, p_supply, bs_params, tech_params)

    # Impact assessment factors
    iaf_table = read_iaf_table()
    iafs = bs_impact_factors(iaf_table, bs_params)

    # Life-cycle impact assessment
    impacts_tot, impacts_per_stage, impacts_per_process = bs_impact_assessment(fpi, iafs)

    return LCIAresults(
        total=labeled_total_impacts(impacts_tot, iaf_table),
        per_stage=labeled_stage_impacts(impacts_per_stage, iaf_table),
        per_process=labeled_process_impacts(impacts_per_process, iaf_table),
    )
