"""Integrated radio access network simulator.

The simulator assesses the hourly quality of service and energy consumption, and the life-cycle
environmental impacts of a base station in a homogeneous network, for a given hourly downlink data
traffic volume demand per user, in five steps:

1. The parameters of the network, radio channel, base station, user equipment, technologies and
   simulation are set, together with the active configurations of the fixed power saving strategy.
2. A Monte-Carlo simulation of the network builds one hourly forward model per active configuration,
   relating the performance metrics to the average load of the base station.
3. The hourly forward models are transformed into a single hourly inverse model, relating the
   performance metrics to the downlink data traffic volume served per user.
4. The hourly inverse model is evaluated for a given hourly downlink data traffic volume demand per
   user (e.g., a 24-hour profile), yielding the hourly downlink served data traffic volume, quality
   of service metrics and energy consumption.
5. The life-cycle environmental impacts of the base station are computed from its hourly energy
   consumption.

For a base station shared by multiple operators, all results are given per operator: the
quality-of-service metrics are computed with the resources of one operator, while the energy
consumption and the life-cycle environmental impacts of the entire base station are equally
allocated among the operators.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .params import set_all_params, labeled_resolved_params
from .net_model import (Volume, QoS, Energy, set_fixed_pss_params, net_hourly_forward_model,
                        net_inverse_model_construction, net_hourly_inverse_assessment)
from .bs_power_model import bs_power_consumption_avg
from .bs_life_cycle_model import LCIAresults, bs_life_cycle_impacts

__all__ = ["Impacts", "ResolvedParams", "integrated_simulator"]


@dataclass(frozen=True, eq=False)
class Impacts(LCIAresults):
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


@dataclass(frozen=True, eq=False)
class ResolvedParams:
    """Resolved parameters used by the simulator (columns: `description`, `value`, `unit`).

    Attributes
    ----------
    net : pd.DataFrame
        Resolved network deployment parameters, shape `(n_param, 3)`.
    chan : pd.DataFrame
        Resolved channel parameters, shape `(n_param, 3)`.
    bs : pd.DataFrame
        Resolved base station parameters, shape `(n_param, 3)`.
    ue : pd.DataFrame
        Resolved user equipment parameters, shape `(n_param, 3)`.
    tech : pd.DataFrame
        Resolved technology parameters, indexed by (`subdomain`, `group`, `parameter`), shape
        `(n_param, 3)`.
    simu : pd.DataFrame
        Resolved simulation parameters, shape `(n_param, 3)`.
    """

    net: pd.DataFrame
    chan: pd.DataFrame
    bs: pd.DataFrame
    ue: pd.DataFrame
    tech: pd.DataFrame
    simu: pd.DataFrame


def integrated_simulator(volume_demand: np.ndarray, input_params: dict) -> tuple[Volume, QoS,
    Energy, Impacts, ResolvedParams]:
    """Integrated simulator assessing the hourly quality of service and energy consumption, and the
    life-cycle environmental impacts of a base station, per operator, for a given hourly downlink
    data traffic volume demand per user (e.g., a 24-hour profile).

    The demand is served up to the saturation of the base station. The energy consumption in the use
    stage of the life cycle is the hourly energy consumption of the entire base station over its
    lifetime, while the power supply unit is sized for the power consumption at full load with all
    bands active.

    Parameters
    ----------
    volume_demand : np.ndarray
        Hourly downlink data traffic volume demand per user, shape `(n_hour,)`, in MB.
    input_params : dict
        User-provided input parameters (as consumed by `set_all_params`).

    Returns
    -------
    volume : Volume
        Hourly downlink data traffic volume served per user.
    qos : QoS
        Hourly quality of service of the network per operator.
    energy : Energy
        Hourly energy consumption of the base station per operator.
    impacts : Impacts
        Life-cycle environmental impacts of the base station per operator.
    resolved_params : ResolvedParams
        Resolved parameters used by the simulator.
    """

    # System parameters
    net_params, chan_params, bs_params, ue_params, tech_params, simu_params = set_all_params(input_params)
    resolved_params = ResolvedParams(
        net=labeled_resolved_params(net_params),
        chan=labeled_resolved_params(chan_params),
        bs=labeled_resolved_params(bs_params),
        ue=labeled_resolved_params(ue_params),
        tech=labeled_resolved_params(tech_params, ("subdomain", "group", "parameter")),
        simu=labeled_resolved_params(simu_params),
    )
    # Fixed power saving strategy parameters
    fixed_pss_params = set_fixed_pss_params(bs_params)
    # Hourly forward models
    forward_models, _ = net_hourly_forward_model(net_params, chan_params, bs_params, fixed_pss_params,
                                                 ue_params, tech_params, simu_params)
    # Hourly inverse model
    inverse_model = net_inverse_model_construction(forward_models, fixed_pss_params, simu_params)

    # Hourly inverse assessment
    volume, qos, energy_bs = net_hourly_inverse_assessment(volume_demand, inverse_model)
    # Life-cycle environmental impacts
    power_cons_tot = energy_bs.total.to_numpy()  # hourly average power in W = hourly energy in Wh
    power_supply = bs_power_consumption_avg(1.0, bs_params, tech_params).total
    impacts_bs = bs_life_cycle_impacts(power_cons_tot, power_supply, bs_params, tech_params)

    # Allocation per operator
    n_op = bs_params.Nop
    energy_total = energy_bs.total / n_op
    energy_per_component = energy_bs.per_component / n_op
    energy_per_band = energy_bs.per_band / n_op
    energy = Energy(total=energy_total, per_component=energy_per_component, per_band=energy_per_band)
    impacts_total = impacts_bs.total / n_op
    impacts_per_stage = impacts_bs.per_stage / n_op
    impacts_per_process = impacts_bs.per_process / n_op
    impacts = Impacts(total=impacts_total, per_stage=impacts_per_stage, per_process=impacts_per_process)

    return volume, qos, energy, impacts, resolved_params
