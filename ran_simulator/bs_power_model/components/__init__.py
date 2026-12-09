"""Power consumption of the base station components."""

from .dbb_power_model import dbb_power_consumption_avg, link_power_consumption_full, phy_power_consumption_full
from .afe_power_model import afe_power_consumption_avg, proc_power_consumption_full, trx_power_consumption_full
from .pas_power_model import pas_power_consumption_avg, pa_power_consumption, pa_power_model_params
from .acs_power_model import acs_power_consumption
from .ups_power_model import ups_power_consumption

__all__ = [
    "dbb_power_consumption_avg", "link_power_consumption_full", "phy_power_consumption_full",
    "afe_power_consumption_avg", "proc_power_consumption_full", "trx_power_consumption_full",
    "pas_power_consumption_avg", "pa_power_consumption", "pa_power_model_params",
    "acs_power_consumption",
    "ups_power_consumption"
]
