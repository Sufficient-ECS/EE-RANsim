"""Foreground process inventory of the use stage."""

import numpy as np

from ...params import BSparams

__all__ = ["USE_PROCESSES", "use_quantities"]


# Foreground processes in the use stage module
USE_PROCESSES: tuple[str, ...] = ("elec_cons",)


def use_quantities(power_cons: float | np.ndarray, bs_params: BSparams) -> tuple[float]:
    """Foreground process quantities of the use stage, for the entire base station.

    The use stage is modeled by a single foreground process: the electricity consumption of the base
    station over its lifetime. It is computed by multiplying the average power consumption by the
    number of operating hours over the lifetime. The actual power consumption can be provided in any
    form whose samples all represent time periods of equal duration (e.g., a single average value,
    an hourly profile over one typical day, or an hourly profile over one year). All samples are
    given equal weight in the average. The returned quantities follow the order of `USE_PROCESSES`.

    Parameters
    ----------
    power_cons : float or np.ndarray
        Actual power consumption of the base station, scalar or array of any shape, in W.
    bs_params : BSparams
        Base station parameters.

    Returns
    -------
    elec_cons : float
        Electricity consumption of the base station over its lifetime, in Wh.
    """

    # Base station configuration
    lifetime = bs_params.Lifetime

    # Electricity consumption over the lifetime (365 days per year, 24 hours per day)
    elec_cons = lifetime * 365 * 24 * np.mean(power_cons)

    return (elec_cons,)
