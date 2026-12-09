"""Power consumption model of the uninterruptible power supply."""

import numpy as np

from ...params import UPSparams

__all__ = ["ups_power_consumption"]


def ups_power_consumption(power_cons_dbb: np.ndarray, power_cons_afe: np.ndarray,
    power_cons_pas: np.ndarray, power_cons_acs: np.ndarray, ups_params: UPSparams) -> np.ndarray:
    """Power consumption of the uninterruptible power supply, per sector and band.

    The uninterruptible power supply delivers stable electrical power to all active components and
    is modeled for the base station as a whole.

    Parameters
    ----------
    power_cons_dbb : np.ndarray
        Digital baseband power consumption, shape `(n_sect, n_band)`, in W.
    power_cons_afe : np.ndarray
        Analog front end power consumption, shape `(n_sect, n_band)`, in W.
    power_cons_pas : np.ndarray
        Power amplification stage power consumption, shape `(n_sect, n_band)`, in W.
    power_cons_acs : np.ndarray
        Active cooling system power consumption, shape `(n_sect, n_band)`, in W.
    ups_params : UPSparams
        Uninterruptible power supply parameters.

    Returns
    -------
    np.ndarray
        Uninterruptible power supply power consumption, shape `(n_sect, n_band)`, in W.
    """

    power_cons_bs_excl_ups = power_cons_dbb + power_cons_afe + power_cons_pas + power_cons_acs

    return power_cons_bs_excl_ups * (1.0 / ups_params.etaSupply - 1.0)
