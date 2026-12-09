"""Power consumption model of the power amplification stage."""

import dataclasses
import numpy as np

from ...params import BSparams, PASparams, PROTparams
from ...utils import db_to_lin

__all__ = ["pa_power_model_params", "pa_power_consumption", "pas_power_consumption_avg"]


def _beta_param(papr_max_lin: float) -> float:
    """Shape parameter beta of the signal envelope distribution."""
    return -2.5 + 0.5 * np.sqrt(24.0 * papr_max_lin + 1.0)


def pa_power_model_params(eta_pa_sat: float, papr_max_db: float, pa_archi: str
    ) -> tuple[float, float, float]:
    """Resolve the generalized power model parameters for a given power amplifier architecture.

    The drain efficiency at maximum output power is derived from the drain efficiency at saturation,
    by accounting for the output power back-off imposed by the maximum peak-to-average power ratio
    of the signal and the distribution of the signal envelope. The normalized static power
    consumption and the scaling exponent of the dynamic power consumption are specific to each
    architecture.

    Parameters
    ----------
    eta_pa_sat : float
        Drain efficiency of the power amplifier at saturation.
    papr_max_db : float
        Maximum peak-to-average power ratio, dB scale.
    pa_archi : str
        Power amplifier architecture: one of "Class-A", "Class-AB", "Class-B", "Doherty", "ET",
        "APT".

    Returns
    -------
    eta_pa_max : float
        Drain efficiency at the maximum output power of the power amplifier.
    xi_pa : float
        Normalized static power consumption of the power amplifier.
    n_pa : float
        Scaling exponent for the dynamic power consumption of the power amplifier.
    """

    papr_max_lin = db_to_lin(papr_max_db)
    beta = _beta_param(papr_max_lin)

    if pa_archi == "Class-A":
        xi, n_pa = 1.0, 0.5
        eta_pa_max = eta_pa_sat / papr_max_lin / (xi + (1 - xi) * 2 / (beta + 2))
    elif pa_archi == "Class-AB":
        xi, n_pa = 0.04, 0.5
        eta_pa_max = eta_pa_sat / papr_max_lin / (xi + (1 - xi) * 2 / (beta + 2))
    elif pa_archi == "Class-B":
        xi, n_pa = 0.0, 0.5
        eta_pa_max = eta_pa_sat / papr_max_lin / (xi + (1 - xi) * 2 / (beta + 2))
    elif pa_archi == "Doherty":
        xi, n_pa = 0.04, 0.6
        eta_pa_max = eta_pa_sat / papr_max_lin / (xi + (1 - xi) / (beta + 2) * ((beta + 4) / 4 * 0.5**beta + 1))
    elif pa_archi == "ET":
        xi, n_pa = 0.04, 1
        eta_pa_max = eta_pa_sat / (1 + xi * (papr_max_lin - 1))
    elif pa_archi == "APT":
        xi, n_pa = 0.04, 1
        eta_pa_max = eta_pa_sat / papr_max_lin / (xi + (1 - xi) * 2 / (beta + 2))

    xi_pa = xi * papr_max_lin / eta_pa_sat * eta_pa_max

    return eta_pa_max, xi_pa, n_pa


def pa_power_consumption(ptx: np.ndarray, ptx_max: np.ndarray, ptx_full: np.ndarray
    , pas_params: PASparams) -> np.ndarray:
    """Per-symbol power consumption of the power amplifier, per band.

    The power consumption of the power amplifier is the sum of a static power consumption,
    proportional to the maximum power consumption, and of a dynamic power consumption, which scales
    non-linearly with the per-symbol output power up to the full-load power consumption.

    Parameters
    ----------
    ptx : np.ndarray
        Per-symbol output power, shape `(n_band,)`, in W.
    ptx_max : np.ndarray
        Maximum output power, shape `(n_band,)`, in W.
    ptx_full : np.ndarray
        Full-load output power, shape `(n_band,)`, in W.
    pas_params : PASparams
        Power amplification stage parameters.

    Returns
    -------
    np.ndarray
        Power amplifier power consumption, shape `(n_band,)`, in W.
    """

    # Specific technology parameters
    eta_pa_max = pas_params.etaPAmax
    xi_pa = pas_params.xiPA
    n_pa = pas_params.nPA

    return (xi_pa * ptx_max + (1 - xi_pa) * ptx_full ** (1 - n_pa) * ptx ** n_pa) / eta_pa_max


def pas_power_consumption_avg(load: np.ndarray, bs_params: BSparams, pas_params: PASparams
    , prot_params: PROTparams) -> np.ndarray:
    """Per-frame average power consumption of the power amplification stage, per sector and band.

    The power amplification stage is modeled by multiple power amplifiers. The power consumption of
    power amplifiers is weighted by the fraction of time spent in full working, signaling-only, DTX,
    idle and sleep modes over the frame duration.

    Parameters
    ----------
    load : np.ndarray
        Per-frame average physical resource load, shape `(n_sect, n_band)`.
    bs_params : BSparams
        Base station parameters.
    pas_params : PASparams
        Power amplification stage parameters.
    prot_params : PROTparams
        Communication protocol parameters.

    Returns
    -------
    np.ndarray
        Average power amplification stage power consumption, shape `(n_sect, n_band)`, in W.
    """

    # -------- States of the power amplifiers --------
    # Base station configuration
    pa_archi = bs_params.PAarchi
    eta_pa_sat = bs_params.EtaPAsat
    ptx_max = bs_params.PTXperPA * bs_params.Nop
    ptx_full = bs_params.PTXperPA_full * bs_params.Nop
    ptx_sig = ptx_full * db_to_lin(bs_params.SigBoost) * prot_params.FracSig
    ptx_empty = np.zeros_like(ptx_full)

    # Power amplifier power model parameters
    eta_pa_max = pas_params.etaPAmax.astype(float)
    xi_pa = pas_params.xiPA.astype(float)
    n_pa = pas_params.nPA.astype(float)
    for i in np.flatnonzero(pa_archi != "custom"):
        eta_pa_max[i], xi_pa[i], n_pa[i] = pa_power_model_params(eta_pa_sat[i], prot_params.PAPRmax[i], pa_archi[i])
    pas_params = dataclasses.replace(pas_params, etaPAmax=eta_pa_max, xiPA=xi_pa, nPA=n_pa)

    power_pa_full = pa_power_consumption(ptx_full, ptx_max, ptx_full, pas_params)
    power_pa_sig = pa_power_consumption(ptx_sig, ptx_max, ptx_full, pas_params)
    power_pa_empty = pa_power_consumption(ptx_empty, ptx_max, ptx_full, pas_params)
    power_pa_dtx = power_pa_empty * pas_params.deltaPAdtx
    power_pa_idle = power_pa_empty * pas_params.deltaPAidle
    power_pa_sleep = power_pa_empty * pas_params.deltaPAsleep

    # -------- Weighting of the power amplifier states --------
    # Base station configuration
    n_pa_act = bs_params.NTRX_act
    n_pa_tot = bs_params.NTRX
    tau_dl = bs_params.TauDL
    tau_sig = prot_params.TauSig * bs_params.NlayerMax_act / bs_params.Npol

    power_pas_avg_full = n_pa_act * power_pa_full * tau_dl * load
    power_pas_avg_sig = n_pa_act * power_pa_sig * tau_dl * (1 - load) * tau_sig
    power_pas_avg_dtx = n_pa_act * power_pa_dtx * tau_dl * (1 - load) * (1 - tau_sig)
    power_pas_avg_idle = n_pa_act * power_pa_idle * (1 - tau_dl)
    power_pas_avg_sleep = (n_pa_tot - n_pa_act) * power_pa_sleep

    return power_pas_avg_full + power_pas_avg_sig + power_pas_avg_dtx + power_pas_avg_idle + power_pas_avg_sleep
