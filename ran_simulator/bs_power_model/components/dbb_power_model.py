"""Power consumption model of the digital baseband."""

import numpy as np

from ...params import BSparams, DBBparams, REFsituation

__all__ = ["link_power_consumption_full", "phy_power_consumption_full", "dbb_power_consumption_avg"]


def link_power_consumption_full(n_sect: int, n_band: int, dbb_params: DBBparams) -> np.ndarray:
    """Full working power consumption of the data link layer processor, per band.

    The total power consumption of the data link layer processor for the entire base station
    sublinearly scales with the number of cells. It is then equally allocated to each cell such that
    the power consumption per cell decreases as the number of cells increases.

    Parameters
    ----------
    n_sect : int
        Number of sectors, in #.
    n_band : int
        Number of frequency bands, in #.
    dbb_params : DBBparams
        Digital baseband parameters.

    Returns
    -------
    np.ndarray
        Data link layer power consumption, shape `(n_band,)`, in W.
    """

    # Specific technology parameters
    p_link_ref = dbb_params.PLINKref
    alpha_link = dbb_params.alphaLINK

    n_cell = n_sect * n_band
    return np.full(n_band, p_link_ref / (n_cell ** alpha_link))


def phy_power_consumption_full(bw: np.ndarray, dbb_params: DBBparams, ref_situation: REFsituation) -> np.ndarray:
    """Full working power consumption of the physical layer processor, per band.

    The power consumption of the physical layer processor scales with the bandwidth.

    Parameters
    ----------
    bw : np.ndarray
        Bandwidth, shape `(n_band,)`, in MHz.
    dbb_params : DBBparams
        Digital baseband parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Physical layer power consumption, shape `(n_band,)`, in W.
    """

    # Specific technology parameters
    b_star = ref_situation.Bstar
    p_phy_ref = dbb_params.PPHYref
    alpha_phy = dbb_params.alphaPHY

    return p_phy_ref * (bw / b_star) ** alpha_phy


def dbb_power_consumption_avg(bs_params: BSparams, dbb_params: DBBparams, ref_situation: REFsituation) -> np.ndarray:
    """Per-frame average power consumption of the digital baseband, per sector and band.

    The digital baseband is modeled by three subcomponents: the data link layer processor, the
    downlink physical layer processor, and the uplink physical layer processor. The data link layer
    processor is always active at full power consumption. The power consumption of physical layer
    processors is weighted by the fraction of time spent in full working, idle and sleep modes over
    the frame duration. Since all sectors share the same configuration, the power consumption is
    identical for all sectors.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.
    dbb_params : DBBparams
        Digital baseband parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Average digital baseband power consumption, shape `(n_sect, n_band)`, in W.
    """

    # -------- States of the subcomponents --------
    # Base station configuration
    n_sect = bs_params.Nsect
    n_band = bs_params.Nband
    bw = bs_params.BW * bs_params.Nop

    # Data link layer processor
    power_link_full = link_power_consumption_full(n_sect, n_band, dbb_params)

    # Physical layer processors
    power_phy_full = phy_power_consumption_full(bw, dbb_params, ref_situation)
    power_phy_idle = power_phy_full * dbb_params.deltaPHYidle
    power_phy_sleep = power_phy_full * dbb_params.deltaPHYsleep

    # -------- Weighting of the subcomponent states --------
    # Base station configuration
    n_layer_max = bs_params.NlayerMax
    n_layer_max_act = bs_params.NlayerMax_act
    tau_dl = bs_params.TauDL
    tau_ul = bs_params.TauUL

    # Data link layer processor
    power_link_avg = power_link_full

    # Downlink physical layer processor
    power_phy_dl_avg_full = n_layer_max_act * power_phy_full * tau_dl
    power_phy_dl_avg_idle = n_layer_max_act * power_phy_idle * (1 - tau_dl)
    power_phy_dl_avg_sleep = (n_layer_max - n_layer_max_act) * power_phy_sleep
    power_phy_dl_avg = power_phy_dl_avg_full + power_phy_dl_avg_idle + power_phy_dl_avg_sleep

    # Uplink physical layer processor
    power_phy_ul_avg_full = n_layer_max_act * power_phy_full * tau_ul
    power_phy_ul_avg_idle = n_layer_max_act * power_phy_idle * (1 - tau_ul)
    power_phy_ul_avg_sleep = (n_layer_max - n_layer_max_act) * power_phy_sleep
    power_phy_ul_avg = power_phy_ul_avg_full + power_phy_ul_avg_idle + power_phy_ul_avg_sleep

    # -------- Aggregation of the subcomponents --------
    power_dbb_avg = power_link_avg + power_phy_dl_avg + power_phy_ul_avg

    return np.tile(power_dbb_avg, (n_sect, 1))
