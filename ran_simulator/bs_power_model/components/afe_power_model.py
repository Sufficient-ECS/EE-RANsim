"""Power consumption model of the analog front end."""

import numpy as np

from ...params import AFEparams, BSparams, REFsituation

__all__ = ["proc_power_consumption_full", "trx_power_consumption_full", "afe_power_consumption_avg"]


def proc_power_consumption_full(n_sect: int, bw: np.ndarray, ptx_cell: np.ndarray,
    ru_type: np.ndarray, afe_params: AFEparams, ref_situation: REFsituation) -> np.ndarray:
    """Full working power consumption of the front end processor, per band.

    The power consumption of the front end processor scales with the bandwidth and with the maximum
    transmit power per cell. The reference power consumption differs between traditional radio units
    and active antenna units. With a radio frequency unit installed inside the cabinet, the total
    power consumption scales with the total transmit power of all sectors and is then equally
    allocated to each cell.

    Parameters
    ----------
    n_sect : int
        Number of sectors, in #.
    bw : np.ndarray
        Bandwidth, shape `(n_band,)`, in MHz.
    ptx_cell : np.ndarray
        Maximum transmit power per cell, shape `(n_band,)`, in W.
    ru_type : np.ndarray
        Radio unit type, shape `(n_band,)`.
    afe_params : AFEparams
        Analog front end parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Front end processor power consumption, shape `(n_band,)`, in W.
    """

    # Specific technology parameters
    b_star = ref_situation.Bstar
    p_star = ref_situation.Pstar
    p_proc_ref_tradi = afe_params.PPROCrefTradi
    p_proc_ref_aau = afe_params.PPROCrefAAU
    alpha_proc_b = afe_params.alphaPROCb
    alpha_proc_p = afe_params.alphaPROCp

    # With an AAU, the reference power consumption is different
    p_proc_ref = np.where(ru_type == "AAU", p_proc_ref_aau, p_proc_ref_tradi)
    # With an RFU, the processor is shared between all sectors of the band
    rfu_mult = np.where(ru_type == "RFU", n_sect, 1)

    return p_proc_ref * (bw / b_star) ** alpha_proc_b * (ptx_cell * rfu_mult / p_star) ** alpha_proc_p / rfu_mult


def trx_power_consumption_full(bw: np.ndarray, ptx_max: np.ndarray, ru_type: np.ndarray,
    afe_params: AFEparams, ref_situation: REFsituation) -> np.ndarray:
    """Full working power consumption of a transceiver chain, per band.

    The power consumption of the transceiver chain scales with the bandwidth and with the maximum
    transmit power per power amplifier. The reference power consumption differs between active
    antenna units and traditional radio units.

    Parameters
    ----------
    bw : np.ndarray
        Bandwidth, shape `(n_band,)`, in MHz.
    ptx_max : np.ndarray
        Maximum transmit power per power amplifier, shape `(n_band,)`, in W.
    ru_type : np.ndarray
        Radio unit type, shape `(n_band,)`.
    afe_params : AFEparams
        Analog front end parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Transceiver chain power consumption, shape `(n_band,)`, in W.
    """

    # Specific technology parameters
    b_star = ref_situation.Bstar
    p_star = ref_situation.Pstar
    p_trx_ref_tradi = afe_params.PTRXrefTradi
    p_trx_ref_aau = afe_params.PTRXrefAAU
    alpha_trx_b = afe_params.alphaTRXb
    alpha_trx_p = afe_params.alphaTRXp

    # With an AAU, the reference power consumption is different
    p_trx_ref = np.where(ru_type == "AAU", p_trx_ref_aau, p_trx_ref_tradi)

    return p_trx_ref * (bw / b_star) ** alpha_trx_b * (ptx_max / p_star) ** alpha_trx_p


def afe_power_consumption_avg(bs_params: BSparams, afe_params: AFEparams,
    ref_situation: REFsituation) -> np.ndarray:
    """Per-frame average power consumption of the analog front end, per sector and band.

    The analog front end is modeled by three subcomponents: the front end processor, the
    transmitters, and the receivers. The front end processor is active at full power consumption
    whenever its band is active and otherwise asleep. The power consumption of the transmitters and
    receivers is weighted by the fraction of time spent in full working, idle and sleep modes over
    the frame duration. Since all sectors share the same configuration, the power consumption is
    identical for all sectors.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.
    afe_params : AFEparams
        Analog front end parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Average analog front end power consumption, per sector and band, shape `(n_sect, n_band)`,
        in W.
    """

    # -------- States of the subcomponents --------
    # Base station configuration
    n_sect = bs_params.Nsect
    bw = bs_params.BW * bs_params.Nop
    ptx_max = bs_params.PTXperPA * bs_params.Nop
    ru_type = bs_params.RUtype
    n_trx = bs_params.NTRX

    # Front end processor
    ptx_cell = n_trx * ptx_max
    power_proc_full = proc_power_consumption_full(n_sect, bw, ptx_cell, ru_type, afe_params, ref_situation)
    power_proc_sleep = power_proc_full * afe_params.deltaPROCsleep

    # Transceiver chains
    power_trx_full = trx_power_consumption_full(bw, ptx_max, ru_type, afe_params, ref_situation)
    power_trx_idle = power_trx_full * afe_params.deltaTRXidle
    power_trx_sleep = power_trx_full * afe_params.deltaTRXsleep

    # -------- Weighting of the subcomponent states --------
    # Base station configuration
    n_band = bs_params.Nband
    n_band_act = bs_params.Nband_act
    n_trx_act = bs_params.NTRX_act
    tau_dl = bs_params.TauDL
    tau_ul = bs_params.TauUL

    # Front end processor
    is_band_act = np.concatenate([np.ones(n_band_act), np.zeros(n_band - n_band_act)])
    power_proc_avg_full = power_proc_full * is_band_act
    power_proc_avg_sleep = power_proc_sleep * (1 - is_band_act)
    power_proc_avg = power_proc_avg_full + power_proc_avg_sleep

    # Transmitters
    power_tx_avg_full = n_trx_act * power_trx_full * tau_dl
    power_tx_avg_idle = n_trx_act * power_trx_idle * (1 - tau_dl)
    power_tx_avg_sleep = (n_trx - n_trx_act) * power_trx_sleep
    power_tx_avg = power_tx_avg_full + power_tx_avg_idle + power_tx_avg_sleep

    # Receivers
    power_rx_avg_full = n_trx_act * power_trx_full * tau_ul
    power_rx_avg_idle = n_trx_act * power_trx_idle * (1 - tau_ul)
    power_rx_avg_sleep = (n_trx - n_trx_act) * power_trx_sleep
    power_rx_avg = power_rx_avg_full + power_rx_avg_idle + power_rx_avg_sleep

    # -------- Aggregation of the subcomponents --------
    power_afe_avg = power_proc_avg + power_tx_avg + power_rx_avg

    return np.tile(power_afe_avg, (n_sect, 1))
