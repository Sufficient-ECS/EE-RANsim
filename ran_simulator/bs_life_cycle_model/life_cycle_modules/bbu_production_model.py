"""Foreground process inventory of the baseband unit production."""

import numpy as np

from ...params import BSparams, BBUparams, SHAREDparams, REFsituation

__all__ = ["BBU_PROCESSES", "bbu_elec_quantities", "bbu_mech_quantities", "bbu_tran_quantities",
           "bbu_asse_quantities", "bbu_production_quantities"]


# Foreground processes in the baseband unit production module
BBU_PROCESSES: tuple[str, ...] = ("e_link", "e_phy", "e_anci", "m_bbu", "t_bbu", "a_bbu")


def bbu_elec_quantities(n_sect: int, n_band: int, n_layer_max: np.ndarray, bw: np.ndarray,
    tau_dl: np.ndarray, tau_ul: np.ndarray, bbu_params: BBUparams, ref_situation: REFsituation
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantities of electronic subcomponents in the baseband unit, per cell.

    The total PCBA area of data link layer boards is modeled for the entire base station, then
    equally allocated to each cell. The PCBA area of physical layer boards is modeled per cell and
    scales with the maximum number of spatial data layers, the bandwidth, and the number of baseband
    processing units required for duplexing the DL and UL. The PCBA area of ancillary subcomponents
    scales with the sum of both.

    Parameters
    ----------
    n_sect : int
        Number of sectors, in #.
    n_band : int
        Number of frequency bands, in #.
    n_layer_max : np.ndarray
        Maximum number of spatial data layers, shape `(n_band,)`, in #.
    bw : np.ndarray
        Bandwidth, shape `(n_band,)`, in MHz.
    tau_dl : np.ndarray
        Downlink time ratio, shape `(n_band,)`.
    tau_ul : np.ndarray
        Uplink time ratio, shape `(n_band,)`.
    bbu_params : BBUparams
        Baseband unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    e_link : np.ndarray
        PCBA area of the data link layer boards, shape `(n_band,)`, in cm^2.
    e_phy : np.ndarray
        PCBA area of the physical layer boards, shape `(n_band,)`, in cm^2.
    e_anci : np.ndarray
        PCBA area of the ancillary subcomponents, shape `(n_band,)`, in cm^2.
    """

    # Specific technology parameters
    b_star = ref_situation.Bstar
    e_link_ref = bbu_params.eLINKref
    alpha_link = bbu_params.alphaLINK
    delta_bbp = bbu_params.deltaBBP
    e_phy_ref = bbu_params.ePHYref
    alpha_phy = bbu_params.alphaPHY
    beta_anci = bbu_params.betaAnci

    # Data link layer boards
    n_cell = n_sect * n_band
    e_link = np.full(n_band, 1.0 / n_cell * e_link_ref * n_cell ** alpha_link)

    # Physical layer boards
    n_bbp = (tau_dl + tau_ul) + (2.0 - (tau_dl + tau_ul)) * delta_bbp
    e_phy = n_layer_max * n_bbp * e_phy_ref * (bw / b_star) ** alpha_phy

    # Ancillary subcomponents
    e_anci = (e_link + e_phy) * beta_anci

    return e_link, e_phy, e_anci


def bbu_mech_quantities(e_bbu: np.ndarray, bbu_params: BBUparams, ref_situation: REFsituation) -> np.ndarray:
    """Quantity of mechanical subcomponents in the baseband unit, per cell.

    The mass of the mechanical structure scales with the PCBA area of electronic subcomponents.

    Parameters
    ----------
    e_bbu : np.ndarray
        PCBA area of the electronic subcomponents, shape `(n_band,)`, in cm^2.
    bbu_params : BBUparams
        Baseband unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Mass of the mechanical structure, shape `(n_band,)`, in kg.
    """

    # Specific technology parameters
    a_star = ref_situation.Astar
    m_bbu_ref = bbu_params.mBBUref
    alpha_bbu = bbu_params.alphaBBU

    return m_bbu_ref * (e_bbu / a_star) ** alpha_bbu


def bbu_tran_quantities(e_bbu: np.ndarray, m_bbu: np.ndarray, shared_params: SHAREDparams) -> np.ndarray:
    """Upstream transport of the subcomponents from their manufacturing factories to the final
    assembly factory of the baseband unit, per cell.

    Parameters
    ----------
    e_bbu : np.ndarray
        PCBA area of the electronic subcomponents, shape `(n_band,)`, in cm^2.
    m_bbu : np.ndarray
        Mass of the mechanical subcomponents, shape `(n_band,)`, in kg.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    np.ndarray
        Upstream transport of all subcomponents, shape `(n_band,)`, in kg*km.
    """

    # Specific technology parameters
    d_up = shared_params.dUpDown
    rho_pcba = shared_params.rhoPCBA

    return d_up * (e_bbu * rho_pcba + m_bbu)


def bbu_asse_quantities(n_band: int, shared_params: SHAREDparams) -> np.ndarray:
    """Electricity consumption for the final assembly of the baseband unit, per cell.

    Parameters
    ----------
    n_band : int
        Number of frequency bands, in #.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    np.ndarray
        Final assembly of the baseband unit, shape `(n_band,)`, in Wh.
    """

    # Specific technology parameters
    a_elec = shared_params.aElec

    return np.full(n_band, a_elec)


def bbu_production_quantities(bs_params: BSparams, bbu_params: BBUparams,
    shared_params: SHAREDparams, ref_situation: REFsituation
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Foreground process quantities of the baseband unit production, per band.

    The production of the baseband unit is modeled by four types of foreground processes: the
    production of electronic subcomponents (data link layer boards, physical layer boards, and
    ancillary subcomponents), the production of mechanical subcomponents, the upstream transport of
    all subcomponents, and the final assembly of the component. These processes are modeled per cell
    (i.e., per sector and band). Since all sectors share the same configuration, the foreground
    process quantities for one cell are multiplied by the number of sectors, yielding the quantities
    per band (i.e., summed over all sectors). The returned quantities follow the order of
    `BBU_PROCESSES`.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.
    bbu_params : BBUparams
        Baseband unit production parameters.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    e_link : np.ndarray
        PCBA area of the data link layer boards, shape `(n_band,)`, in cm^2.
    e_phy : np.ndarray
        PCBA area of the physical layer boards, shape `(n_band,)`, in cm^2.
    e_anci : np.ndarray
        PCBA area of the ancillary subcomponents, shape `(n_band,)`, in cm^2.
    m_bbu : np.ndarray
        Mass of the mechanical structure, shape `(n_band,)`, in kg.
    t_bbu : np.ndarray
        Upstream transport of all subcomponents, shape `(n_band,)`, in kg*km.
    a_bbu : np.ndarray
        Final assembly of the baseband unit, shape `(n_band,)`, in Wh.
    """

    # Base station configuration
    n_sect = bs_params.Nsect
    n_band = bs_params.Nband
    n_layer_max = bs_params.NlayerMax
    bw = bs_params.BW * bs_params.Nop
    tau_dl = bs_params.TauDL
    tau_ul = bs_params.TauUL

    # Production of electronic subcomponents
    e_link, e_phy, e_anci = bbu_elec_quantities(n_sect, n_band, n_layer_max, bw, tau_dl, tau_ul, bbu_params, ref_situation)
    e_bbu = e_link + e_phy + e_anci

    # Production of mechanical subcomponents
    m_bbu = bbu_mech_quantities(e_bbu, bbu_params, ref_situation)

    # Upstream transport of all subcomponents
    t_bbu = bbu_tran_quantities(e_bbu, m_bbu, shared_params)

    # Final assembly of the component
    a_bbu = bbu_asse_quantities(n_band, shared_params)

    # Quantities per band
    e_link = n_sect * e_link
    e_phy = n_sect * e_phy
    e_anci = n_sect * e_anci
    m_bbu = n_sect * m_bbu
    t_bbu = n_sect * t_bbu
    a_bbu = n_sect * a_bbu

    return e_link, e_phy, e_anci, m_bbu, t_bbu, a_bbu
