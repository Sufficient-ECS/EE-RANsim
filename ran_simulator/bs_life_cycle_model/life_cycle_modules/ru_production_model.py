"""Foreground process inventory of the radio unit production."""

import numpy as np

from ...params import BSparams, RUparams, SHAREDparams, REFsituation

__all__ = ["RU_PROCESSES", "ru_elec_quantities", "ru_mech_quantities", "ru_tran_quantities",
           "ru_asse_quantities", "ru_production_quantities"]


# Foreground processes in the radio unit production module
RU_PROCESSES: tuple[str, ...] = ("e_proc", "e_trx", "e_pa", "e_sup", "m_ru", "t_ru", "a_ru")


def ru_elec_quantities(n_trx: np.ndarray, ptx_per_pa: np.ndarray, ru_params: RUparams,
    ref_situation: REFsituation) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantities of electronic subcomponents in the radio unit, per cell.

    The PCBA areas of processing units, transceivers, and power amplifiers scale with the maximum
    transmit power per power amplifier, and are multiplied by the number of chains they serve: one
    transmit and one receive chain for the processing units and the transceivers, and only one
    transmit chain for the power amplifiers. The PCBA area of the power management and supply unit
    is constant whatever the radio unit configuration.

    Parameters
    ----------
    n_trx : np.ndarray
        Number of transceivers, shape `(n_band,)`, in #.
    ptx_per_pa : np.ndarray
        Maximum transmit power per power amplifier, shape `(n_band,)`, in W.
    ru_params : RUparams
        Radio unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    e_proc : np.ndarray
        PCBA area of the processing units, shape `(n_band,)`, in cm^2.
    e_trx : np.ndarray
        PCBA area of the transceivers, shape `(n_band,)`, in cm^2.
    e_pa : np.ndarray
        PCBA area of the power amplifiers, shape `(n_band,)`, in cm^2.
    e_sup : np.ndarray
        PCBA area of the power management and supply unit, shape `(n_band,)`, in cm^2.
    """

    # Specific technology parameters
    p_star = ref_situation.Pstar
    e_proc_ref = ru_params.ePROCref
    alpha_proc = ru_params.alphaPROC
    e_trx_ref = ru_params.eTRXref
    alpha_trx = ru_params.alphaTRX
    e_pa_ref = ru_params.ePAref
    alpha_pa = ru_params.alphaPA
    e_sup_ref = ru_params.eSUPref

    # Processing units
    e_proc = 2.0 * n_trx * e_proc_ref * (ptx_per_pa / p_star) ** alpha_proc

    # Transceivers
    e_trx = 2.0 * n_trx * e_trx_ref * (ptx_per_pa / p_star) ** alpha_trx

    # Power amplifiers
    e_pa = n_trx * e_pa_ref * (ptx_per_pa / p_star) ** alpha_pa

    # Power management and supply unit
    e_sup = np.full(np.shape(n_trx), e_sup_ref)

    return e_proc, e_trx, e_pa, e_sup


def ru_mech_quantities(e_ru: np.ndarray, ru_params: RUparams, ref_situation: REFsituation) -> np.ndarray:
    """Quantity of mechanical subcomponents in the radio unit, per cell.

    The mass of the mechanical structure scales with the PCBA area of electronic subcomponents.

    Parameters
    ----------
    e_ru : np.ndarray
        PCBA area of the electronic subcomponents, shape `(n_band,)`, in cm^2.
    ru_params : RUparams
        Radio unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Mass of the mechanical structure, shape `(n_band,)`, in kg.
    """

    # Specific technology parameters
    a_star = ref_situation.Astar
    m_ru_ref = ru_params.mRUref
    alpha_ru = ru_params.alphaRU

    return m_ru_ref * (e_ru / a_star) ** alpha_ru


def ru_tran_quantities(e_ru: np.ndarray, m_ru: np.ndarray, shared_params: SHAREDparams) -> np.ndarray:
    """Upstream transport of the subcomponents from their manufacturing factories to the final
    assembly factory of the radio unit, per cell.

    Parameters
    ----------
    e_ru : np.ndarray
        PCBA area of the electronic subcomponents, shape `(n_band,)`, in cm^2.
    m_ru : np.ndarray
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

    return d_up * (e_ru * rho_pcba + m_ru)


def ru_asse_quantities(n_band: int, shared_params: SHAREDparams) -> np.ndarray:
    """Electricity consumption for the final assembly of the radio unit, per cell.

    Parameters
    ----------
    n_band : int
        Number of frequency bands, in #.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    np.ndarray
        Final assembly of the radio unit, shape `(n_band,)`, in Wh.
    """

    # Specific technology parameters
    a_elec = shared_params.aElec

    return np.full(n_band, a_elec)


def ru_production_quantities(bs_params: BSparams, ru_params: RUparams, shared_params: SHAREDparams,
    ref_situation: REFsituation) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray]:
    """Foreground process quantities of the radio unit production, per band.

    The production of the radio unit is modeled by four types of foreground processes: the
    production of electronic subcomponents (processing units, transceivers, power amplifiers, and
    the power management and supply unit), the production of mechanical subcomponents, the upstream
    transport of all subcomponents, and the final assembly of the component. These processes are
    modeled per cell (i.e., per sector and band). Since all sectors share the same configuration,
    the foreground process quantities for one cell are multiplied by the number of sectors, yielding
    the quantities per band (i.e., summed over all sectors). The returned quantities follow the
    order of `RU_PROCESSES`.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.
    ru_params : RUparams
        Radio unit production parameters.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    e_proc : np.ndarray
        PCBA area of the processing units, shape `(n_band,)`, in cm^2.
    e_trx : np.ndarray
        PCBA area of the transceivers, shape `(n_band,)`, in cm^2.
    e_pa : np.ndarray
        PCBA area of the power amplifiers, shape `(n_band,)`, in cm^2.
    e_sup : np.ndarray
        PCBA area of the power management and supply unit, shape `(n_band,)`, in cm^2.
    m_ru : np.ndarray
        Mass of the mechanical structure, shape `(n_band,)`, in kg.
    t_ru : np.ndarray
        Upstream transport of all subcomponents, shape `(n_band,)`, in kg*km.
    a_ru : np.ndarray
        Final assembly of the radio unit, shape `(n_band,)`, in Wh.
    """

    # Base station configuration
    n_trx = bs_params.NTRX
    ptx_per_pa = bs_params.PTXperPA * bs_params.Nop
    n_band = bs_params.Nband
    n_sect = bs_params.Nsect

    # Production of electronic subcomponents
    e_proc, e_trx, e_pa, e_sup = ru_elec_quantities(n_trx, ptx_per_pa, ru_params, ref_situation)
    e_ru = e_proc + e_trx + e_pa + e_sup

    # Production of mechanical subcomponents
    m_ru = ru_mech_quantities(e_ru, ru_params, ref_situation)

    # Upstream transport of all subcomponents
    t_ru = ru_tran_quantities(e_ru, m_ru, shared_params)

    # Final assembly of the component
    a_ru = ru_asse_quantities(n_band, shared_params)

    # Quantities per band
    e_proc = n_sect * e_proc
    e_trx = n_sect * e_trx
    e_pa = n_sect * e_pa
    e_sup = n_sect * e_sup
    m_ru = n_sect * m_ru
    t_ru = n_sect * t_ru
    a_ru = n_sect * a_ru

    return e_proc, e_trx, e_pa, e_sup, m_ru, t_ru, a_ru
