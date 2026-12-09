"""Foreground process inventory of the antenna unit production."""

import numpy as np

from ...params import BSparams, AUparams, SHAREDparams, REFsituation
from ...utils import db_to_lin

__all__ = ["AU_PROCESSES", "antenna_elements", "antenna_area", "au_elec_quantities", "au_mech_quantities",
           "au_tran_quantities", "au_asse_quantities", "au_production_quantities"]


# Foreground processes in the antenna unit production module
AU_PROCESSES: tuple[str, ...] = ("e_ae", "m_au", "t_au", "a_au")


def antenna_elements(n_trx: np.ndarray, n_pol: np.ndarray, g_ant: np.ndarray, with_abf: np.ndarray,
    au_params: AUparams) -> np.ndarray:
    """Number of antenna elements in the antenna array of one cell.

    Without adaptive beamforming, an antenna array may contain multiple independent subarrays, each
    handling `n_pol` polarizations. The number of antenna elements per subarray is the ratio between
    the maximum total antenna gain and the gain of one antenna element. With adaptive beamforming,
    all antenna elements of the array contribute to the total antenna gain such that the total
    number of antenna elements in the array is directly the ratio between the maximum total antenna
    gain and the gain of one antenna element. In both cases, each transceiver is connected to at
    least one polarization of one antenna element.

    Parameters
    ----------
    n_trx : np.ndarray
        Number of transceivers, shape `(n_band,)`, in #.
    n_pol : np.ndarray
        Number of antenna polarizations, shape `(n_band,)`, in #.
    g_ant : np.ndarray
        Maximum total antenna gain, shape `(n_band,)`, in dBi.
    with_abf : np.ndarray
        Adaptive beamforming capability, shape `(n_band,)`.
    au_params : AUparams
        Antenna unit production parameters.

    Returns
    -------
    np.ndarray
        Total number of antenna elements, shape `(n_band,)`, in #.
    """

    # Specific technology parameters
    g_ae_without_abf = au_params.GAEwithoutABF
    g_ae_with_abf = au_params.GAEwithABF

    # Without adaptive beamforming
    n_ae_without_abf = n_trx / n_pol * np.maximum(np.round(db_to_lin(g_ant - g_ae_without_abf)), 1.0)

    # With adaptive beamforming
    n_ae_with_abf = np.maximum(np.round(db_to_lin(g_ant - g_ae_with_abf)), n_trx / n_pol)

    return np.where(with_abf, n_ae_with_abf, n_ae_without_abf)


def antenna_area(fc: np.ndarray, n_ae: np.ndarray, with_abf: np.ndarray, ru_type: np.ndarray,
    au_params: AUparams, ref_situation: REFsituation) -> tuple[np.ndarray, int]:
    """Antenna area of the antenna unit supporting each cell.

    The area of one antenna array is the product of its number of antenna elements with the area
    occupied by one antenna element, which scales with the squared wavelength. In a traditional
    antenna unit, the arrays of bands from different frequency ranges are superimposed, whereas
    those from the same frequency range are placed side by side, such that the total antenna area
    corresponds to the greatest area occupied by one frequency range. An active antenna unit
    supports a single band, such that its antenna area is directly the area of the antenna array.

    Parameters
    ----------
    fc : np.ndarray
        Carrier frequency, shape `(n_band,)`, in GHz.
    n_ae : np.ndarray
        Number of antenna elements, shape `(n_band,)`, in #.
    with_abf : np.ndarray
        Adaptive beamforming capability, shape `(n_band,)`.
    ru_type : np.ndarray
        Radio unit type, shape `(n_band,)`.
    au_params : AUparams
        Antenna unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    area_au : np.ndarray
        Antenna area of the antenna unit supporting each band, shape `(n_band,)`, in cm^2.
    n_band_tradi : int
        Number of bands supported by the traditional antenna unit, in #.
    """

    # Specific technology parameters
    f_star = ref_situation.Fstar
    beta_h_without_abf = au_params.betaHwithoutABF
    beta_h_with_abf = au_params.betaHwithABF
    beta_v = au_params.betaV

    # Number of bands in the traditional antenna unit
    is_aau = ru_type == "AAU"
    n_band_tradi = int(np.sum(~is_aau))

    # Area of all antenna arrays
    beta_h = np.where(with_abf, beta_h_with_abf, beta_h_without_abf)
    area_all = n_ae * beta_h * beta_v * (30.0 * f_star / fc) ** 2

    # Area of the traditional antenna unit
    FREQUENCY_RANGES = ((0.38, 1.0), (1.0, 1.7), (1.7, 2.3), (2.3, 3.0), (3.0, 5.0), (5.0, 6.0))  # (lower, upper] bounds, in GHz
    area_per_range = [np.sum(area_all[(fc > f_low) & (fc <= f_high) & ~is_aau]) for f_low, f_high in FREQUENCY_RANGES]
    area_tradi = max(area_per_range)

    # Area of the active antenna unit
    area_au = np.where(is_aau, area_all, area_tradi)

    return area_au, n_band_tradi


def au_elec_quantities(fc: np.ndarray, n_ae: np.ndarray, au_params: AUparams, ref_situation: REFsituation) -> np.ndarray:
    """Quantity of electronic subcomponents in the antenna unit, per cell.

    The mass of one antenna element scales with its size, which is proportional to the wavelength.

    Parameters
    ----------
    fc : np.ndarray
        Carrier frequency, shape `(n_band,)`, in GHz.
    n_ae : np.ndarray
        Number of antenna elements, shape `(n_band,)`, in #.
    au_params : AUparams
        Antenna unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Mass of the antenna elements, shape `(n_band,)`, in kg.
    """

    # Specific technology parameters
    f_star = ref_situation.Fstar
    e_ae_ref = au_params.eAEref
    alpha_ae = au_params.alphaAE

    return n_ae * e_ae_ref * (fc / f_star) ** alpha_ae


def au_mech_quantities(area_au: np.ndarray, n_band_tradi: int, ru_type: np.ndarray,
    au_params: AUparams, ref_situation: REFsituation) -> np.ndarray:
    """Quantity of mechanical subcomponents in the antenna unit, per cell.

    The mass of the mechanical structure (reflective plane and radome) scales with the antenna area.
    The mass of a traditional antenna unit is uniformly allocated to all the bands it supports,
    whereas an active antenna unit supports a single band.

    Parameters
    ----------
    area_au : np.ndarray
        Antenna area of the antenna unit supporting each band, shape `(n_band,)`, in cm^2.
    n_band_tradi : int
        Number of bands supported by the traditional antenna unit, in #.
    ru_type : np.ndarray
        Radio unit type, shape `(n_band,)`.
    au_params : AUparams
        Antenna unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Mass of the mechanical structure, shape `(n_band,)`, in kg.
    """

    # Specific technology parameters
    a_star = ref_situation.Astar
    m_au_ref_tradi = au_params.mAUrefTradi
    m_au_ref_aau = au_params.mAUrefAAU
    alpha_au = au_params.alphaAU

    is_aau = ru_type == "AAU"
    # Share of the antenna unit mass allocated to each band
    m_share = np.where(is_aau, 1.0, 1.0 / max(n_band_tradi, 1))
    # With an AAU, the reference mass is different
    m_au_ref = np.where(is_aau, m_au_ref_aau, m_au_ref_tradi)

    return m_share * m_au_ref * (area_au / a_star) ** alpha_au


def au_tran_quantities(e_au: np.ndarray, m_au: np.ndarray, shared_params: SHAREDparams) -> np.ndarray:
    """Upstream transport of the subcomponents from their manufacturing factories to the final
    assembly factory of the antenna unit, per cell.

    Parameters
    ----------
    e_au : np.ndarray
        Mass of the electronic subcomponents, shape `(n_band,)`, in kg.
    m_au : np.ndarray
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

    return d_up * (e_au + m_au)


def au_asse_quantities(n_band: int, shared_params: SHAREDparams) -> np.ndarray:
    """Electricity consumption for the final assembly of the antenna unit, per cell.

    Parameters
    ----------
    n_band : int
        Number of frequency bands, in #.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    np.ndarray
        Final assembly of the antenna unit, shape `(n_band,)`, in Wh.
    """

    # Specific technology parameters
    a_elec = shared_params.aElec

    return np.full(n_band, a_elec)


def au_production_quantities(bs_params: BSparams, au_params: AUparams, shared_params: SHAREDparams,
    ref_situation: REFsituation) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Foreground process quantities of the antenna unit production, per band.

    The production of the antenna unit is modeled by four types of foreground processes: the
    production of electronic subcomponents (antenna elements), the production of mechanical
    subcomponents, the upstream transport of all subcomponents, and the final assembly of the
    component. These processes are modeled per cell (i.e., per sector and band). The mechanical
    structure of a traditional antenna unit is first modeled for one sector and then allocated to
    each band, whereas the mechanical structure of an active antenna unit is modeled for its single
    band. Since all sectors share the same configuration, the foreground process quantities for one
    cell are multiplied by the number of sectors, yielding the quantities per band (i.e., summed
    over all sectors). The returned quantities follow the order of `AU_PROCESSES`.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.
    au_params : AUparams
        Antenna unit production parameters.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    e_ae : np.ndarray
        Mass of the antenna elements, shape `(n_band,)`, in kg.
    m_au : np.ndarray
        Mass of the mechanical structure, shape `(n_band,)`, in kg.
    t_au : np.ndarray
        Upstream transport of all subcomponents, shape `(n_band,)`, in kg*km.
    a_au : np.ndarray
        Final assembly of the antenna unit, shape `(n_band,)`, in Wh.
    """

    # Base station configuration
    n_trx = bs_params.NTRX
    n_pol = bs_params.Npol
    g_ant = bs_params.Gant
    with_abf = bs_params.WithABF
    fc = bs_params.Fc
    ru_type = bs_params.RUtype
    n_band = bs_params.Nband
    n_sect = bs_params.Nsect

    # Production of electronic subcomponents
    n_ae = antenna_elements(n_trx, n_pol, g_ant, with_abf, au_params)
    e_ae = au_elec_quantities(fc, n_ae, au_params, ref_situation)

    # Production of mechanical subcomponents
    area_au, n_band_tradi = antenna_area(fc, n_ae, with_abf, ru_type, au_params, ref_situation)
    m_au = au_mech_quantities(area_au, n_band_tradi, ru_type, au_params, ref_situation)

    # Upstream transport of all subcomponents
    t_au = au_tran_quantities(e_ae, m_au, shared_params)

    # Final assembly of the component
    a_au = au_asse_quantities(n_band, shared_params)

    # Quantities per band
    e_ae = n_sect * e_ae
    m_au = n_sect * m_au
    t_au = n_sect * t_au
    a_au = n_sect * a_au

    return e_ae, m_au, t_au, a_au
