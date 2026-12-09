"""Foreground process inventory of the power supply unit production."""

from ...params import BSparams, PSUparams, SHAREDparams, REFsituation

__all__ = ["PSU_PROCESSES", "psu_elec_quantities", "psu_mech_quantities", "psu_tran_quantities",
           "psu_asse_quantities", "psu_production_quantities"]


# Foreground processes in the power supply unit production module
PSU_PROCESSES: tuple[str, ...] = ("e_conv", "e_batt", "m_psu", "t_psu", "a_psu")


def psu_elec_quantities(p_supply: float, t_backup: float, psu_params: PSUparams,
    ref_situation: REFsituation) -> tuple[float, float]:
    """Quantities of electronic subcomponents in the power supply unit.

    The total mass of power converters scales with the maximum power supply of the entire base
    station, increased by a power supply margin. The total mass of backup batteries scales with the
    energy storage required to supply the base station at full load during the backup duration.

    Parameters
    ----------
    p_supply : float
        Maximum power supply for the entire base station, in W.
    t_backup : float
        Full-load backup battery duration, in h.
    psu_params : PSUparams
        Power supply unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    e_conv : float
        Mass of the power converters, in kg.
    e_batt : float
        Mass of the backup batteries, in kg.
    """

    # Specific technology parameters
    p_star = ref_situation.Pstar
    t_star = ref_situation.Tstar
    e_conv_ref = psu_params.eCONVref
    beta_margin = psu_params.betaMargin
    alpha_conv = psu_params.alphaCONV
    e_batt_ref = psu_params.eBATTref
    alpha_batt = psu_params.alphaBATT

    # Power converters
    e_conv = e_conv_ref * (p_supply / p_star * (1.0 + beta_margin)) ** alpha_conv
    # Backup batteries
    e_batt = e_batt_ref * (p_supply / p_star * t_backup / t_star) ** alpha_batt

    return e_conv, e_batt


def psu_mech_quantities(e_conv: float, psu_params: PSUparams, ref_situation: REFsituation) -> float:
    """Quantity of mechanical subcomponents in the power supply unit.

    The total mass of the mechanical structure scales with the mass of power converters only.

    Parameters
    ----------
    e_conv : float
        Mass of the power converters, in kg.
    psu_params : PSUparams
        Power supply unit production parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    float
        Mass of the mechanical structure, in kg.
    """

    # Specific technology parameters
    m_star = ref_situation.Mstar
    m_psu_ref = psu_params.mPSUref
    alpha_psu = psu_params.alphaPSU

    return m_psu_ref * (e_conv / m_star) ** alpha_psu


def psu_tran_quantities(e_psu: float, m_psu: float, shared_params: SHAREDparams) -> float:
    """Upstream transport of the subcomponents from their manufacturing factories to the final
    assembly factory of the power supply unit.

    Parameters
    ----------
    e_psu : float
        Mass of the electronic subcomponents, in kg.
    m_psu : float
        Mass of the mechanical subcomponents, in kg.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    float
        Upstream transport of all subcomponents, in kg*km.
    """

    # Specific technology parameters
    d_up = shared_params.dUpDown

    return d_up * (e_psu + m_psu)


def psu_asse_quantities(shared_params: SHAREDparams) -> float:
    """Electricity consumption for the final assembly of the power supply unit.

    Parameters
    ----------
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    float
        Final assembly of the power supply unit, in Wh.
    """

    # Specific technology parameters
    a_elec = shared_params.aElec

    return a_elec


def psu_production_quantities(p_supply: float, bs_params: BSparams, psu_params: PSUparams,
    shared_params: SHAREDparams, ref_situation: REFsituation) -> tuple[float, float, float, float, float]:
    """Foreground process quantities of the power supply unit production, for the entire base
    station.

    The production of the power supply unit is modeled by four types of foreground processes: the
    production of electronic subcomponents (power converters and backup batteries), the production
    of mechanical subcomponents, the upstream transport of all subcomponents, and the final assembly
    of the component. These processes are modeled once per base station since the power supply unit
    serves all of its cells. The returned foreground process quantities follow the order of
    `PSU_PROCESSES`.

    Parameters
    ----------
    p_supply : float
        Maximum power supply for the entire base station, in W.
    bs_params : BSparams
        Base station parameters.
    psu_params : PSUparams
        Power supply unit production parameters.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    e_conv : float
        Mass of the power converters, in kg.
    e_batt : float
        Mass of the backup batteries, in kg.
    m_psu : float
        Mass of the mechanical structure, in kg.
    t_psu : float
        Upstream transport of all subcomponents, in kg*km.
    a_psu : float
        Final assembly of the power supply unit, in Wh.
    """

    # Base station configuration
    t_backup = bs_params.Tbackup

    # Production of electronic subcomponents
    e_conv, e_batt = psu_elec_quantities(p_supply, t_backup, psu_params, ref_situation)
    e_psu = e_conv + e_batt

    # Production of mechanical subcomponents
    m_psu = psu_mech_quantities(e_conv, psu_params, ref_situation)

    # Upstream transport of all subcomponents
    t_psu = psu_tran_quantities(e_psu, m_psu, shared_params)

    # Final assembly of the component
    a_psu = psu_asse_quantities(shared_params)

    return e_conv, e_batt, m_psu, t_psu, a_psu
