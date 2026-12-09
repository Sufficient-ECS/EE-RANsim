"""Foreground process inventory of the end-of-life stage."""

from ...params import BSparams, SHAREDparams

__all__ = ["EOL_PROCESSES", "eol_asse_quantities", "eol_tran_quantities", "eol_waste_quantities", "end_of_life_quantities"]


# Foreground processes in the end-of-life stage module
EOL_PROCESSES: tuple[str, ...] = ("a_deinst", "t_col", "a_disas", "t_down", "e_waste", "m_waste")


def eol_asse_quantities(n_sect: int, n_band: int, shared_params: SHAREDparams) -> tuple[float, float]:
    """Electricity consumption for the de-installation and the disassembly of the base station.

    The de-installation of the base station mirrors the on-site installation. The disassembly of the
    base station components into electronic and mechanical subcomponents mirrors the final assembly
    of all base station components (i.e., the baseband unit, the radio unit, and the antenna unit of
    each cell, plus the power supply unit of the entire base station).

    Parameters
    ----------
    n_sect : int
        Number of sectors, in #.
    n_band : int
        Number of frequency bands, in #.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    a_deinst : float
        De-installation of the base station, in Wh.
    a_disas : float
        Disassembly of the base station components, in Wh.
    """

    # Specific technology parameters
    a_elec = shared_params.aElec

    # De-installation
    a_deinst = a_elec

    # Disassembly of all components
    n_comp = n_sect * n_band * 3 + 1  # 3 components per cell (BBU, RU, AU) + the PSU
    a_disas = a_elec * n_comp

    return a_deinst, a_disas


def eol_tran_quantities(m_tot: float, d_loc: float, shared_params: SHAREDparams) -> tuple[float, float]:
    """Transport of the base station from its operating site to the waste management facilities.

    The local collection, from the operating site to the warehouse of the mobile network operator,
    mirrors the local distribution and is entirely allocated to the base station. The downstream
    transport of the subcomponents to the waste management facilities is allocated with respect to
    the transported mass, as for the upstream transport.

    Parameters
    ----------
    m_tot : float
        Total transported mass, in kg.
    d_loc : float
        Local distribution distance, in km.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    t_col : float
        Local collection of the base station, in km.
    t_down : float
        Downstream transport of the subcomponents, in kg*km.
    """

    # Specific technology parameters
    d_down = shared_params.dUpDown

    # Local collection
    t_col = d_loc

    # Downstream transport
    t_down = d_down * m_tot

    return t_col, t_down


def eol_waste_quantities(m_elec: float, m_mech: float) -> tuple[float, float]:
    """Waste management of the electronic and mechanical subcomponents of the base station.

    Waste management is proportional to the mass of processed waste.

    Parameters
    ----------
    m_elec : float
        Mass of the electronic subcomponents, in kg.
    m_mech : float
        Mass of the mechanical subcomponents, in kg.

    Returns
    -------
    e_waste : float
        Waste management of the electronic subcomponents, in kg.
    m_waste : float
        Waste management of the mechanical subcomponents, in kg.
    """

    # Electronic subcomponents
    e_waste = m_elec

    # Mechanical subcomponents
    m_waste = m_mech

    return e_waste, m_waste


def end_of_life_quantities(m_elec: float, m_mech: float, bs_params: BSparams,
    shared_params: SHAREDparams) -> tuple[float, float, float, float, float, float]:
    """Foreground process quantities of the end-of-life stage, for the entire base station.

    The end-of-life stage is modeled by three types of foreground processes: the de-installation of
    the base station and the disassembly of its components, the local collection of the base station
    and the downstream transport of its subcomponents, and the waste management of the electronic
    and mechanical subcomponents. The returned quantities follow the order of `EOL_PROCESSES`.

    Parameters
    ----------
    m_elec : float
        Mass of the electronic subcomponents, in kg.
    m_mech : float
        Mass of the mechanical subcomponents, in kg.
    bs_params : BSparams
        Base station parameters.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    a_deinst : float
        De-installation of the base station, in Wh.
    t_col : float
        Local collection of the base station, in km.
    a_disas : float
        Disassembly of the base station components, in Wh.
    t_down : float
        Downstream transport of the subcomponents, in kg*km.
    e_waste : float
        Waste management of the electronic subcomponents, in kg.
    m_waste : float
        Waste management of the mechanical subcomponents, in kg.
    """

    # Base station configuration
    n_sect = bs_params.Nsect
    n_band = bs_params.Nband
    d_loc = bs_params.DistLoc

    # De-installation and disassembly
    a_deinst, a_disas = eol_asse_quantities(n_sect, n_band, shared_params)

    # Local collection and downstream transport
    t_col, t_down = eol_tran_quantities(m_elec + m_mech, d_loc, shared_params)

    # Waste management
    e_waste, m_waste = eol_waste_quantities(m_elec, m_mech)

    return a_deinst, t_col, a_disas, t_down, e_waste, m_waste
