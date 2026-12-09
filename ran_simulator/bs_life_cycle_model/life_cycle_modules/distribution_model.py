"""Foreground process inventory of the distribution stage."""

from ...params import BSparams, DISTparams, SHAREDparams

__all__ = ["DIST_PROCESSES", "dist_pack_quantities", "dist_tran_quantities", "dist_inst_quantities", "distribution_quantities"]


# Foreground processes in the distribution stage module
DIST_PROCESSES: tuple[str, ...] = ("m_pack", "t_inter", "t_loc", "a_inst")


def dist_pack_quantities(m_bs: float, dist_params: DISTparams) -> float:
    """Quantity of packaging for the distribution of the base station.

    The packaging mass scales with the total mass of the base station.

    Parameters
    ----------
    m_bs : float
        Mass of the base station, in kg.
    dist_params : DISTparams
        Distribution stage parameters.

    Returns
    -------
    float
        Mass of the packaging, in kg.
    """

    # Specific technology parameters
    beta_pack = dist_params.betaPack

    return beta_pack * m_bs


def dist_tran_quantities(m_tot: float, d_inter: float, d_loc: float) -> tuple[float, float]:
    """Transport of the base station from the final assembly factory to its operating site.

    The international transport, from the final assembly factory to the warehouse of the mobile
    network operator, is allocated with respect to the transported mass, including the packaging.
    The local transport, from the warehouse to the operating site, is entirely allocated to the base
    station, as the round trip is dedicated to its installation.

    Parameters
    ----------
    m_tot : float
        Total transported mass, in kg.
    d_inter : float
        International distribution distance, in km.
    d_loc : float
        Local distribution distance, in km.

    Returns
    -------
    t_inter : float
        International transport of the base station, in kg*km.
    t_loc : float
        Local transport of the base station, in km.
    """

    # International transport
    t_inter = d_inter * m_tot

    # Local transport
    t_loc = d_loc

    return t_inter, t_loc


def dist_inst_quantities(shared_params: SHAREDparams) -> float:
    """Electricity consumption for the on-site installation of the base station.

    Parameters
    ----------
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    float
        On-site installation of the base station, in Wh.
    """

    # Specific technology parameters
    a_elec = shared_params.aElec

    return a_elec


def distribution_quantities(m_bs: float, bs_params: BSparams, dist_params: DISTparams,
    shared_params: SHAREDparams) -> tuple[float, float, float, float]:
    """Foreground process quantities of the distribution stage, for the entire base station.

    The distribution stage is modeled by three types of foreground processes: the production and
    disposal of the packaging, the international and local distribution of the base station
    components, and the on-site installation of the base station. The returned quantities follow the
    order of `DIST_PROCESSES`.

    Parameters
    ----------
    m_bs : float
        Mass of the base station, in kg.
    bs_params : BSparams
        Base station parameters.
    dist_params : DISTparams
        Distribution stage parameters.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    m_pack : float
        Mass of the packaging, in kg.
    t_inter : float
        International distribution of the base station, in kg*km.
    t_loc : float
        Local distribution of the base station, in km.
    a_inst : float
        On-site installation of the base station, in Wh.
    """

    # Base station configuration
    d_inter = bs_params.DistInter
    d_loc = bs_params.DistLoc

    # Production and disposal of the packaging
    m_pack = dist_pack_quantities(m_bs, dist_params)
    m_tot = m_bs + m_pack

    # International and local distribution
    t_inter, t_loc = dist_tran_quantities(m_tot, d_inter, d_loc)

    # On-site installation
    a_inst = dist_inst_quantities(shared_params)

    return m_pack, t_inter, t_loc, a_inst
