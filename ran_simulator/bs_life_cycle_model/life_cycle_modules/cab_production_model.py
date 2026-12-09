"""Foreground process inventory of the external cable production."""

import numpy as np

from ...params import BSparams

__all__ = ["CAB_PROCESSES", "cab_elec_quantities", "cab_production_quantities"]


# Foreground processes in the external cable production module
CAB_PROCESSES: tuple[str, ...] = ("e_opt", "e_coax", "e_pwr")


def cab_elec_quantities(height: float, delta_cab: np.ndarray, n_trx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantities of external cables, per cell.

    The total length of data cables between the baseband unit and the antenna unit corresponds to
    the antenna height. The relative position of the radio unit between the baseband unit and the
    antenna unit splits this length between a single optical fiber, from the baseband unit to the
    radio unit, and one coaxial cable per transceiver, from the radio unit to the antenna unit. The
    power cable feeding the radio unit has the same length as the optical fiber.

    Parameters
    ----------
    height : float
        Base station antenna height, in m.
    delta_cab : np.ndarray
        Relative position of the radio unit between the baseband unit and the antenna unit, shape
        `(n_band,)`.
    n_trx : np.ndarray
        Number of transceivers, shape `(n_band,)`, in #.

    Returns
    -------
    e_opt : np.ndarray
        Length of the optical fibers, shape `(n_band,)`, in m.
    e_coax : np.ndarray
        Length of the coaxial cables, shape `(n_band,)`, in m.
    e_pwr : np.ndarray
        Length of the power cables, shape `(n_band,)`, in m.
    """

    # Optical fiber between the baseband unit and the radio unit
    e_opt = height * delta_cab

    # Coaxial cables between the radio unit and the antenna unit
    e_coax = n_trx * height * (1.0 - delta_cab)

    # Power cables supplying the radio unit from the base station cabinet
    e_pwr = height * delta_cab

    return e_opt, e_coax, e_pwr


def cab_production_quantities(bs_params: BSparams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Foreground process quantities of the external cable production, per band.

    The production of external cables is modeled by the production of electronic subcomponents only
    (optical fibers, coaxial cables, and power cables), since cables are end products installed on
    site that require neither upstream transport nor final assembly in the life cycle model. These
    processes are modeled per cell (i.e., per sector and band). Since all sectors share the same
    configuration, the foreground process quantities for one cell are multiplied by the number of
    sectors, yielding the quantities per band (i.e., summed over all sectors). The returned
    quantities follow the order of `CAB_PROCESSES`.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.

    Returns
    -------
    e_opt : np.ndarray
        Length of the optical fibers, shape `(n_band,)`, in m.
    e_coax : np.ndarray
        Length of the coaxial cables, shape `(n_band,)`, in m.
    e_pwr : np.ndarray
        Length of the power cables, shape `(n_band,)`, in m.
    """

    # Base station configuration
    height = bs_params.Height
    delta_cab = bs_params.DeltaCab
    n_trx = bs_params.NTRX
    n_sect = bs_params.Nsect

    # Production of electronic subcomponents
    e_opt, e_coax, e_pwr = cab_elec_quantities(height, delta_cab, n_trx)

    # Quantities per band
    e_opt = n_sect * e_opt
    e_coax = n_sect * e_coax
    e_pwr = n_sect * e_pwr

    return e_opt, e_coax, e_pwr
