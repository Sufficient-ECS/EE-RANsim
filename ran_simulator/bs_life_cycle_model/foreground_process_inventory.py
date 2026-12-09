"""Foreground process inventory of the base station life cycle."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..params import BSparams, SHAREDparams, TECHparams
from .life_cycle_modules import (
    BBU_PROCESSES, bbu_production_quantities,
    RU_PROCESSES, ru_production_quantities,
    AU_PROCESSES, au_production_quantities,
    CAB_PROCESSES, cab_production_quantities,
    PSU_PROCESSES, psu_production_quantities,
    DIST_PROCESSES, distribution_quantities,
    USE_PROCESSES, use_quantities,
    EOL_PROCESSES, end_of_life_quantities,
)

__all__ = ["LIFE_CYCLE_MODULES", "LIFE_CYCLE_STAGES", "bs_mass", "bs_process_inventory", "labeled_process_inventory"]


# Life-cycle modules in the environmental impact model of the base station
@dataclass(frozen=True)
class _Module:
    """Life-cycle module with foreground process identifiers and whether process quantities are
    given per band or for the entire base station."""
    ids: tuple[str, ...]
    per_band: bool


LIFE_CYCLE_MODULES: dict[str, _Module] = {
    "bbu": _Module(BBU_PROCESSES, per_band=True),
    "ru": _Module(RU_PROCESSES, per_band=True),
    "au": _Module(AU_PROCESSES, per_band=True),
    "cab": _Module(CAB_PROCESSES, per_band=True),
    "psu": _Module(PSU_PROCESSES, per_band=False),
    "dist": _Module(DIST_PROCESSES, per_band=False),
    "use": _Module(USE_PROCESSES, per_band=False),
    "eol": _Module(EOL_PROCESSES, per_band=False),
}


# Life-cycle stages and their respective modules in the environmental impact model of base station
LIFE_CYCLE_STAGES: dict[str, tuple[str, ...]] = {
    "production": ("bbu", "ru", "au", "cab", "psu"),
    "distribution": ("dist",),
    "use": ("use",),
    "end-of-life": ("eol",),
}


def bs_mass(prod_quant: np.ndarray, prod_id: tuple[str, ...], shared_params: SHAREDparams) -> tuple[float, float, float]:
    """Total mass of the base station components and the mass split between the electronic and
    mechanical subcomponents.

    The subcomponent quantities not expressed in kg (i.e., PCBA areas and cable lengths) are
    converted into masses using their respective mass density.

    Parameters
    ----------
    prod_quant : np.ndarray
        Foreground process quantities for the production stage of the base station, shape
        `(n_proc,)`.
    prod_id : tuple of str
        Foreground process identifiers for the production stage of the base station, in the order of
        `prod_quant`.
    shared_params : SHAREDparams
        Foreground process inventory parameters shared across modules.

    Returns
    -------
    m_bs : float
        Mass of the base station, in kg.
    m_elec : float
        Mass of the electronic subcomponents, in kg.
    m_mech : float
        Mass of the mechanical subcomponents, in kg.
    """

    # Specific technology parameters
    rho_pcba = shared_params.rhoPCBA
    rho_opt = shared_params.rhoOPT
    rho_coax = shared_params.rhoCOAX
    rho_pwr = shared_params.rhoPWR

    # Quantities per type of subcomponent
    prod_id = np.asarray(prod_id)
    area_pcba = np.sum(prod_quant[np.isin(prod_id, ("e_link", "e_phy", "e_anci", "e_proc", "e_trx", "e_pa", "e_sup"))])
    length_opt = np.sum(prod_quant[prod_id == "e_opt"])
    length_coax = np.sum(prod_quant[prod_id == "e_coax"])
    length_pwr = np.sum(prod_quant[prod_id == "e_pwr"])
    mass_elec = np.sum(prod_quant[np.isin(prod_id, ("e_ae", "e_conv", "e_batt"))])
    mass_mech = np.sum(prod_quant[np.isin(prod_id, ("m_bbu", "m_ru", "m_au", "m_psu"))])

    # Mass of the electronic subcomponents
    mass_pcba = rho_pcba * area_pcba
    mass_cab = rho_opt * length_opt + rho_coax * length_coax + rho_pwr * length_pwr
    m_elec = mass_pcba + mass_elec + mass_cab

    # Mass of the mechanical subcomponents
    m_mech = mass_mech

    # Mass of the base station
    m_bs = m_elec + m_mech

    return m_bs, m_elec, m_mech


def bs_process_inventory(power_cons: float | np.ndarray, p_supply: float, bs_params: BSparams,
    tech_params: TECHparams) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray]:
    """Foreground process inventory of the base station life cycle, per life-cycle module.

    The foreground process quantities are computed for each module of the base station life-cycle
    model. The power supply unit is sized by the maximum power supply for the entire base station,
    and the distribution and end-of-life quantities scale with the mass of the base station. The
    quantities of the per-band modules have one row per band, while the quantities of the other
    modules have a single row. The returned quantities follow the order of `LIFE_CYCLE_MODULES`.

    Parameters
    ----------
    power_cons : float or np.ndarray
        Actual power consumption of the base station, scalar or array of any shape, in W.
    p_supply : float
        Maximum power supply for the base station, in W.
    bs_params : BSparams
        Base station parameters.
    tech_params : TECHparams
        Technology parameters.

    Returns
    -------
    q_bbu : np.ndarray
        Foreground process quantities of the baseband unit production, shape `(n_band, n_proc)`, in
        the order of `BBU_PROCESSES`.
    q_ru : np.ndarray
        Foreground process quantities of the radio unit production, shape `(n_band, n_proc)`, in
        the order of `RU_PROCESSES`.
    q_au : np.ndarray
        Foreground process quantities of the antenna unit production, shape `(n_band, n_proc)`, in
        the order of `AU_PROCESSES`.
    q_cab : np.ndarray
        Foreground process quantities of the external cable production, shape `(n_band, n_proc)`, in
        the order of `CAB_PROCESSES`.
    q_psu : np.ndarray
        Foreground process quantities of the power supply unit production, shape `(1, n_proc)`, in
        the order of `PSU_PROCESSES`.
    q_dist : np.ndarray
        Foreground process quantities of the distribution stage, shape `(1, n_proc)`, in the order
        of `DIST_PROCESSES`.
    q_use : np.ndarray
        Foreground process quantities of the use stage, shape `(1, n_proc)`, in the order of
        `USE_PROCESSES`.
    q_eol : np.ndarray
        Foreground process quantities of the end-of-life stage, shape `(1, n_proc)`, in the order of
        `EOL_PROCESSES`.
    """

    # Specific technology parameters
    ref_situation = tech_params.ref
    fpi_params = tech_params.fpi
    shared_params = fpi_params.shared

    # Production stage
    q_bbu = np.column_stack(bbu_production_quantities(bs_params, fpi_params.bbu, shared_params, ref_situation))
    q_ru = np.column_stack(ru_production_quantities(bs_params, fpi_params.ru, shared_params, ref_situation))
    q_au = np.column_stack(au_production_quantities(bs_params, fpi_params.au, shared_params, ref_situation))
    q_cab = np.column_stack(cab_production_quantities(bs_params))
    q_psu = np.array(psu_production_quantities(p_supply, bs_params, fpi_params.psu, shared_params, ref_situation))[None, :]

    # Base station masses
    q_prod = np.concatenate([q.sum(axis=0) for q in (q_bbu, q_ru, q_au, q_cab, q_psu)])
    id_prod = BBU_PROCESSES + RU_PROCESSES + AU_PROCESSES + CAB_PROCESSES + PSU_PROCESSES
    m_bs, m_elec, m_mech = bs_mass(q_prod, id_prod, shared_params)

    # Distribution stage
    q_dist = np.array(distribution_quantities(m_bs, bs_params, fpi_params.dist, shared_params))[None, :]

    # Use stage
    q_use = np.array(use_quantities(power_cons, bs_params))[None, :]

    # End-of-life stage
    q_eol = np.array(end_of_life_quantities(m_elec, m_mech, bs_params, shared_params))[None, :]

    return q_bbu, q_ru, q_au, q_cab, q_psu, q_dist, q_use, q_eol


def labeled_process_inventory(fpi: tuple[np.ndarray, ...]) -> dict[str, pd.DataFrame]:
    """Foreground process inventory as labeled tables, per life-cycle module.

    Each labeled table has one row per band (index `band`, starting at 0) or a single row (index
    `band` missing), and one column per foreground process (columns `process`). For instance,
    `frames["ru"]["e_pa"]` selects the quantities of power amplifiers for all bands.

    Parameters
    ----------
    fpi : tuple of np.ndarray
        Foreground process inventory per life-cycle module, in the order of `LIFE_CYCLE_MODULES`,
        each of shape `(n_row, n_proc)`.

    Returns
    -------
    dict of str to pd.DataFrame
        Labeled foreground process inventory, keyed by module name.
    """

    frames = {}
    for (module, processes), quantities in zip(LIFE_CYCLE_MODULES.items(), fpi, strict=True):
        n_row = quantities.shape[0]
        row_idx = pd.Index(np.arange(n_row) if processes.per_band else [pd.NA] * n_row, dtype="Int64", name="band")
        col_idx = pd.Index(processes.ids, name="process")
        frames[module] = pd.DataFrame(quantities, index=row_idx, columns=col_idx)

    return frames
