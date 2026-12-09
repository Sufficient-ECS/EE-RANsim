"""Impact assessment factors for the foreground processes of the base station life cycle."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..params import BSparams
from .foreground_process_inventory import LIFE_CYCLE_MODULES

__all__ = ["read_iaf_table", "bs_impact_factors"]


def read_iaf_table() -> pd.DataFrame:
    """Read and verify the table of impact assessment factors.

    The table is stored in `bs_life_cycle_model/data/iafs.csv`. The rows represent the environmental
    impact categories, described by three non-numeric columns (`category`, `acronym`, `unit`). The
    other columns represent the reference processes in the base station life-cycle model.

    Returns
    -------
    pd.DataFrame
        Table of impact assessment factors, with lowercase column names.

    Raises
    ------
    ValueError
        If column names are duplicated (case-insensitive), or if an impact assessment factor is
        missing or non-numeric.
    """

    # Path to data file
    iaf_path = Path(__file__).resolve().parent / "data" / "iafs.csv"

    # Verify duplicate column names
    col_names = pd.Index(pd.read_csv(iaf_path, header=None, nrows=1).iloc[0]).str.lower()
    duplicates = list(col_names[col_names.duplicated()].unique())
    if duplicates:
        raise ValueError(f"Duplicate column name(s) in the table of impact assessment factors: {duplicates}")

    # Read CSV table
    iaf_table = pd.read_csv(iaf_path, float_precision="round_trip")
    iaf_table.columns = iaf_table.columns.str.lower()

    # Verify missing and non-numeric table values
    values = iaf_table.drop(columns=["category", "acronym", "unit"])
    missing = list(values.columns[values.isna().any()])
    if missing:
        raise ValueError(f"Missing value(s) in the table of impact assessment factors: column(s) {missing}")
    non_numeric = list(values.select_dtypes(exclude="number").columns)
    if non_numeric:
        raise ValueError(f"Non-numeric value(s) in the table of impact assessment factors: column(s) {non_numeric}")

    return iaf_table


def bs_impact_factors(iaf_table: pd.DataFrame, bs_params: BSparams) -> tuple[np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Impact assessment factors for the foreground processes of the base station life cycle model,
    per module.

    Each foreground process of each module and band is matched with a reference process, whose
    column is selected in the table of impact assessment factors according to specific rules. The
    returned impact assessment factors for each module have one row per row of its foreground
    processes, and follow the order of `LIFE_CYCLE_MODULES`.

    Parameters
    ----------
    iaf_table : pd.DataFrame
        Table of impact assessment factors.
    bs_params : BSparams
        Base station parameters.

    Returns
    -------
    iafs_bbu : np.ndarray
        Impact assessment factors for the baseband unit production, shape `(n_band, n_cat, n_proc)`.
    iafs_ru : np.ndarray
        Impact assessment factors for the radio unit production, shape `(n_band, n_cat, n_proc)`.
    iafs_au : np.ndarray
        Impact assessment factors for the antenna unit production, shape `(n_band, n_cat, n_proc)`.
    iafs_cab : np.ndarray
        Impact assessment factors for the external cable production, shape `(n_band, n_cat, n_proc)`.
    iafs_psu : np.ndarray
        Impact assessment factors for the power supply unit production, shape `(1, n_cat, n_proc)`.
    iafs_dist : np.ndarray
        Impact assessment factors for the distribution stage, shape `(1, n_cat, n_proc)`.
    iafs_use : np.ndarray
        Impact assessment factors for the use stage, shape `(1, n_cat, n_proc)`.
    iafs_eol : np.ndarray
        Impact assessment factors for the end-of-life stage, shape `(1, n_cat, n_proc)`.

    Raises
    ------
    KeyError
        If a reference process is missing in the table.
    """

    # Base station configuration variables
    n_band = bs_params.Nband
    ru_type = bs_params.RUtype
    recycling = bs_params.WasteRoute == "recycling"
    elec_source = bs_params.ElecSource

    # Selection of impact assessment factors
    iafs = []
    for module, processes in LIFE_CYCLE_MODULES.items():
        n_row = n_band if processes.per_band else 1
        factors = np.empty((n_row, len(iaf_table), len(processes.ids)))
        for row in range(n_row):
            for k, process in enumerate(processes.ids):
                prefix = process[:2]
                # Mechanical structure of an active antenna unit
                if process == "m_au" and ru_type[row] == "AAU":
                    key = "m_au_aau"
                # Recycling and recycled mix of the mechanical subcomponents
                elif prefix == "m_" and recycling and process != "m_pack":
                    key = process + "_r"
                # Recycling of the electronic subcomponents
                elif process == "e_waste" and recycling:
                    key = "e_waste_r"
                # Transports
                elif prefix == "t_":
                    if process == "t_inter":
                        key = "t_inter"
                    elif process in ("t_loc", "t_col"):
                        key = "t_loc"
                    else:
                        key = "t_up"
                # Electricity consumption of the assembly operations
                elif prefix == "a_":
                    if process in ("a_inst", "a_deinst", "a_disas"):
                        key = "elec_grid"
                    else:
                        key = "a_elec"
                # Electricity consumption of the use stage
                elif process == "elec_cons":
                    if elec_source == "grid":
                        key = "elec_grid"
                    elif elec_source == "diesel":
                        key = "elec_diesel"
                    elif elec_source == "pv":
                        key = "elec_pv"
                    else:
                        key = process
                # Any other foreground process
                else:
                    key = process
                # Missing reference process in the table
                if key not in iaf_table.columns:
                    raise KeyError(f"No impact assessment factors for the foreground process "
                                   f"'{process}' in module '{module}': '{key}' not found")
                factors[row, :, k] = iaf_table[key].to_numpy(dtype=float)
        iafs.append(factors)

    return tuple(iafs)
