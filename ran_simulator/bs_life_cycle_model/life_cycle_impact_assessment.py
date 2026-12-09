"""Life-cycle impact assessment of the base station."""

import numpy as np
import pandas as pd

from .foreground_process_inventory import LIFE_CYCLE_MODULES, LIFE_CYCLE_STAGES

__all__ = ["bs_impact_assessment", "labeled_total_impacts", "labeled_stage_impacts", "labeled_process_impacts"]


def bs_impact_assessment(fpi: tuple[np.ndarray, ...], iafs: tuple[np.ndarray, ...]
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Life-cycle environmental impacts of the base station, total, per life-cycle stage, and per
    foreground process.

    The impacts of each foreground process are the product of its quantity with its impact
    assessment factors. The impacts per life-cycle stage are the sum of the impacts of all
    foreground processes of all modules in that stage. The total impacts are the sum over all
    life-cycle stages.

    Parameters
    ----------
    fpi : tuple of np.ndarray
        Foreground process quantities per module, in the order of `LIFE_CYCLE_MODULES`, each of
        shape `(n_row, n_proc)`.
    iafs : tuple of np.ndarray
        Impact assessment factors per module, in the order of `LIFE_CYCLE_MODULES`, each of shape
        `(n_row, n_cat, n_proc)`.

    Returns
    -------
    impacts_tot : np.ndarray
        Total life-cycle environmental impacts, shape `(n_cat,)`, in impact category unit.
    impacts_per_stage : np.ndarray
        Total environmental impacts per life-cycle stage, shape `(n_cat, n_stage)`, in the order of
        `LIFE_CYCLE_STAGES`, in impact category unit.
    impacts_per_process : tuple of np.ndarray
        Environmental impacts per foreground process and module, in the order of
        `LIFE_CYCLE_MODULES`, each of shape `(n_row, n_cat, n_proc)`, in impact category unit.
    """

    # Impacts per foreground process
    impacts_per_process = tuple(f * q[:, None, :] for f, q in zip(iafs, fpi, strict=True))
    impacts = dict(zip(LIFE_CYCLE_MODULES, impacts_per_process, strict=True))

    # Impacts per life-cycle stage
    n_cat = impacts_per_process[0].shape[1]
    impacts_per_stage = np.zeros((n_cat, len(LIFE_CYCLE_STAGES)))
    for j, modules in enumerate(LIFE_CYCLE_STAGES.values()):
        for module in modules:
            for impacts_per_module in impacts[module]:
                impacts_per_stage[:, j] += impacts_per_module.sum(axis=1)

    # Total impacts
    impacts_tot = impacts_per_stage.sum(axis=1)

    return impacts_tot, impacts_per_stage, impacts_per_process


def labeled_total_impacts(impacts_tot: np.ndarray, categories: pd.DataFrame) -> pd.DataFrame:
    """Life-cycle environmental impacts as a labeled table, total.

    The labeled table has one row per impact category, indexed by `(acronym, category, unit)`, and a
    single column. For instance, `frame.loc["CC"]` selects the total impacts on the category of
    acronym `CC`.

    Parameters
    ----------
    impacts_tot : np.ndarray
        Total life-cycle environmental impacts, shape `(n_cat,)`, in impact category unit.
    categories : pd.DataFrame
        Environmental impact categories, one row per category, with columns `acronym`, `category`,
        and `unit`.

    Returns
    -------
    pd.DataFrame
        Labeled total life-cycle environmental impacts, shape `(n_cat, 1)`, in impact category unit.
    """

    row_idx = pd.MultiIndex.from_frame(categories[["acronym", "category", "unit"]])
    frame = pd.DataFrame({"total": impacts_tot}, index=row_idx)

    return frame


def labeled_stage_impacts(impacts_per_stage: np.ndarray, categories: pd.DataFrame) -> pd.DataFrame:
    """Life-cycle environmental impacts as a labeled table, per life-cycle stage.

    The labeled table has one row per impact category, indexed by `(acronym, category, unit)`, and
    one column per life-cycle stage. For instance, `frame.loc["CC"]` selects the impacts of all
    life-cycle stages on the `CC` category, and `frame["use"]` the impacts of the use stage on all
    categories.

    Parameters
    ----------
    impacts_per_stage : np.ndarray
        Total environmental impacts per life-cycle stage, shape `(n_cat, n_stage)`, in the order of
        `LIFE_CYCLE_STAGES`, in impact category unit.
    categories : pd.DataFrame
        Environmental impact categories, one row per category, with columns `acronym`, `category`,
        and `unit`.

    Returns
    -------
    pd.DataFrame
        Labeled total environmental impacts per life-cycle stage, shape `(n_cat, n_stage)`, in
        impact category unit.
    """

    row_idx = pd.MultiIndex.from_frame(categories[["acronym", "category", "unit"]])
    col_idx = pd.Index(list(LIFE_CYCLE_STAGES), name="stage")
    frame = pd.DataFrame(impacts_per_stage, index=row_idx, columns=col_idx)

    return frame


def labeled_process_impacts(impacts_per_process: tuple[np.ndarray, ...], categories: pd.DataFrame) -> pd.DataFrame:
    """Life-cycle environmental impacts per foreground process, as a labeled table.

    The labeled table has one row per impact category, indexed by `(acronym, category, unit)`, and
    one column per foreground process and band, labeled by `(process, module, band, stage)`. The
    impacts can be filtered along any level, and aggregated along any column level through the
    transposed table, e.g.:

    - `frame.T.groupby(level="stage", sort=False).sum().T` for the impacts per life-cycle stage;
    - `frame.T.groupby(level="module", sort=False).sum().T` for the impacts per module;
    - `frame.xs("ru", level="module", axis=1)` for the impacts of the radio unit production only;
    - `frame["e_pa"]` for the impacts of the power amplifiers for all bands.

    Note that `band` is missing for the modules modeled for the entire base station, so that
    grouping by band requires `dropna=False` to keep them.

    Parameters
    ----------
    impacts_per_process : tuple of np.ndarray
        Environmental impacts per foreground process and module, in the order of
        `LIFE_CYCLE_MODULES`, each of shape `(n_row, n_cat, n_proc)`.
    categories : pd.DataFrame
        Environmental impact categories, one row per category, with columns `acronym`, `category`,
        and `unit`.

    Returns
    -------
    pd.DataFrame
        Labeled environmental impacts per foreground process, shape `(n_cat, n_cols)`, in impact
        category unit.
    """

    blocks = []
    module_stage = {module: stage for stage, modules in LIFE_CYCLE_STAGES.items() for module in modules}
    row_idx = pd.MultiIndex.from_frame(categories[["acronym", "category", "unit"]])
    for (module, processes), impacts in zip(LIFE_CYCLE_MODULES.items(), impacts_per_process, strict=True):
        n_row, n_cat, n_proc = impacts.shape
        bands = pd.array(np.arange(n_row) if processes.per_band else [pd.NA] * n_row, dtype="Int64")
        col_idx = pd.MultiIndex.from_product([processes.ids, [module], bands, [module_stage[module]]],
                                             names=["process", "module", "band", "stage"])
        values = impacts.transpose(1, 2, 0).reshape(n_cat, n_proc * n_row)
        blocks.append(pd.DataFrame(values, index=row_idx, columns=col_idx))
    frame = pd.concat(blocks, axis=1)

    return frame
