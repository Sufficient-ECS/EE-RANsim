"""User equipment parameters."""

from dataclasses import dataclass, field, fields

import numpy as np

from ._builder import build_params, attach_attributes, get_default

__all__ = ["UEparamsInput", "UEparams", "build_ue_params", "resolve_ue_params"]


@dataclass(frozen=True, eq=False)
class _UEparamsCommon:
    """Common parameters between UEparamsInput and UEparams."""

    Ncat: int = field(metadata={"description": "Number of categories",
        "default": 1, "scope": "system", "range": (1, np.inf), "integer": True, "unit": "#"})
    CategoryDist: np.ndarray = field(metadata={"description": "Distribution of categories",
        "default": 1.0, "scope": "category", "range": (0, 1), "unit": "/"})
    Height: np.ndarray = field(metadata={"description": "Antenna height",
        "default": 1.5, "scope": "category", "range": (1.5, 13), "unit": "m"})
    IsIndoor: np.ndarray = field(metadata={"description": "Indoor state",
        "default": False, "scope": "category", "set": (False, True), "unit": "n.a."})
    NTRX: np.ndarray = field(metadata={"description": "Number of transceivers",
        "default": 1, "scope": "category_band", "set": (1, 2, 4, 6, 8), "unit": "#"})
    Gant: np.ndarray = field(metadata={"description": "Total antenna gain",
        "default": 0.0, "scope": "category_band", "range": (0, 10), "unit": "dBi"})


@dataclass(frozen=True, eq=False)
class UEparamsInput(_UEparamsCommon):
    """User-provided user equipment configuration."""

attach_attributes(UEparamsInput)


@dataclass(frozen=True, eq=False)
class UEparams(_UEparamsCommon):
    """User equipment configuration."""

attach_attributes(UEparams)


def build_ue_params(params: dict, n_band: int) -> UEparamsInput:
    """Build and verify the user-provided user equipment configuration.

    Parameters
    ----------
    params : dict
        User-provided input parameters.
    n_band : int
        Number of bands (from the NET input), used to size and truncate band-scoped parameters.

    Returns
    -------
    UEparamsInput
        Verified user equipment parameters.

    Raises
    ------
    ValueError
        If `Ncat` is not an integer >= 1, or if `CategoryDist` does not sum to 1 (after padding or
        truncation to `Ncat` values).
    """

    ue_values = dict(params.get("ue", {}))

    # Number of UE categories
    n_cat = np.asarray(ue_values.get("Ncat", get_default(UEparamsInput, "Ncat")))
    if n_cat.ndim != 0 or not np.issubdtype(n_cat.dtype, np.number) or n_cat % 1 != 0 or n_cat < 1:
        raise ValueError(f"Invalid value for 'Ncat': {n_cat} (must be an integer >= 1)")
    n_cat = int(n_cat)
    ue_values["Ncat"] = n_cat

    ue_input = build_params(UEparamsInput, ue_values, n_band=n_band, n_cat=n_cat)

    # Verify the distribution of UE categories
    category_dist = ue_input.CategoryDist
    sum_dist = np.sum(category_dist)
    if not np.isclose(sum_dist, 1):
        raise ValueError(f"Invalid value for 'CategoryDist': {category_dist} "
                         f"(must sum to 1 over the {n_cat} category(ies), got {sum_dist})")

    return ue_input


def resolve_ue_params(ue_input: UEparamsInput, n_band: int) -> UEparams:
    """Resolve user equipment configuration.

    Parameters
    ----------
    ue_input : UEparamsInput
        Verified user equipment input parameters.
    n_band : int
        Number of bands (from the NET input).

    Returns
    -------
    UEparams
        Resolved user equipment parameters.
    """

    # Passthrough parameters
    resolved_values = {f.name: getattr(ue_input, f.name) for f in fields(_UEparamsCommon)}

    return build_params(UEparams, resolved_values, n_band=n_band, n_cat=ue_input.Ncat)
