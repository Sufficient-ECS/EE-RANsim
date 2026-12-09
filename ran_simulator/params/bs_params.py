"""Base station parameters."""

from dataclasses import dataclass, field, fields

import numpy as np

from ..utils import deg_to_rad
from ._builder import build_params, attach_attributes

__all__ = ["BSparamsInput", "BSparams", "build_bs_params", "resolve_bs_params"]


@dataclass(frozen=True, eq=False)
class _BSparamsCommon:
    """Common parameters between BSparamsInput and BSparams."""

    Height: float = field(metadata={"description": "Antenna height",
        "default": 25.0, "scope": "system", "range": (10, 50), "unit": "m"})
    Nsect: int = field(metadata={"description": "Number of sectors",
        "default": 3, "scope": "system", "set": (1, 3, 4), "unit": "#"})
    Nop: int = field(metadata={"description": "Number of operators",
        "default": 1, "scope": "system", "range": (1, 4), "integer": True, "unit": "#"})
    Fc: np.ndarray = field(metadata={"description": "Carrier frequency",
        "default": 0.8, "scope": "band", "range": (0.5, 6), "unit": "GHz"})
    BW: np.ndarray = field(metadata={"description": "Bandwidth",
        "default": 10.0, "scope": "band", "range": (1, 100), "unit": "MHz"})
    NlayerMax: np.ndarray = field(metadata={"description": "Maximum number of spatial data layers",
        "default": 2, "scope": "band", "set": (1, 2, 4, 8), "unit": "#"})
    Scheduling: np.ndarray = field(metadata={"description": "Scheduling strategy",
        "default": "Uniform", "scope": "band", "set": ("Uniform", "Proportional", "Inverse", "Best"), "unit": "n.a."})
    RUtype: np.ndarray = field(metadata={"description": "Radio unit type",
        "default": "RRU", "scope": "band", "set": ("RFU", "RRU", "AAU"), "unit": "n.a."})
    WithABF: np.ndarray = field(metadata={"description": "Adaptive beamforming capability",
        "default": False, "scope": "band", "set": (False, True), "unit": "n.a."})
    NTRX: np.ndarray = field(metadata={"description": "Number of transceivers",
        "default": 2, "scope": "band", "set": (1, 2, 4, 8, 16, 32, 64), "unit": "#"})
    Npol: np.ndarray = field(metadata={"description": "Number of antenna polarizations",
        "default": 2, "scope": "band", "range": (1, 2), "integer": True, "unit": "#"})
    PTXperPA: np.ndarray = field(metadata={"description": "Maximum transmit power per power amplifier",
        "default": 40.0, "scope": "band", "range": (1, 80), "unit": "W"})
    SigBoost: np.ndarray = field(metadata={"description": "Reference signal boost",
        "default": 3.0, "scope": "band", "range": (0, 6), "unit": "dB"})
    PAarchi: np.ndarray = field(metadata={"description": "Power amplifier architecture",
        "default": "Doherty", "scope": "band", "set": ("Class-A", "Class-AB", "Class-B", "Doherty", "ET", "APT", "custom"), "unit": "n.a."})
    EtaPAsat: np.ndarray = field(metadata={"description": "Drain efficiency of the power amplifier at saturation",
        "default": 0.60, "scope": "band", "range": (0.1, 1), "unit": "/"})
    Gant: np.ndarray = field(metadata={"description": "Maximum total antenna gain",
        "default": 16.0, "scope": "band", "range": (0, 25), "unit": "dBi"})
    PSSfixed: str = field(metadata={"description": "Fixed power saving strategy",
        "default": "no", "scope": "system", "set": ("no", "deep", "band", "band+deep", "layer", "layer+deep"), "unit": "n.a."})
    PSSdynamic: str = field(metadata={"description": "Dynamic power saving strategy",
        "default": "no", "scope": "system", "set": ("no", "deep", "band", "band+deep", "layer", "layer+deep"), "unit": "n.a."})
    PSSfixedThreshold: np.ndarray = field(metadata={"description": "Thresholds of fixed power saving strategy",
        "default": 0.3, "scope": "free", "range": (0, 1), "unit": "/"})
    PSSdynamicThreshold: np.ndarray = field(metadata={"description": "Thresholds of dynamic power saving strategy",
        "default": 0.3, "scope": "free", "range": (0, 1), "unit": "/"})
    DistInter: float = field(metadata={"description": "International distribution distance",
        "default": 20e3, "scope": "system", "range": (0, 40e3), "unit": "km"})
    DistLoc: float = field(metadata={"description": "Local distribution distance",
        "default": 500.0, "scope": "system", "range": (0, 1e3), "unit": "km"})
    ElecSource: str = field(metadata={"description": "Electricity supply source",
        "default": "grid", "scope": "system", "set": ("grid", "diesel", "pv"), "unit": "n.a."})
    Tbackup: float = field(metadata={"description": "Full-load backup battery duration",
        "default": 0.25, "scope": "system", "range": (0, 3), "unit": "h"})
    Lifetime: float = field(metadata={"description": "Lifetime",
        "default": 10.0, "scope": "system", "range": (0, 20), "unit": "years"})
    WasteRoute: str = field(metadata={"description": "Waste management route",
        "default": "disposal", "scope": "system", "set": ("disposal", "recycling"), "unit": "n.a."})


@dataclass(frozen=True, eq=False)
class BSparamsInput(_BSparamsCommon):
    """User-provided base station configuration."""

    Protocol: np.ndarray = field(metadata={"description": "Communication protocol",
        "default": "LTE", "scope": "band", "set": ("LTE", "NR", "customLTE", "customNR", "custom"), "unit": "n.a."})
    Duplex: np.ndarray = field(metadata={"description": "Duplex scheme",
        "default": "FDD", "scope": "band", "set": ("FDD", "TDD"), "unit": "n.a."})
    HPBWhoriz: np.ndarray = field(metadata={"description": "Horizontal half-power beamwidth",
        "default": 65.0, "scope": "band", "range": (30, 360), "unit": "deg"})
    HPBWvert: np.ndarray = field(metadata={"description": "Vertical half-power beamwidth",
        "default": 10.0, "scope": "band", "range": (1, 90), "unit": "deg"})

attach_attributes(BSparamsInput)


@dataclass(frozen=True, eq=False)
class BSparams(_BSparamsCommon):
    """Base station configuration."""

    Area: float = field(metadata={"description": "Theoretical covered area",
        "scope": "system", "range": (1e-4, 1e2), "unit": "km^2", "derived": "`BSdensity` (NET domain)"})
    Nband: int = field(metadata={"description": "Number of frequency bands",
        "scope": "system", "range": (1, 7), "integer": True, "unit": "#", "derived": "`Nband` (NET domain)"})
    TauDL: np.ndarray = field(metadata={"description": "Downlink time ratio",
        "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Duplex`: 1 (FDD) or 0.75 (TDD)", "overridable": True})
    TauUL: np.ndarray = field(metadata={"description": "Uplink time ratio",
        "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Duplex`: 1 (FDD) or 0.25 (TDD)", "overridable": True})
    HPBWhoriz: np.ndarray = field(metadata={"description": "Horizontal half-power beamwidth",
        "scope": "band", "range": (float(deg_to_rad(30.0)), float(deg_to_rad(360.0))), "unit": "rad", "derived": "`HPBWhoriz` in degrees"})
    HPBWvert: np.ndarray = field(metadata={"description": "Vertical half-power beamwidth",
        "scope": "band", "range": (float(deg_to_rad(1.0)), float(deg_to_rad(90.0))), "unit": "rad", "derived": "`HPBWvert` in degrees"})
    Tilt: np.ndarray = field(metadata={"description": "Downtilt",
        "scope": "band", "range": (0.0, float(deg_to_rad(90.0))), "unit": "rad", "derived": "`HPBWvert`, `Height`, and `Area`: vertical antenna pattern edge points to the cell edge, overridden in degrees", "overridable": True})
    CellType: str = field(metadata={"description": "Cell type",
        "scope": "system", "set": ("micro", "macro"), "unit": "n.a.", "derived": "`NTRX`*`PTXperPA` on the coverage band: `micro` (<40 W), `macro` otherwise", "overridable": True})
    DeltaCab: np.ndarray = field(metadata={"description": "Relative position of radio units between baseband unit and antenna units",
        "scope": "band", "range": (0, 1), "unit": "/", "derived": "`RUtype`: 0 (RFU), 0.8 (RRU), or 1 (AAU)", "overridable": True})
    Nband_act: int = field(metadata={"description": "Number of active frequency bands",
        "scope": "system", "unit": "#", "derived": "`Nband` (all bands active)", "overridable": True})
    NlayerMax_act: np.ndarray = field(metadata={"description": "Maximum number of active spatial data layers",
        "scope": "band", "unit": "#", "derived": "`NlayerMax` for active bands, 0 otherwise", "overridable": True})
    NTRX_act: np.ndarray = field(metadata={"description": "Number of active transceivers",
        "scope": "band", "unit": "#", "derived": "`NTRX` for active bands, 0 otherwise", "overridable": True})
    PTXperPA_full: np.ndarray = field(metadata={"description": "Full-load transmit power per power amplifier",
        "scope": "band", "unit": "W", "derived": "`PTXperPA` for active bands, 0 otherwise", "overridable": True})

attach_attributes(BSparams)


def build_bs_params(params: dict, n_band: int) -> BSparamsInput:
    """Build and verify the user-provided base station configuration.

    Parameters
    ----------
    params : dict
        User-provided input parameters.
    n_band : int
        Number of bands (from the NET input), used to size and truncate
        band-scoped parameters.

    Returns
    -------
    BSparamsInput
        Verified base station parameters.

    Raises
    ------
    ValueError
        If `NTRX` is not a multiple of `Npol` or is lower than `NlayerMax`, or if `NlayerMax` is
        lower than `Npol`.
    """

    bs_values = dict(params.get("bs", {}))
    bs_values.pop("override", None)
    bs_input = build_params(BSparamsInput, bs_values, n_band=n_band)

    # Verify consistency of NTRX, NlayerMax, and Npol
    if np.any(bs_input.NTRX % bs_input.Npol != 0):
        raise ValueError(f"Invalid value for 'NTRX': {bs_input.NTRX} "
                         f"(must be a multiple of 'Npol': {bs_input.Npol})")
    if np.any(bs_input.NTRX < bs_input.NlayerMax):
        raise ValueError(f"Invalid value for 'NTRX': {bs_input.NTRX} "
                         f"(must be >= 'NlayerMax': {bs_input.NlayerMax})")
    if np.any(bs_input.NlayerMax < bs_input.Npol):
        raise ValueError(f"Invalid value for 'NlayerMax': {bs_input.NlayerMax} "
                         f"(must be >= 'Npol': {bs_input.Npol})")

    return bs_input


def resolve_bs_params(bs_input: BSparamsInput, n_band: int, bs_density: float,
    overrides: dict | None = None) -> BSparams:
    """Resolve base station configuration.

    Derive `Area` from base station density, DL/UL duty cycles (`TauDL`/`TauUL`) from duplex scheme,
    convert `HPBWhoriz` and `HPBWvert` from degrees to radians, derive the downtilt from the network
    geometry, derive the cell type from the maximum transmit power of the coverage band, derive
    `DeltaCab` from radio unit type, and set PSS-related parameters (`Nband_act`, `NlayerMax_act`,
    `NTRX_act`, `PTXperPA_full`). The derived values of the overridable fields can be overridden by
    user-provided values.

    Parameters
    ----------
    bs_input : BSparamsInput
        Verified base station input parameters.
    n_band : int
        Number of bands (from the NET input).
    bs_density : float
        BS density (from the NET input), used to derive `Area`.
    overrides : dict, optional
        User-provided values that override the derived ones.

    Returns
    -------
    BSparams
        Resolved base station parameters.

    Raises
    ------
    ValueError
        If an override is not an overridable field, if `TauDL` or `TauUL` is not 1 for an FDD band,
        if `TauDL + TauUL > 1` for a TDD band, if `Nband_act` is not an integer in `[0, Nband]`, if
        `NlayerMax_act` or `NTRX_act` is not an integer, if `NlayerMax_act` is lower than `Npol` on
        an active band, if the overridden active configuration exceeds the fully-active
        configuration or is inconsistent.
    """

    # Initialize and verify user-provided overrides
    overrides = overrides or {}
    overridable = [f.name for f in fields(BSparams) if f.metadata.get("overridable", False)]
    for name in overrides:
        if name not in overridable:
            raise ValueError(f"Invalid override: '{name}' cannot be overridden")

    # Passthrough parameters
    resolved_values = {f.name: getattr(bs_input, f.name) for f in fields(_BSparamsCommon)}

    # Set number of bands
    resolved_values["Nband"] = n_band

    # Compute BS area
    resolved_values["Area"] = 1.0 / bs_density

    # Set DL/UL duty cycles
    tau_dl = np.empty(n_band)
    tau_ul = np.empty(n_band)
    tau_dl_override = np.atleast_1d(overrides.get("TauDL", []))
    tau_ul_override = np.atleast_1d(overrides.get("TauUL", []))
    for i, mode in enumerate(bs_input.Duplex):
        if mode == "FDD":
            tau_dl[i], tau_ul[i] = 1.0, 1.0
            if (i < len(tau_dl_override) and tau_dl_override[i] != 1.0) or (i < len(tau_ul_override) and tau_ul_override[i] != 1.0):
                raise ValueError(f"Invalid override for 'TauDL' or 'TauUL' in band {i} "
                                 f"(both must be 1 for an FDD band)")
        elif mode == "TDD":
            tau_dl[i] = tau_dl_override[i] if i < len(tau_dl_override) else 0.75
            tau_ul[i] = tau_ul_override[i] if i < len(tau_ul_override) else 0.25
            if not np.isclose(tau_dl[i] + tau_ul[i], 1):
                raise ValueError(f"Invalid override for 'TauDL' or 'TauUL' in band {i}: "
                                 f"{tau_dl[i]} + {tau_ul[i]} = {tau_dl[i] + tau_ul[i]} "
                                 f"(the sum must be 1 for a TDD band)")
    resolved_values["TauDL"] = tau_dl
    resolved_values["TauUL"] = tau_ul

    # Convert HPBWhoriz
    resolved_values["HPBWhoriz"] = deg_to_rad(bs_input.HPBWhoriz)

    # Convert HPBWvert
    resolved_values["HPBWvert"] = deg_to_rad(bs_input.HPBWvert)

    # Set Tilt
    area = resolved_values["Area"]
    hpbw_vert = resolved_values["HPBWvert"]
    edge_elevation = np.arctan(bs_input.Height / (1e3 * np.sqrt(area / np.pi)))
    tilt = edge_elevation + hpbw_vert / 2
    if "Tilt" in overrides:
        value = deg_to_rad(np.atleast_1d(overrides["Tilt"]))[:n_band]
        tilt[:len(value)] = value
    resolved_values["Tilt"] = tilt

    # Set cell type
    cell_type = "micro" if bs_input.NTRX[0] * bs_input.PTXperPA[0] < 40 else "macro"
    resolved_values["CellType"] = overrides.get("CellType", cell_type)

    # Set DeltaCab
    delta_cab = np.empty(n_band)
    for i, ru in enumerate(bs_input.RUtype):
        if ru == "RFU":
            delta_cab[i] = 0.0
        elif ru == "RRU":
            delta_cab[i] = 0.8
        elif ru == "AAU":
            delta_cab[i] = 1.0
    if "DeltaCab" in overrides:
        value = np.atleast_1d(overrides["DeltaCab"])[:n_band]
        delta_cab[:len(value)] = value
    resolved_values["DeltaCab"] = delta_cab

    # Set PSS-related parameters
    n_band_act = overrides.get("Nband_act", n_band)
    if n_band_act % 1 != 0 or not 0 <= n_band_act <= n_band:
        raise ValueError(f"Invalid override for 'Nband_act': {n_band_act} "
                         f"(must be an integer in [0, {n_band}])")
    n_band_act = int(n_band_act)

    is_act = np.arange(n_band) < n_band_act
    n_layer_max_act = bs_input.NlayerMax * is_act.astype(float)
    n_trx_act = bs_input.NTRX * is_act.astype(float)
    ptx_full = bs_input.PTXperPA * is_act.astype(float)
    for name, values in (("NlayerMax_act", n_layer_max_act), ("NTRX_act", n_trx_act), ("PTXperPA_full", ptx_full)):
        if name in overrides:
            value = np.atleast_1d(overrides[name])[:n_band]
            values[:len(value)] = value

    is_valid_act = ((n_layer_max_act % 1 == 0) & (n_trx_act % np.maximum(n_layer_max_act, 1) == 0)
                    & (bs_input.Npol <= n_layer_max_act) & (n_layer_max_act <= bs_input.NlayerMax)
                    & (n_layer_max_act <= n_trx_act) & (n_trx_act <= bs_input.NTRX)
                    & (0 < ptx_full) & (ptx_full <= bs_input.PTXperPA))
    is_valid_inact = (n_layer_max_act == 0) & (n_trx_act == 0) & (ptx_full == 0)
    if not np.all(np.where(is_act, is_valid_act, is_valid_inact)):
        raise ValueError(f"Invalid active configuration for 'Nband_act' = {n_band_act}: "
                         f"NlayerMax_act = {n_layer_max_act}, NTRX_act = {n_trx_act}, "
                         f"PTXperPA_full = {ptx_full} "
                         f"(active bands: Npol <= NlayerMax_act <= NTRX_act, "
                         f"NTRX_act a multiple of NlayerMax_act, NlayerMax_act <= NlayerMax, "
                         f"NTRX_act <= NTRX, and 0 < PTXperPA_full <= PTXperPA; "
                         f"inactive bands: all 0)")

    resolved_values["Nband_act"] = n_band_act
    resolved_values["NlayerMax_act"] = n_layer_max_act
    resolved_values["NTRX_act"] = n_trx_act
    resolved_values["PTXperPA_full"] = ptx_full

    return build_params(BSparams, resolved_values, n_band=n_band)
