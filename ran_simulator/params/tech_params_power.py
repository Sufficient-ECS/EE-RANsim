"""Technology parameters: power consumption model.

The power model parameters are split into:
- `dbb`: digital baseband.
- `afe`: analog front end.
- `pas`: power amplification stage.
- `acs`: active cooling system.
- `ups`: uninterruptible power supply.
"""

from dataclasses import dataclass, fields

import numpy as np

from ._builder import verify_keys, build_params, fill_custom_band, make_group_params, resolve_group_params

__all__ = ["DBBparams", "AFEparams", "PASparams", "ACSparams", "UPSparams", "POWERparamsDefault",
           "POWERparams", "build_power_params", "resolve_power_params"]


# ---------------- POWER.DBBparams ----------------

_DBBparamsCommon, _DBBparamsDefault, DBBparams = make_group_params(
    "DBBparams", "digital baseband", common_fields={
        "PLINKref": {"description": "Reference power consumption of the data link layer processor",
            "default": 90.0, "scope": 'system', "range": (0, np.inf), "unit": 'W'},
        "alphaLINK": {"description": "Scaling exponent for the power consumption of the data link layer processor",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "PPHYref": {"description": "Reference power consumption of the physical layer processor",
            "default": 0.07, "scope": 'system', "range": (0, np.inf), "unit": 'W'},
        "alphaPHY": {"description": "Scaling exponent for the power consumption of the physical layer processor",
            "default": 1.0, "scope": 'system', "range": (0, 1), "unit": '/'},
        "deltaPHYidle": {"description": "Power consumption fraction for the idle mode of the physical layer processor",
            "default": 0.75, "scope": 'system', "range": (0, 1), "unit": '/'},
        "deltaPHYsleep": {"description": "Power consumption fraction for the sleep mode of the physical layer processor",
            "default": 0.75, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- POWER.AFEparams ----------------

_AFEparamsCommon, _AFEparamsDefault, AFEparams = make_group_params(
    "AFEparams", "analog front end", common_fields={
        "PPROCrefTradi": {"description": "Reference power consumption of the front end processor in a traditional radio unit",
            "default": 22.0, "scope": 'system', "range": (0, np.inf), "unit": 'W'},
        "PPROCrefAAU": {"description": "Reference power consumption of the front end processor in an active antenna unit",
            "default": 17.0, "scope": 'system', "range": (0, np.inf), "unit": 'W'},
        "alphaPROCb": {"description": "Scaling exponent for the power consumption of the front end processor with respect to bandwidth",
            "default": 0.0, "scope": 'system', "range": (0, 1), "unit": '/'},
        "alphaPROCp": {"description": "Scaling exponent for the power consumption of the front end processor with respect to cell transmit power",
            "default": 0.25, "scope": 'system', "range": (0, 1), "unit": '/'},
        "deltaPROCsleep": {"description": "Power consumption fraction for the sleep mode of the front end processor",
            "default": 0.75, "scope": 'system', "range": (0, 1), "unit": '/'},
        "PTRXrefTradi": {"description": "Reference power consumption of the transceiver chain in a traditional radio unit",
            "default": 0.18, "scope": 'system', "range": (0, np.inf), "unit": 'W'},
        "PTRXrefAAU": {"description": "Reference power consumption of the transceiver chain in an active antenna unit",
            "default": 0.18, "scope": 'system', "range": (0, np.inf), "unit": 'W'},
        "alphaTRXb": {"description": "Scaling exponent for the power consumption of the transceiver chain with respect to bandwidth",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "alphaTRXp": {"description": "Scaling exponent for the power consumption of the transceiver chain with respect to maximum transmit power per power amplifier",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "deltaTRXidle": {"description": "Power consumption fraction for the idle mode of the transceiver chain",
            "default": 1.0, "scope": 'system', "range": (0, 1), "unit": '/'},
        "deltaTRXsleep": {"description": "Power consumption fraction for the sleep mode of the transceiver chain",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- POWER.PASparams ----------------

_PASparamsCommon, _PASparamsDefault, PASparams = make_group_params(
    "PASparams", "power amplification stage", common_fields={
        "deltaPAdtx": {"description": "Power consumption fraction for the discontinuous transmission mode of the power amplifier",
            "default": 1.0, "scope": "system", "range": (0, 1), "unit": "/"},
        "deltaPAidle": {"description": "Power consumption fraction for the idle mode of the power amplifier",
            "default": 0.25, "scope": "system", "range": (0, 1), "unit": "/"},
        "deltaPAsleep": {"description": "Power consumption fraction for the sleep mode of the power amplifier",
            "default": 0.0, "scope": "system", "range": (0, 1), "unit": "/"}},
    extra_fields={
        "etaPAmax": {"description": "Drain efficiency at the maximum output power of the power amplifier",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`EtaPAsat` and `PAarchi` (BS domain) and `PAPRmax` (TECH domain), or custom"},
        "xiPA": {"description": "Normalized static power consumption of the power amplifier",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`PAarchi` (BS domain) and `PAPRmax` (TECH domain), or custom"},
        "nPA": {"description": "Scaling exponent for the dynamic power consumption of the power amplifier",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`PAarchi` (BS domain), or custom"}},
    module=__name__)


def _resolve_pas_params(pas_default: _PASparamsDefault, n_band: int, pa_archi: np.ndarray,
    overrides: dict | None = None, custom_pa_archi: dict | None = None) -> PASparams:
    """Resolve the power amplification stage parameters.

    Parameters
    ----------
    pas_default : _PASparamsDefault
        Default power amplification stage parameters.
    n_band : int
        Number of bands (from the NET input).
    pa_archi : np.ndarray
        Per-band power amplifier architecture (from the BS input).
    overrides : dict, optional
        User-provided values that override the default ones.
    custom_pa_archi : dict, optional
        User-provided values for the custom power amplifier architecture.

    Returns
    -------
    PASparams
        Resolved power amplification stage parameters.
    """

    # Initialize user-provided overrides and custom values
    field_names = [f.name for f in fields(_PASparamsCommon)]
    overrides = {key: value for key, value in (overrides or {}).items() if key in field_names}
    custom_pa_archi = custom_pa_archi or {}

    # Passthrough parameters
    resolved_values = {f.name: getattr(pas_default, f.name) for f in fields(_PASparamsCommon)}

    # Override default values with user-provided ones
    resolved_values.update(overrides)

    # Power amplifier architecture parameters
    PA_ARCHI_FIELD_NAMES = ("etaPAmax", "xiPA", "nPA")
    verify_keys("params['tech']['power']['customPAarchi']", custom_pa_archi, PA_ARCHI_FIELD_NAMES)
    pa_archi_values = {name: np.empty(n_band, dtype=object) for name in PA_ARCHI_FIELD_NAMES}
    n_custom_pa_archi = sum(1 for a in pa_archi if a == "custom")
    custom_pa_archi_idx = 0
    for i in range(n_band):
        archi = pa_archi[i]
        if archi in ["Class-A", "Class-AB", "Class-B", "Doherty", "ET", "APT"]:
            # Derived in the power amplification stage model
            pa_archi_values["etaPAmax"][i] = None
            pa_archi_values["xiPA"][i] = None
            pa_archi_values["nPA"][i] = None
        elif archi == "custom":
            # Custom values provided by the model user
            for name in PA_ARCHI_FIELD_NAMES:
                fill_custom_band(name, pa_archi_values, i, custom_pa_archi, n_custom_pa_archi,
                                 custom_pa_archi_idx, True)
            custom_pa_archi_idx += 1
    resolved_values.update(pa_archi_values)

    return build_params(PASparams, resolved_values, n_band=n_band)


# ---------------- POWER.ACSparams ----------------

_ACSparamsCommon, _ACSparamsDefault, ACSparams = make_group_params(
    "ACSparams", "active cooling system", common_fields={
        "etaCoolPAS": {"description": "Power efficiency of the active cooling system for the power amplification stage",
            "default": 0.9, "scope": 'system', "range": (0, 1), "unit": '/'},
        "etaCoolAFE": {"description": "Power efficiency of the active cooling system for the analog front end",
            "default": 0.9, "scope": 'system', "range": (0, 1), "unit": '/'},
        "etaCoolDBB": {"description": "Power efficiency of the active cooling system for the digital baseband",
            "default": 0.9, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- POWER.UPSparams ----------------

_UPSparamsCommon, _UPSparamsDefault, UPSparams = make_group_params(
    "UPSparams", "uninterruptible power supply", common_fields={
        "etaSupply": {"description": "Power efficiency of the uninterruptible power supply",
            "default": 0.95, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- POWERparams ----------------

@dataclass(frozen=True, eq=False)
class POWERparamsDefault:
    """Default power model parameters.

    Attributes
    ----------
    dbb : _DBBparamsDefault
        Default digital baseband parameters.
    afe : _AFEparamsDefault
        Default analog front end parameters.
    pas : _PASparamsDefault
        Default power amplification stage parameters.
    acs : _ACSparamsDefault
        Default active cooling system parameters.
    ups : _UPSparamsDefault
        Default uninterruptible power supply parameters.
    """

    dbb: _DBBparamsDefault
    afe: _AFEparamsDefault
    pas: _PASparamsDefault
    acs: _ACSparamsDefault
    ups: _UPSparamsDefault


@dataclass(frozen=True, eq=False)
class POWERparams:
    """Power model parameters.

    Attributes
    ----------
    dbb : DBBparams
        Digital baseband parameters.
    afe : AFEparams
        Analog front end parameters.
    pas : PASparams
        Power amplification stage parameters.
    acs : ACSparams
        Active cooling system parameters.
    ups : UPSparams
        Uninterruptible power supply parameters.
    """

    dbb: DBBparams
    afe: AFEparams
    pas: PASparams
    acs: ACSparams
    ups: UPSparams


def build_power_params() -> POWERparamsDefault:
    """Build the default power model parameters.

    Returns
    -------
    POWERparamsDefault
        Default power model parameters.
    """

    # Digital baseband
    dbb = build_params(_DBBparamsDefault, {})
    # Analog front end
    afe = build_params(_AFEparamsDefault, {})
    # Power amplification stage
    pas = build_params(_PASparamsDefault, {})
    # Active cooling system
    acs = build_params(_ACSparamsDefault, {})
    # Uninterruptible power supply
    ups = build_params(_UPSparamsDefault, {})

    return POWERparamsDefault(dbb=dbb, afe=afe, pas=pas, acs=acs, ups=ups)


def resolve_power_params(power_default: POWERparamsDefault, n_band: int, pa_archi: np.ndarray,
    overrides: dict | None = None, custom_pa_archi: dict | None = None) -> POWERparams:
    """Resolve the power model parameters.

    Parameters
    ----------
    power_default : POWERparamsDefault
        Default power model parameters.
    n_band : int
        Number of bands (from the NET input).
    pa_archi : np.ndarray
        Per-band power amplifier architecture (from the BS input).
    overrides : dict, optional
        User-provided values that override the default ones.
    custom_pa_archi : dict, optional
        User-provided values for the custom power amplifier architecture.

    Returns
    -------
    POWERparams
        Resolved power model parameters.
    """

    # Initialize and verify user-provided overrides (reserved key listed for the error message only)
    overrides = overrides or {}
    field_names = [f.name for group_class in (_DBBparamsCommon, _AFEparamsCommon, _PASparamsCommon,
                   _ACSparamsCommon, _UPSparamsCommon) for f in fields(group_class)]
    verify_keys("params['tech']['power']", overrides, field_names + ["customPAarchi"])

    # Digital baseband
    dbb = resolve_group_params(power_default.dbb, _DBBparamsCommon, DBBparams, overrides)
    # Analog front end
    afe = resolve_group_params(power_default.afe, _AFEparamsCommon, AFEparams, overrides)
    # Power amplification stage
    pas = _resolve_pas_params(power_default.pas, n_band, pa_archi, overrides, custom_pa_archi)
    # Active cooling system
    acs = resolve_group_params(power_default.acs, _ACSparamsCommon, ACSparams, overrides)
    # Uninterruptible power supply
    ups = resolve_group_params(power_default.ups, _UPSparamsCommon, UPSparams, overrides)

    return POWERparams(dbb=dbb, afe=afe, pas=pas, acs=acs, ups=ups)
