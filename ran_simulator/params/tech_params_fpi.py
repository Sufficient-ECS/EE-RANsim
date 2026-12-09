"""Technology parameters: foreground process inventory of the life-cycle model.

The foreground process inventory parameters are split into:
- `bbu`: baseband unit production.
- `ru`: radio unit production.
- `au`: antenna unit production.
- `psu`: power supply unit production.
- `dist`: distribution stage.
- `shared`: shared across inventory modules.
"""

from dataclasses import dataclass, fields

import numpy as np

from ._builder import verify_keys, build_params, make_group_params, resolve_group_params

__all__ = ["BBUparams", "RUparams", "AUparams", "PSUparams", "DISTparams", "SHAREDparams",
           "FPIparamsDefault", "FPIparams", "build_fpi_params", "resolve_fpi_params"]


# ---------------- FPI.BBUparams ----------------

_BBUparamsCommon, _BBUparamsDefault, BBUparams = make_group_params(
    "BBUparams", "baseband unit production", common_fields={
        "eLINKref": {"description": "Reference PCBA area of the data link layer boards",
            "default": 320.0, "scope": 'system', "range": (0, np.inf), "unit": 'cm^2'},
        "ePHYref": {"description": "Reference PCBA area of the physical layer boards",
            "default": 4.0, "scope": 'system', "range": (0, np.inf), "unit": 'cm^2'},
        "alphaLINK": {"description": "Scaling exponent for the PCBA area of the data link layer boards",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "alphaPHY": {"description": "Scaling exponent for the PCBA area of the physical layer boards",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "betaAnci": {"description": "Scaling factor for the PCBA area of ancillary subcomponents",
            "default": 0.15, "scope": 'system', "range": (0, np.inf), "unit": '/'},
        "deltaBBP": {"description": "Degree of differentiation between the DL and UL baseband processing units",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "mBBUref": {"description": "Reference mass of baseband unit mechanical subcomponents",
            "default": 0.003, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "alphaBBU": {"description": "Scaling exponent for the mass of baseband unit mechanical subcomponents",
            "default": 1.0, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- FPI.RUparams ----------------

_RUparamsCommon, _RUparamsDefault, RUparams = make_group_params(
    "RUparams", "radio unit production", common_fields={
        "ePROCref": {"description": "Reference PCBA area of the processing units",
            "default": 8.0, "scope": 'system', "range": (0, np.inf), "unit": 'cm^2'},
        "eTRXref": {"description": "Reference PCBA area of the transceivers",
            "default": 10.0, "scope": 'system', "range": (0, np.inf), "unit": 'cm^2'},
        "ePAref": {"description": "Reference PCBA area of the power amplifiers",
            "default": 12.0, "scope": 'system', "range": (0, np.inf), "unit": 'cm^2'},
        "eSUPref": {"description": "Reference PCBA area of the power management and supply unit",
            "default": 350.0, "scope": 'system', "range": (0, np.inf), "unit": 'cm^2'},
        "alphaPROC": {"description": "Scaling exponent for the PCBA area of the processing units",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "alphaTRX": {"description": "Scaling exponent for the PCBA area of the transceivers",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "alphaPA": {"description": "Scaling exponent for the PCBA area of the power amplifiers",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "mRUref": {"description": "Reference mass of radio unit mechanical subcomponents",
            "default": 0.35, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "alphaRU": {"description": "Scaling exponent for the mass of radio unit mechanical subcomponents",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- FPI.AUparams ----------------

_AUparamsCommon, _AUparamsDefault, AUparams = make_group_params(
    "AUparams", "antenna unit production", common_fields={
        "eAEref": {"description": "Reference mass of one antenna element",
            "default": 0.3, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "alphaAE": {"description": "Scaling exponent for the mass of one antenna element",
            "default": -1.0, "scope": 'system', "range": (-1, 0), "unit": '/'},
        "GAEwithoutABF": {"description": "Gain of one antenna element without adaptive beamforming",
            "default": 7.0, "scope": 'system', "range": (0, np.inf), "unit": 'dBi'},
        "GAEwithABF": {"description": "Gain of one antenna element with adaptive beamforming",
            "default": 5.0, "scope": 'system', "range": (0, np.inf), "unit": 'dBi'},
        "betaV": {"description": "Vertical spacing factor between antenna elements",
            "default": 0.7, "scope": 'system', "range": (0, np.inf), "unit": '/'},
        "betaHwithoutABF": {"description": "Horizontal spacing factor between antenna elements without adaptive beamforming",
            "default": 0.7, "scope": 'system', "range": (0, np.inf), "unit": '/'},
        "betaHwithABF": {"description": "Horizontal spacing factor between antenna elements with adaptive beamforming",
            "default": 0.5, "scope": 'system', "range": (0, np.inf), "unit": '/'},
        "mAUrefTradi": {"description": "Reference mass of antenna unit mechanical subcomponents in a traditional antenna unit",
            "default": 0.004, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "mAUrefAAU": {"description": "Reference mass of antenna unit mechanical subcomponents in an active antenna unit",
            "default": 0.001, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "alphaAU": {"description": "Scaling exponent for the mass of antenna unit mechanical subcomponents",
            "default": 1.0, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- FPI.PSUparams ----------------

_PSUparamsCommon, _PSUparamsDefault, PSUparams = make_group_params(
    "PSUparams", "power supply unit production", common_fields={
        "eCONVref": {"description": "Reference mass of the power converters",
            "default": 0.001, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "eBATTref": {"description": "Reference mass of the backup batteries",
            "default": 0.9, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "alphaCONV": {"description": "Scaling exponent for the mass of power converters",
            "default": 1.0, "scope": 'system', "range": (0, 1), "unit": '/'},
        "alphaBATT": {"description": "Scaling exponent for the mass of backup batteries",
            "default": 0.5, "scope": 'system', "range": (0, 1), "unit": '/'},
        "betaMargin": {"description": "Margin factor for the power supply unit",
            "default": 0.25, "scope": 'system', "range": (0, np.inf), "unit": '/'},
        "mPSUref": {"description": "Reference mass of power supply unit mechanical subcomponents",
            "default": 2.3, "scope": 'system', "range": (0, np.inf), "unit": 'kg'},
        "alphaPSU": {"description": "Scaling exponent for the mass of power supply unit mechanical subcomponents",
            "default": 1.0, "scope": 'system', "range": (0, 1), "unit": '/'}},
    module=__name__)


# ---------------- FPI.DISTparams ----------------

_DISTparamsCommon, _DISTparamsDefault, DISTparams = make_group_params(
    "DISTparams", "distribution stage", common_fields={
        "betaPack": {"description": "Scaling factor for the packaging mass",
            "default": 0.3, "scope": 'system', "range": (0, np.inf), "unit": '/'}},
    module=__name__)


# ---------------- FPI.SHAREDparams ----------------

_SHAREDparamsCommon, _SHAREDparamsDefault, SHAREDparams = make_group_params(
    "SHAREDparams", "shared", common_fields={
        "rhoPCBA": {"description": "Mass density of printed circuit board assemblies",
            "default": 0.001, "scope": 'system', "range": (0, np.inf), "unit": 'kg/cm^2'},
        "rhoOPT": {"description": "Mass density of optical fiber cables",
            "default": 0.004, "scope": 'system', "range": (0, np.inf), "unit": 'kg/m'},
        "rhoCOAX": {"description": "Mass density of coaxial cables",
            "default": 0.090, "scope": 'system', "range": (0, np.inf), "unit": 'kg/m'},
        "rhoPWR": {"description": "Mass density of power cables",
            "default": 0.160, "scope": 'system', "range": (0, np.inf), "unit": 'kg/m'},
        "aElec": {"description": "Electricity consumption for the (dis)assembly of base station components and the (de)installation of the base station",
            "default": 1000.0, "scope": 'system', "range": (0, np.inf), "unit": 'Wh'},
        "dUpDown": {"description": "Upstream and downstream transport distance of base station components",
            "default": 1000.0, "scope": 'system', "range": (0, np.inf), "unit": 'km'}},
    module=__name__)


# ---------------- FPIparams ----------------

@dataclass(frozen=True, eq=False)
class FPIparamsDefault:
    """Default foreground process inventory parameters.

    Attributes
    ----------
    bbu : _BBUparamsDefault
        Default baseband unit production parameters.
    ru : _RUparamsDefault
        Default radio unit production parameters.
    au : _AUparamsDefault
        Default antenna unit production parameters.
    psu : _PSUparamsDefault
        Default power supply unit production parameters.
    dist : _DISTparamsDefault
        Default distribution stage parameters.
    shared : _SHAREDparamsDefault
        Default shared parameters.
    """

    bbu: _BBUparamsDefault
    ru: _RUparamsDefault
    au: _AUparamsDefault
    psu: _PSUparamsDefault
    dist: _DISTparamsDefault
    shared: _SHAREDparamsDefault


@dataclass(frozen=True, eq=False)
class FPIparams:
    """Foreground process inventory parameters.

    Attributes
    ----------
    bbu : BBUparams
        Baseband unit production parameters.
    ru : RUparams
        Radio unit production parameters.
    au : AUparams
        Antenna unit production parameters.
    psu : PSUparams
        Power supply unit production parameters.
    dist : DISTparams
        Distribution stage parameters.
    shared : SHAREDparams
        Shared parameters.
    """

    bbu: BBUparams
    ru: RUparams
    au: AUparams
    psu: PSUparams
    dist: DISTparams
    shared: SHAREDparams


def build_fpi_params() -> FPIparamsDefault:
    """Build the default foreground process inventory parameters.

    Returns
    -------
    FPIparamsDefault
        Default foreground process inventory parameters.
    """

    # Baseband unit production
    bbu = build_params(_BBUparamsDefault, {})
    # Radio unit production
    ru = build_params(_RUparamsDefault, {})
    # Antenna unit production
    au = build_params(_AUparamsDefault, {})
    # Power supply unit production
    psu = build_params(_PSUparamsDefault, {})
    # Distribution stage
    dist = build_params(_DISTparamsDefault, {})
    # Shared across inventory modules
    shared = build_params(_SHAREDparamsDefault, {})

    return FPIparamsDefault(bbu=bbu, ru=ru, au=au, psu=psu, dist=dist, shared=shared)


def resolve_fpi_params(fpi_default: FPIparamsDefault, overrides: dict | None = None) -> FPIparams:
    """Resolve the foreground process inventory parameters.

    Parameters
    ----------
    fpi_default : FPIparamsDefault
        Default foreground process inventory parameters.
    overrides : dict, optional
        User-provided values that override the default ones.

    Returns
    -------
    FPIparams
        Resolved foreground process inventory parameters.
    """

    # Initialize and verify user-provided overrides
    overrides = overrides or {}
    field_names = [f.name for group_class in (_BBUparamsCommon, _RUparamsCommon, _AUparamsCommon,
                   _PSUparamsCommon, _DISTparamsCommon, _SHAREDparamsCommon) for f in fields(group_class)]
    verify_keys("params['tech']['fpi']", overrides, field_names)

    # Baseband unit production
    bbu = resolve_group_params(fpi_default.bbu, _BBUparamsCommon, BBUparams, overrides)
    # Radio unit production
    ru = resolve_group_params(fpi_default.ru, _RUparamsCommon, RUparams, overrides)
    # Antenna unit production
    au = resolve_group_params(fpi_default.au, _AUparamsCommon, AUparams, overrides)
    # Power supply unit production
    psu = resolve_group_params(fpi_default.psu, _PSUparamsCommon, PSUparams, overrides)
    # Distribution stage
    dist = resolve_group_params(fpi_default.dist, _DISTparamsCommon, DISTparams, overrides)
    # Shared across inventory modules
    shared = resolve_group_params(fpi_default.shared, _SHAREDparamsCommon, SHAREDparams, overrides)

    return FPIparams(bbu=bbu, ru=ru, au=au, psu=psu, dist=dist, shared=shared)
