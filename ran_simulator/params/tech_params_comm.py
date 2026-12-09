"""Technology parameters: communication performance model.

The communication model parameters are split into:
- `loss`: losses in the communication chain.
- `prot`: communication protocol.
"""

from dataclasses import dataclass, fields

import numpy as np

from ._builder import verify_keys, build_params, fill_custom_band, make_group_params, resolve_group_params

__all__ = ["LOSSparams", "PROTparams", "COMMparamsDefault", "COMMparams", "build_comm_params", "resolve_comm_params"]


# ---------------- COMM.LOSSparams ----------------

_LOSSparamsCommon, _LOSSparamsDefault, LOSSparams = make_group_params(
    "LOSSparams", "loss", common_fields={
        "FeederLossDensity": {"description": "Feeder cable loss per unit length",
            "default": 0.1, "scope": 'system', "range": (0, np.inf), "unit": 'dB/m'},
        "AntAttMaxHoriz": {"description": "Maximum attenuation of the horizontal pattern of the base station antennas",
            "default": 25.0, "scope": 'system', "range": (0, np.inf), "unit": 'dB'},
        "AntAttMaxVert": {"description": "Maximum attenuation of the vertical pattern of the base station antennas",
            "default": 25.0, "scope": 'system', "range": (0, np.inf), "unit": 'dB'},
        "BeamAttenuation": {"description": "Power attenuation of interfering beams with adaptive beamforming",
            "default": 15.0, "scope": 'system', "range": (0, np.inf), "unit": 'dB'},
        "NFue": {"description": "Noise figure of the user equipment receiver",
            "default": 7.0, "scope": 'system', "range": (0, np.inf), "unit": 'dB'}},
    module=__name__)


# ---------------- COMM.PROTparams ----------------

# `_PROTparamsDefault` is empty: parameters are derived from the communication protocol
_PROTparamsCommon, _PROTparamsDefault, PROTparams = make_group_params(
    "PROTparams", "protocol", common_fields={}, extra_fields={
        "TauSig": {"description": "Signaling time ratio",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Protocol` and `NTRX` in LTE (BS domain), or custom"},
        "FracSig": {"description": "Signaling bandwidth ratio when signaling",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Protocol` and `BW` in NR (BS domain), or custom"},
        "FracEmpty": {"description": "Empty bandwidth ratio when signaling",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Protocol` and `NTRX` in LTE (BS domain), or custom"},
        "ICIreduction": {"description": "Reduction factor of inter-cell interference",
            "scope": "band", "range": (0, np.inf), "unit": "dB", "derived": "`Protocol` (BS domain), or custom"},
        "SNRgap": {"description": "Signal-to-noise ratio gap",
            "scope": "band", "range": (0, np.inf), "unit": "dB", "derived": "`Protocol` (BS domain), or custom"},
        "SNRmin": {"description": "Minimum signal-to-noise ratio",
            "scope": "band", "range": (-np.inf, np.inf), "unit": "dB", "derived": "`Protocol` (BS domain), or custom"},
        "SEmax": {"description": "Maximum spectral efficiency",
            "scope": "band", "range": (0, np.inf), "unit": "bps/Hz", "derived": "`Protocol` (BS domain), or custom"},
        "CPloss": {"description": "Resource loss due to the cyclic prefix",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Protocol` (BS domain), or custom"},
        "CTRLloss": {"description": "Resource loss due to control channel",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Protocol` (BS domain), or custom"},
        "BLER": {"description": "Target block error rate",
            "scope": "band", "range": (0, 1), "unit": "/", "derived": "`Protocol` (BS domain), or custom"},
        "PAPRmax": {"description": "Maximum peak-to-average power ratio",
            "scope": "band", "range": (0, np.inf), "unit": "dB", "derived": "`Protocol` (BS domain), or custom"}},
    module=__name__)


def _resolve_prot_params(prot_default: _PROTparamsDefault, n_band: int, protocol: np.ndarray,
    n_trx: np.ndarray, bw: np.ndarray, custom_lte: dict | None = None, custom_nr: dict | None = None,
    custom_protocol: dict | None = None) -> PROTparams:
    """Resolve the protocol parameters.
 
    Parameters
    ----------
    prot_default : _PROTparamsDefault
        Default protocol parameters.
    n_band : int
        Number of bands (from the NET input).
    protocol : np.ndarray
        Per-band communication protocol (from the BS input).
    n_trx : np.ndarray
        Per-band number of TRXs (from the BS input), used to set protocol parameters in LTE.
    bw : np.ndarray
        Per-band bandwidth (from the BS input), used to set protocol parameters in NR.
    custom_lte : dict, optional
        User-provided values for the custom LTE protocol.
    custom_nr : dict, optional
        User-provided values for the custom NR protocol.
    custom_protocol : dict, optional
        User-provided values for the custom protocol.

    Returns
    -------
    PROTparams
        Resolved protocol parameters.

    Raises
    ------
    ValueError
        If a custom protocol is missing a required field from `custom_protocol`, or if a provided
        value has the wrong length.
    """

    # Initialize user-provided custom values
    custom_lte = custom_lte or {}
    custom_nr = custom_nr or {}
    custom_protocol = custom_protocol or {}

    # Passthrough parameters
    resolved_values = {f.name: getattr(prot_default, f.name) for f in fields(_PROTparamsCommon)}

    # Protocol parameters
    PROTOCOL_FIELD_NAMES = ("TauSig", "FracSig", "FracEmpty", "ICIreduction", "SNRgap", "SNRmin",
                            "SEmax", "CPloss", "CTRLloss", "BLER", "PAPRmax")
    verify_keys("params['tech']['comm']['customLTE']", custom_lte, PROTOCOL_FIELD_NAMES)
    verify_keys("params['tech']['comm']['customNR']", custom_nr, PROTOCOL_FIELD_NAMES)
    verify_keys("params['tech']['comm']['customProtocol']", custom_protocol, PROTOCOL_FIELD_NAMES)
    protocol_values = {name: np.empty(n_band) for name in PROTOCOL_FIELD_NAMES}
    n_custom_lte = sum(1 for p in protocol if p == "customLTE")
    n_custom_nr = sum(1 for p in protocol if p == "customNR")
    n_custom_proto = sum(1 for p in protocol if p == "custom")
    custom_lte_idx = 0
    custom_nr_idx = 0
    custom_proto_idx = 0
    for i in range(n_band):
        proto = protocol[i]
        if proto in ("LTE", "customLTE"):
            # Radio frame
            n = n_trx[i]
            if n == 1:
                tau_sig, frac_sig, frac_empty = 4 / 14, 2 / 12, 0.0
            elif n == 2:
                tau_sig, frac_sig, frac_empty = 4 / 14, 2 / 12, 2 / 12
            elif n == 4:
                tau_sig, frac_sig, frac_empty = 3 / 14, 2 / 12, 3 / 12
            else:
                tau_sig, frac_sig, frac_empty = 3 / 14, 2 / 12, 3 / 12
            protocol_values["TauSig"][i] = tau_sig
            protocol_values["FracSig"][i] = frac_sig
            protocol_values["FracEmpty"][i] = frac_empty
            # Link budget/quality
            protocol_values["ICIreduction"][i] = 0.0
            protocol_values["SNRgap"][i] = 3.0
            protocol_values["SNRmin"][i] = -3.0
            protocol_values["SEmax"][i] = 6 * 948 / 1024
            # Protocol efficiency
            protocol_values["CPloss"][i] = 1 / 15
            protocol_values["CTRLloss"][i] = 0.2
            protocol_values["BLER"][i] = 0.1
            # Signal envelope
            protocol_values["PAPRmax"][i] = 8.0
            # Customization
            if proto == "customLTE":
                for name in PROTOCOL_FIELD_NAMES:
                    fill_custom_band(name, protocol_values, i, custom_lte, n_custom_lte, custom_lte_idx, False)
                custom_lte_idx += 1
        elif proto in ("NR", "customNR"):
            # Radio frame
            protocol_values["TauSig"][i] = 4 / 14 / 20  # 20 ms periodicity
            protocol_values["FracSig"][i] = 3.6 / bw[i]
            protocol_values["FracEmpty"][i] = 0.0
            # Link budget/quality
            protocol_values["ICIreduction"][i] = 0.0
            protocol_values["SNRgap"][i] = 3.0
            protocol_values["SNRmin"][i] = -3.0
            protocol_values["SEmax"][i] = 8 * 948 / 1024
            # Protocol efficiency
            protocol_values["CPloss"][i] = 1 / 15
            protocol_values["CTRLloss"][i] = 0.2
            protocol_values["BLER"][i] = 0.1
            # Signal envelope
            protocol_values["PAPRmax"][i] = 8.0
            # Customization
            if proto == "customNR":
                for name in PROTOCOL_FIELD_NAMES:
                    fill_custom_band(name, protocol_values, i, custom_nr, n_custom_nr, custom_nr_idx, False)
                custom_nr_idx += 1
        elif proto == "custom":
            for name in PROTOCOL_FIELD_NAMES:
                fill_custom_band(name, protocol_values, i, custom_protocol, n_custom_proto, custom_proto_idx, True)
            custom_proto_idx += 1
    resolved_values.update(protocol_values)

    return build_params(PROTparams, resolved_values, n_band=n_band)


# ---------------- COMMparams ----------------

@dataclass(frozen=True, eq=False)
class COMMparamsDefault:
    """Default communication model parameters.

    Attributes
    ----------
    loss : _LOSSparamsDefault
        Default loss parameters.
    prot : _PROTparamsDefault
        Default protocol parameters.
    """

    loss: _LOSSparamsDefault
    prot: _PROTparamsDefault


@dataclass(frozen=True, eq=False)
class COMMparams:
    """Communication model parameters.

    Attributes
    ----------
    loss : LOSSparams
        Loss parameters.
    prot : PROTparams
        Protocol parameters.
    """

    loss: LOSSparams
    prot: PROTparams


def build_comm_params() -> COMMparamsDefault:
    """Build the default communication model parameters.

    Returns
    -------
    COMMparamsDefault
        Default communication model parameters.
    """

    # Losses in the communication chain
    loss = build_params(_LOSSparamsDefault, {})
    # Communication protocol
    prot = build_params(_PROTparamsDefault, {})

    return COMMparamsDefault(loss=loss, prot=prot)


def resolve_comm_params(comm_default: COMMparamsDefault, n_band: int, protocol: np.ndarray,
    n_trx: np.ndarray, bw: np.ndarray, overrides: dict | None = None, custom_lte: dict | None = None,
    custom_nr: dict | None = None, custom_protocol: dict | None = None) -> COMMparams:
    """Resolve the communication model parameters.

    Parameters
    ----------
    comm_default : COMMparamsDefault
        Default communication model parameters.
    n_band : int
        Number of bands (from the NET input).
    protocol : np.ndarray
        Per-band communication protocol (from the BS input).
    n_trx : np.ndarray
        Per-band number of TRXs (from the BS input), used to set protocol parameters in LTE.
    bw : np.ndarray
        Per-band bandwidth (from the BS input), used to set protocol parameters in NR.
    overrides : dict, optional
        User-provided values that override the default ones.
    custom_lte : dict, optional
        User-provided values for the custom LTE protocol.
    custom_nr : dict, optional
        User-provided values for the custom NR protocol.
    custom_protocol : dict, optional
        User-provided values for the custom protocol.

    Returns
    -------
    COMMparams
        Resolved communication model parameters.
    """

    # Initialize and verify user-provided overrides
    overrides = overrides or {}
    field_names = [f.name for group_class in (_LOSSparamsCommon, _PROTparamsCommon) for f in fields(group_class)]
    verify_keys("params['tech']['comm']", overrides, field_names + ["customLTE", "customNR", "customProtocol"])

    # Losses in the communication chain
    loss = resolve_group_params(comm_default.loss, _LOSSparamsCommon, LOSSparams, overrides)
    # Communication protocol
    prot = _resolve_prot_params(comm_default.prot, n_band, protocol, n_trx, bw, custom_lte, custom_nr, custom_protocol)

    return COMMparams(loss=loss, prot=prot)
