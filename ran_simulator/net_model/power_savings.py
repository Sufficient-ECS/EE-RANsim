"""Power saving strategies."""

from dataclasses import dataclass, field, replace

import numpy as np

from ..params import BSparams, get_default

__all__ = ["PSSparams", "derive_pss_params", "set_fixed_pss_params", "set_dynamic_pss_params", "apply_active_config"]


@dataclass(frozen=True, eq=False)
class PSSparams:
    """Power saving strategy parameters.

    Each field is declared using the following keys:
    - "unit": the physical unit, or "#" (integer), or "/" (dimensionless quantity).
    - "shape": optional string describing the expected shape of the field.
    """

    Nconfig: int = field(metadata={"unit": "#"})
    ThresholdAvail: np.ndarray = field(metadata={"unit": "/", "shape": "(Nconfig-1,)"})
    ThresholdTot: np.ndarray = field(metadata={"unit": "/", "shape": "(Nconfig-1,)"})
    Configs_Nband: np.ndarray = field(metadata={"unit": "#", "shape": "(Nconfig,)"})
    Configs_NlayerMax: np.ndarray = field(metadata={"unit": "#", "shape": "(Nconfig, Nband)"})
    Configs_NTRX: np.ndarray = field(metadata={"unit": "#", "shape": "(Nconfig, Nband)"})
    Configs_PTXperPA: np.ndarray = field(metadata={"unit": "W", "shape": "(Nconfig, Nband)"})


def _build_band_sleep(bs_params: BSparams) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the active configurations for the band sleep strategy."""
    n_band = bs_params.Nband
    n_config = bs_params.Nband_act
    configs_n_band = np.arange(1, n_config + 1)
    configs_n_layer_max = np.zeros((n_config, n_band))
    configs_n_trx = np.zeros((n_config, n_band))
    configs_p_tx_per_pa = np.zeros((n_config, n_band))
    for i in range(n_config):
        n_active = configs_n_band[i]
        configs_n_layer_max[i, :n_active] = bs_params.NlayerMax_act[:n_active]
        configs_n_trx[i, :n_active] = bs_params.NTRX_act[:n_active]
        configs_p_tx_per_pa[i, :n_active] = bs_params.PTXperPA_full[:n_active]
    return n_config, configs_n_band, configs_n_layer_max, configs_n_trx, configs_p_tx_per_pa


def _build_layer_sleep(bs_params: BSparams) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the active configurations for the layer sleep strategy."""
    n_band = bs_params.Nband
    n_band_act = bs_params.Nband_act
    # Per-band steps
    n_layer_max = bs_params.NlayerMax
    n_layer_max_act = bs_params.NlayerMax_act
    n_trx_act = bs_params.NTRX_act
    n_lay_steps = []
    n_trx_steps = []
    for i in range(n_band_act):
        if n_layer_max[i] > 2:
            n_step = np.log2(n_layer_max_act[i])
            n_lay = 2.0 ** np.arange(1, n_step + 1)
            n_trx = n_trx_act[i] * n_lay / n_layer_max_act[i]
        else:
            n_lay = np.array([n_layer_max_act[i]])
            n_trx = np.array([n_trx_act[i]])
        n_lay_steps.append(n_lay)
        n_trx_steps.append(n_trx)
    # Overall steps
    n_config = sum(len(n_lay) for n_lay in n_lay_steps)
    configs_n_layer_max = np.zeros((n_config, n_band))
    configs_n_trx = np.zeros((n_config, n_band))
    configs_p_tx_per_pa = np.zeros((n_config, n_band))
    j = 0
    for i in range(n_band_act):
        n_step = len(n_lay_steps[i])
        configs_n_layer_max[j:j + n_step, i] = n_lay_steps[i]
        configs_n_layer_max[j + n_step:, i] = n_lay_steps[i][-1]
        configs_n_trx[j:j + n_step, i] = n_trx_steps[i]
        configs_n_trx[j + n_step:, i] = n_trx_steps[i][-1]
        configs_p_tx_per_pa[j:, i] = bs_params.PTXperPA_full[i]
        j += n_step
    configs_n_band = np.sum(configs_n_layer_max > 0, axis=1)
    return n_config, configs_n_band, configs_n_layer_max, configs_n_trx, configs_p_tx_per_pa


def _compute_thresholds(threshold_input: np.ndarray, default_threshold: float,
    configs_n_layer_max: np.ndarray, n_layer_max: np.ndarray, bw_dl: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
    """Truncate provided `threshold_input` or pad with the `default_threshold`. Then, compute
    activation thresholds relative to the total resources.
    """
    n_threshold = configs_n_layer_max.shape[0] - 1
    threshold_input = np.atleast_1d(threshold_input).astype(float)
    n_input = threshold_input.shape[0]
    if n_input >= n_threshold:
        threshold_avail = threshold_input[:n_threshold]
    else:
        threshold_avail = np.concatenate([threshold_input, np.full(n_threshold - n_input, default_threshold)])
    res_act = np.sum(configs_n_layer_max * bw_dl, axis=1)
    res_tot = np.sum(n_layer_max * bw_dl)
    threshold_tot = threshold_avail * res_act[:-1] / res_tot
    if np.any(np.diff(threshold_tot) <= 0):
        raise ValueError(f"Invalid activation thresholds: must result in strictly increasing "
                         f"thresholds with respect to the total base station capacity, "
                         f"got {threshold_tot}.")
    return threshold_avail, threshold_tot


def _add_deep_sleep(base: PSSparams) -> PSSparams:
    """Add the full-sleep configuration before any others."""
    n_band = base.Configs_NlayerMax.shape[-1]
    return PSSparams(
            Nconfig=base.Nconfig + 1,
            ThresholdAvail=np.concatenate([[np.nan], base.ThresholdAvail]),
            ThresholdTot=np.concatenate([[0.0], base.ThresholdTot]),
            Configs_Nband=np.concatenate([[0], base.Configs_Nband]),
            Configs_NlayerMax=np.vstack([np.zeros((1, n_band)), base.Configs_NlayerMax]),
            Configs_NTRX=np.vstack([np.zeros((1, n_band)), base.Configs_NTRX]),
            Configs_PTXperPA=np.vstack([np.zeros((1, n_band)), base.Configs_PTXperPA]))


def derive_pss_params(bs_params: BSparams, strategy: str, threshold_input: np.ndarray,
    default_threshold: float) -> PSSparams:
    """Derive power saving strategy parameters from the base station parameters.

    The active configurations are derived from the resources that are active in `bs_params`. Without
    any active resource (i.e., `Nband_act` = 0), the strategy is ignored and the only configuration
    is the current one, as for `strategy` = "no".

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.
    strategy : str
        Allowed power saving strategy, one of {"no", "deep", "band", "band+deep", "layer",
        "layer+deep"}.
    threshold_input : np.ndarray
        User-provided activation thresholds, one per switch between two consecutive active
        configurations. Extra entries are truncated and missing entries are completed with
        `default_threshold`. Unused for `strategy` in {"no", "deep"}.
    default_threshold : float
        Default activation threshold used to complete `threshold_input`.

    Returns
    -------
    PSSparams
        Derived power saving strategy parameters.

    Raises
    ------
    ValueError
        If the resulting `ThresholdTot` is not strictly increasing.
    """

    # No power saving strategy, or no active resource to put to sleep
    if strategy == "no" or bs_params.Nband_act == 0:
        n_band = bs_params.Nband
        return PSSparams(
            Nconfig=1,
            ThresholdAvail=np.array([]),
            ThresholdTot=np.array([]),
            Configs_Nband=np.array([bs_params.Nband_act]),
            Configs_NlayerMax=bs_params.NlayerMax_act.reshape(1, n_band),
            Configs_NTRX=bs_params.NTRX_act.reshape(1, n_band),
            Configs_PTXperPA=bs_params.PTXperPA_full.reshape(1, n_band))

    # Deep sleep strategy only
    elif strategy == "deep":
        n_band = bs_params.Nband
        return PSSparams(
            Nconfig=2,
            ThresholdAvail=np.array([np.nan]),
            ThresholdTot=np.array([0.0]),
            Configs_Nband=np.array([0, bs_params.Nband_act]),
            Configs_NlayerMax=np.vstack([np.zeros((1, n_band)), bs_params.NlayerMax_act.reshape(1, n_band)]),
            Configs_NTRX=np.vstack([np.zeros((1, n_band)), bs_params.NTRX_act.reshape(1, n_band)]),
            Configs_PTXperPA=np.vstack([np.zeros((1, n_band)), bs_params.PTXperPA_full.reshape(1, n_band)]))

    # Band sleep strategy
    elif strategy.startswith("band"):
        n_config, configs_n_band, configs_n_layer_max, configs_n_trx, configs_p_tx_per_pa = _build_band_sleep(bs_params)
        threshold_avail, threshold_tot = _compute_thresholds(threshold_input, default_threshold,
                                         configs_n_layer_max, n_layer_max=bs_params.NlayerMax,
                                         bw_dl=bs_params.BW * bs_params.TauDL)
        pss_base = PSSparams(
                    Nconfig=n_config,
                    ThresholdAvail=threshold_avail,
                    ThresholdTot=threshold_tot,
                    Configs_Nband=configs_n_band,
                    Configs_NlayerMax=configs_n_layer_max,
                    Configs_NTRX=configs_n_trx,
                    Configs_PTXperPA=configs_p_tx_per_pa)
        # With an additional deep sleep strategy
        if strategy.endswith("deep"):
            return _add_deep_sleep(pss_base)
        return pss_base

    # Layer sleep strategy
    elif strategy.startswith("layer"):
        n_config, configs_n_band, configs_n_layer_max, configs_n_trx, configs_p_tx_per_pa = _build_layer_sleep(bs_params)
        threshold_avail, threshold_tot = _compute_thresholds(threshold_input, default_threshold,
                                         configs_n_layer_max, n_layer_max=bs_params.NlayerMax,
                                         bw_dl=bs_params.BW * bs_params.TauDL)
        pss_base = PSSparams(
                    Nconfig=n_config,
                    ThresholdAvail=threshold_avail,
                    ThresholdTot=threshold_tot,
                    Configs_Nband=configs_n_band,
                    Configs_NlayerMax=configs_n_layer_max,
                    Configs_NTRX=configs_n_trx,
                    Configs_PTXperPA=configs_p_tx_per_pa)
        # With an additional deep sleep strategy
        if strategy.endswith("deep"):
            return _add_deep_sleep(pss_base)
        return pss_base


def set_fixed_pss_params(bs_params: BSparams) -> PSSparams:
    """Set the fixed (hourly) power saving strategy parameters.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.

    Returns
    -------
    PSSparams
        Derived fixed power saving strategy parameters.
    """
    return derive_pss_params(bs_params, bs_params.PSSfixed, bs_params.PSSfixedThreshold,
                             default_threshold=get_default(BSparams, "PSSfixedThreshold"))


def set_dynamic_pss_params(bs_params: BSparams) -> PSSparams:
    """Set the dynamic (per frame) power saving strategy parameters.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters.

    Returns
    -------
    PSSparams
        Derived dynamic power saving strategy parameters.
    """
    return derive_pss_params(bs_params, bs_params.PSSdynamic, bs_params.PSSdynamicThreshold,
                             default_threshold=get_default(BSparams, "PSSdynamicThreshold"))


def apply_active_config(bs_params: BSparams, pss_params: PSSparams, idx: int) -> BSparams:
    """Apply an active configuration to the base station parameters.

    Parameters
    ----------
    bs_params : BSparams
        Base station parameters to update.
    pss_params : PSSparams
        Power saving strategy parameters listing all possible active configurations.
    idx : int
        Index of the active configuration in `pss_params` to apply to `bs_params`.

    Returns
    -------
    BSparams
        A new instance of `bs_params`, with the selected active configuration applied to the
        relevant parameters; all other parameters unchanged.
    """

    return replace(
        bs_params,
        Nband_act=int(pss_params.Configs_Nband[idx]),
        NlayerMax_act=pss_params.Configs_NlayerMax[idx, :],
        NTRX_act=pss_params.Configs_NTRX[idx, :],
        PTXperPA_full=pss_params.Configs_PTXperPA[idx, :],
    )
