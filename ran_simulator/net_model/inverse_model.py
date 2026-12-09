"""Hourly inverse model computation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from ..params import SIMUparams
from ..bs_power_model import POWER_COMPONENTS
from .data_structures import Interpolant, ForwardModel, InverseModel
from .performance_metrics import THROUGHPUT_PERCENTILES
from .power_savings import PSSparams

__all__ = ["Volume", "QoS", "Energy", "net_inverse_model_construction", "net_hourly_inverse_assessment"]


@dataclass(frozen=True, eq=False)
class Volume:
    """Hourly downlink data traffic volume served per user.

    Attributes
    ----------
    total : pd.DataFrame
        Total downlink data traffic volume served per user (columns: `total`), shape `(n_hour, 1)`,
        in MB.
    per_band : pd.DataFrame
        Downlink data traffic volume served per user per band (columns: `band`, starting at 0),
        shape `(n_hour, n_band)`, in MB.
    per_category : pd.DataFrame
        Downlink data traffic volume served per user category (columns: `category`, starting at 0),
        shape `(n_hour, n_cat)`, in MB.
    """

    total: pd.DataFrame
    per_band: pd.DataFrame
    per_category: pd.DataFrame


@dataclass(frozen=True, eq=False)
class QoS:
    """Hourly quality of service metrics.

    Attributes
    ----------
    resources : pd.DataFrame
        Average downlink physical resource use (columns: `use`: `availability`, `load_available`,
        `load_total`), shape `(n_hour, 3)`.
    coverage : pd.DataFrame
        Overall downlink coverage ratio (columns: `overall`), shape `(n_hour, 1)`.
    coverage_per_band : pd.DataFrame
        Downlink coverage ratio per band (columns: `band`, starting at 0), shape `(n_hour, n_band)`.
    coverage_per_category : pd.DataFrame
        Downlink coverage ratio per user category (columns: `category`, starting at 0), shape
        `(n_hour, n_cat)`.
    throughput : pd.DataFrame
        Downlink throughput per user (columns: `statistic`: `mean`, `p<q>` for each `q` in
        `THROUGHPUT_PERCENTILES`), shape `(n_hour, 1 + n_pctl)`, in Mbps.
    throughput_per_band : pd.DataFrame
        Average downlink throughput per user covered on the band (columns: `band`, starting at 0),
        shape `(n_hour, n_band)`, in Mbps.
    throughput_per_category : pd.DataFrame
        Average downlink throughput per covered user of the category (columns: `category`, starting
        at 0), shape `(n_hour, n_cat)`, in Mbps.
    """

    resources: pd.DataFrame
    coverage: pd.DataFrame
    coverage_per_band: pd.DataFrame
    coverage_per_category: pd.DataFrame
    throughput: pd.DataFrame
    throughput_per_band: pd.DataFrame
    throughput_per_category: pd.DataFrame


@dataclass(frozen=True, eq=False)
class Energy:
    """Hourly energy consumption per base station.

    Attributes
    ----------
    total : pd.DataFrame
        Total energy consumption (columns: `total`), shape `(n_hour, 1)`, in Wh.
    per_component : pd.DataFrame
        Energy consumption per component (columns: `component`: `POWER_COMPONENTS`), shape
        `(n_hour, n_comp)`, in Wh.
    per_band : pd.DataFrame
        Energy consumption per band (columns: `band`, starting at 0), shape `(n_hour, n_band)`, in
        Wh.
    """

    total: pd.DataFrame
    per_component: pd.DataFrame
    per_band: pd.DataFrame


def _reproject(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """Re-interpolate `y(x)` onto a new domain `x_new` (PCHIP, no extrapolation), ignoring undefined
    values of `y` (NaN everywhere with fewer than 2 defined values)."""
    is_defined = ~np.isnan(y)
    if np.count_nonzero(is_defined) < 2:
        return np.full(np.shape(x_new), np.nan)
    return PchipInterpolator(x[is_defined], y[is_defined], extrapolate=False)(x_new)


def _rescale_to_total(parts: list[np.ndarray], total: np.ndarray) -> list[np.ndarray]:
    """Rescale `parts` by a common factor at each point, so that they add up to `total`."""
    part_sum = np.sum(parts, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = total / part_sum
    scale = np.where(np.isfinite(scale), scale, 1.0)
    return [values * scale for values in parts]


def _select_active_config(bs_load_avail_reprojected: np.ndarray, threshold_avail: np.ndarray) -> np.ndarray:
    """Select the active configuration index throughout the common domain."""
    n_config, n_interp = bs_load_avail_reprojected.shape
    threshold = np.nan_to_num(threshold_avail, nan=0.0)
    is_config = np.vstack([bs_load_avail_reprojected[:-1] <= threshold[:, None], np.full((1, n_interp), True)])
    return np.maximum.accumulate(np.argmax(is_config, axis=0))


def _new_interpolant(x: np.ndarray, y: np.ndarray) -> Interpolant:
    """Build an `Interpolant` from `x`/`y`, without extrapolation outside the range of the defined
    values of `y` (NaN everywhere with fewer than 2 defined values)."""
    is_defined = ~np.isnan(y)
    if np.count_nonzero(is_defined) < 2:
        return Interpolant(x=x, y=y, fun=lambda x_query: np.full(np.shape(x_query), np.nan))
    return Interpolant(x=x, y=y, fun=PchipInterpolator(x[is_defined], y[is_defined], extrapolate=False))


def net_inverse_model_construction(forward_models: list[ForwardModel], fixed_pss_params: PSSparams,
    simu_params: SIMUparams) -> InverseModel:
    """Transform a set of hourly forward models into a single hourly inverse model as a function of
    downlink data traffic volume served per user.

    Reproject every performance metric of each active base station configuration onto a common axis
    representing the full achievable range of downlink data traffic volume served per user. Then,
    select the appropriate active configuration in increasing order of available capacity, each
    configuration remaining selected as long as its load relative to its active resources does not
    exceed the activation threshold `ThresholdAvail` (zero load for deep sleep). Multiple hourly
    forward models are needed to simulate a fixed power saving strategy. The quality of service
    metrics per user category or per band may be undefined over part of the domain, and are only
    interpolated between their defined values. The volumes per band, and the energy consumptions per
    component and per band, are rescaled to add up to the total volume and energy consumption across
    the common domain.

    Parameters
    ----------
    forward_models : list of ForwardModel
        Hourly forward model for each active configuration (as produced by
        `net_hourly_forward_model`).
    fixed_pss_params : PSSparams
        Fixed power saving strategy parameters.
    simu_params : SIMUparams
        Simulation parameters.

    Returns
    -------
    InverseModel
        Hourly inverse model for the complete base station configuration.

    Raises
    ------
    ValueError
        If the quality of service metrics are undefined over part of the simulated data traffic
        volume range.
    """

    # System configuration
    threshold_avail = fixed_pss_params.ThresholdAvail
    n_band_configs = fixed_pss_params.Configs_Nband
    n_interp = simu_params.Ninterp
    n_config = len(forward_models)
    n_band = len(forward_models[0].ue_volume_band)
    n_cat = len(forward_models[0].bs_coverage_cat)
    n_pctl = len(forward_models[0].ue_throughput_pctl)
    n_comp = len(forward_models[0].bs_power_comp)

    # Common domain
    ue_volume_domain = np.linspace(0.0, np.max(forward_models[-1].ue_volume.y), n_interp)

    # Reproject performance metrics onto the common domain
    ue_volume_band_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_band)]
    ue_volume_cat_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_cat)]
    bs_availability_reprojected = np.full((n_config, n_interp), np.nan)
    bs_load_avail_reprojected = np.full((n_config, n_interp), np.nan)
    bs_load_tot_reprojected = np.full((n_config, n_interp), np.nan)
    bs_coverage_reprojected = np.full((n_config, n_interp), np.nan)
    bs_coverage_band_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_band)]
    bs_coverage_cat_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_cat)]
    ue_throughput_reprojected = np.full((n_config, n_interp), np.nan)
    ue_throughput_band_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_band)]
    ue_throughput_cat_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_cat)]
    ue_throughput_pctl_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_pctl)]
    bs_energy_reprojected = np.full((n_config, n_interp), np.nan)
    bs_energy_comp_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_comp)]
    bs_energy_band_reprojected = [np.full((n_config, n_interp), np.nan) for _ in range(n_band)]
    for i, model in enumerate(forward_models):  # for each active configuration
        # Deep sleep, for which the domain collapses to a single point
        if n_band_configs[i] == 0:
            for k in range(n_band):
                ue_volume_band_reprojected[k][i, 0] = model.ue_volume_band[k].y[0]
            for k in range(n_cat):
                ue_volume_cat_reprojected[k][i, 0] = model.ue_volume_cat[k].y[0]
            bs_availability_reprojected[i, 0] = model.bs_availability.y[0]
            bs_load_avail_reprojected[i, 0] = model.bs_load.y[0]
            bs_load_tot_reprojected[i, 0] = model.bs_load_tot.y[0]
            bs_energy_reprojected[i, 0] = model.bs_power.y[0]
            for k in range(n_comp):
                bs_energy_comp_reprojected[k][i, 0] = model.bs_power_comp[k].y[0]
            for k in range(n_band):
                bs_energy_band_reprojected[k][i, 0] = model.bs_power_band[k].y[0]
            continue
        # Specific load domain of this configuration
        bs_load_domain = np.linspace(0.0, model.ue_volume.x[-1], n_interp)
        # Corresponding hourly traffic volume
        ue_volume = model.ue_volume.fun(bs_load_domain)
        ue_volume[-1] = model.ue_volume.y[-1]  # exact node value for PCHIP
        idx_start = int(np.argmax(bs_load_domain >= model.ue_volume.x[1]))
        for k in range(n_band):
            ue_volume_band_reprojected[k][i, :] = _reproject(ue_volume, model.ue_volume_band[k].fun(bs_load_domain), ue_volume_domain)
        for k in range(n_cat):
            ue_volume_cat_reprojected[k][i, :] = _reproject(ue_volume, model.ue_volume_cat[k].fun(bs_load_domain), ue_volume_domain)
        # Corresponding hourly QoS metrics
        bs_availability_reprojected[i, :] = _reproject(ue_volume, model.bs_availability.fun(bs_load_domain), ue_volume_domain)
        bs_load_avail_reprojected[i, :] = _reproject(ue_volume, bs_load_domain, ue_volume_domain)
        bs_load_tot_reprojected[i, :] = _reproject(ue_volume, model.bs_load_tot.fun(bs_load_domain), ue_volume_domain)
        bs_coverage_reprojected[i, :] = _reproject(ue_volume[idx_start:], model.bs_coverage.fun(bs_load_domain)[idx_start:], ue_volume_domain)
        for k in range(n_band):
            bs_coverage_band_reprojected[k][i, :] = _reproject(ue_volume[idx_start:], model.bs_coverage_band[k].fun(bs_load_domain)[idx_start:], ue_volume_domain)
        for k in range(n_cat):
            bs_coverage_cat_reprojected[k][i, :] = _reproject(ue_volume[idx_start:], model.bs_coverage_cat[k].fun(bs_load_domain)[idx_start:], ue_volume_domain)
        ue_throughput_reprojected[i, :] = _reproject(ue_volume[idx_start:], model.ue_throughput.fun(bs_load_domain)[idx_start:], ue_volume_domain)
        for k in range(n_band):
            ue_throughput_band_reprojected[k][i, :] = _reproject(ue_volume[idx_start:], model.ue_throughput_band[k].fun(bs_load_domain)[idx_start:], ue_volume_domain)
        for k in range(n_cat):
            ue_throughput_cat_reprojected[k][i, :] = _reproject(ue_volume[idx_start:], model.ue_throughput_cat[k].fun(bs_load_domain)[idx_start:], ue_volume_domain)
        for k in range(n_pctl):
            ue_throughput_pctl_reprojected[k][i, :] = _reproject(ue_volume[idx_start:], model.ue_throughput_pctl[k].fun(bs_load_domain)[idx_start:], ue_volume_domain)
        # Corresponding hourly energy consumption
        bs_energy_reprojected[i, :] = _reproject(ue_volume, model.bs_power.fun(bs_load_domain), ue_volume_domain)
        for k in range(n_comp):
            bs_energy_comp_reprojected[k][i, :] = _reproject(ue_volume, model.bs_power_comp[k].fun(bs_load_domain), ue_volume_domain)
        for k in range(n_band):
            bs_energy_band_reprojected[k][i, :] = _reproject(ue_volume, model.bs_power_band[k].fun(bs_load_domain), ue_volume_domain)

    # Select the active configuration
    config_idx = _select_active_config(bs_load_avail_reprojected, threshold_avail)
    cols = np.arange(n_interp)
    ue_volume_band_selected = [values[config_idx, cols] for values in ue_volume_band_reprojected]
    ue_volume_cat_selected = [values[config_idx, cols] for values in ue_volume_cat_reprojected]
    bs_availability_selected = bs_availability_reprojected[config_idx, cols]
    bs_load_avail_selected = bs_load_avail_reprojected[config_idx, cols]
    bs_load_tot_selected = bs_load_tot_reprojected[config_idx, cols]
    bs_coverage_selected = bs_coverage_reprojected[config_idx, cols]
    bs_coverage_band_selected = [values[config_idx, cols] for values in bs_coverage_band_reprojected]
    bs_coverage_cat_selected = [values[config_idx, cols] for values in bs_coverage_cat_reprojected]
    ue_throughput_selected = ue_throughput_reprojected[config_idx, cols]
    ue_throughput_band_selected = [values[config_idx, cols] for values in ue_throughput_band_reprojected]
    ue_throughput_cat_selected = [values[config_idx, cols] for values in ue_throughput_cat_reprojected]
    ue_throughput_pctl_selected = [values[config_idx, cols] for values in ue_throughput_pctl_reprojected]
    bs_energy_selected = bs_energy_reprojected[config_idx, cols]
    bs_energy_comp_selected = [values[config_idx, cols] for values in bs_energy_comp_reprojected]
    bs_energy_band_selected = [values[config_idx, cols] for values in bs_energy_band_reprojected]

    # Additivity of the breakdowns
    ue_volume_band_selected = _rescale_to_total(ue_volume_band_selected, ue_volume_domain)
    bs_energy_comp_selected = _rescale_to_total(bs_energy_comp_selected, bs_energy_selected)
    bs_energy_band_selected = _rescale_to_total(bs_energy_band_selected, bs_energy_selected)

    # Resulting inverse model across the common domain
    is_defined = ~np.isnan(ue_throughput_selected)
    idx_domain_min = int(np.flatnonzero(is_defined)[0])
    if not np.all(is_defined[idx_domain_min:]):
        raise ValueError("Undefined quality of service metrics over part of the simulated data "
                         "traffic volume range. Decrease the lower bound of `LoadRange` to "
                         "simulate lower loads, or increase `PSSfixedThreshold`.")
    domain_range = (float(ue_volume_domain[idx_domain_min]), float(ue_volume_domain[-1]))

    return InverseModel(
        # Model domain
        range=domain_range,
        # Hourly traffic volume
        ue_volume_band=[_new_interpolant(ue_volume_domain, y) for y in ue_volume_band_selected],
        ue_volume_cat=[_new_interpolant(ue_volume_domain, y) for y in ue_volume_cat_selected],
        # Hourly QoS metrics
        bs_availability=_new_interpolant(ue_volume_domain, bs_availability_selected),
        bs_load_avail=_new_interpolant(ue_volume_domain, bs_load_avail_selected),
        bs_load_tot=_new_interpolant(ue_volume_domain, bs_load_tot_selected),
        bs_coverage=_new_interpolant(ue_volume_domain[idx_domain_min:], bs_coverage_selected[idx_domain_min:]),
        bs_coverage_band=[_new_interpolant(ue_volume_domain[idx_domain_min:], y[idx_domain_min:]) for y in bs_coverage_band_selected],
        bs_coverage_cat=[_new_interpolant(ue_volume_domain[idx_domain_min:], y[idx_domain_min:]) for y in bs_coverage_cat_selected],
        ue_throughput=_new_interpolant(ue_volume_domain[idx_domain_min:], ue_throughput_selected[idx_domain_min:]),
        ue_throughput_band=[_new_interpolant(ue_volume_domain[idx_domain_min:], y[idx_domain_min:]) for y in ue_throughput_band_selected],
        ue_throughput_cat=[_new_interpolant(ue_volume_domain[idx_domain_min:], y[idx_domain_min:]) for y in ue_throughput_cat_selected],
        ue_throughput_pctl=[_new_interpolant(ue_volume_domain[idx_domain_min:], y[idx_domain_min:]) for y in ue_throughput_pctl_selected],
        # Hourly energy consumption
        bs_energy=_new_interpolant(ue_volume_domain, bs_energy_selected),
        bs_energy_comp=[_new_interpolant(ue_volume_domain, y) for y in bs_energy_comp_selected],
        bs_energy_band=[_new_interpolant(ue_volume_domain, y) for y in bs_energy_band_selected],
    )


def net_hourly_inverse_assessment(volume_demand: np.ndarray, inverse_model: InverseModel
    ) -> tuple[Volume, QoS, Energy]:
    """Assess the downlink data traffic volume served per user, quality of service metrics, and
    energy consumption for a given downlink data traffic volume demand per user, on an hourly basis.

    Clip the volume demand to the network saturation, then evaluate every performance metric of
    `inverse_model` at the resulting served volume. The coverage and throughput metrics, only
    defined from the lower bound of the model domain, are evaluated at the served volume clipped to
    this lower bound, and are NaN without traffic. The results are returned as labeled tables
    indexed by hour (index `hour`, starting at 0).

    Parameters
    ----------
    volume_demand : np.ndarray
        Hourly downlink data traffic volume demand per user, shape `(n_hour,)`, in MB.
    inverse_model : InverseModel
        Hourly inverse model (as produced by `net_inverse_model_construction`).

    Returns
    -------
    volume : Volume
        Hourly downlink data traffic volume served per user.
    qos : QoS
        Hourly quality of service metrics.
    energy : Energy
        Hourly energy consumption per base station.
    """

    # Network saturation
    volume_served = np.minimum(np.atleast_1d(volume_demand) * 1e6, inverse_model.range[1])
    # Lower-bound clipping for coverage and throughput assessment
    volume_clipped = np.where(volume_served > 0.0, np.maximum(volume_served, inverse_model.range[0]), np.nan)

    # Labels
    hour_idx = pd.Index(np.arange(volume_served.size), name="hour")
    total_idx = pd.Index(["total"])
    band_idx = pd.Index(np.arange(len(inverse_model.ue_volume_band)), name="band")
    cat_idx = pd.Index(np.arange(len(inverse_model.bs_coverage_cat)), name="category")
    comp_idx = pd.Index(POWER_COMPONENTS, name="component")
    res_idx = pd.Index(["availability", "load_available", "load_total"], name="use")
    cov_idx = pd.Index(["overall"])
    thr_idx = pd.Index(["mean"] + [f"p{q}" for q in THROUGHPUT_PERCENTILES], name="statistic")

    # Hourly traffic volume
    volume_total = volume_served[:, None]
    volume_band = [interpolant.fun(volume_served) for interpolant in inverse_model.ue_volume_band]
    volume_cat = [interpolant.fun(volume_served) for interpolant in inverse_model.ue_volume_cat]
    volume = Volume(
        total=pd.DataFrame(volume_total / 1e6, index=hour_idx, columns=total_idx),
        per_band=pd.DataFrame(np.column_stack(volume_band) / 1e6, index=hour_idx, columns=band_idx),
        per_category=pd.DataFrame(np.column_stack(volume_cat) / 1e6, index=hour_idx, columns=cat_idx),
    )

    # Hourly QoS metrics
    bs_availability = inverse_model.bs_availability.fun(volume_served)
    bs_load_avail = inverse_model.bs_load_avail.fun(volume_served)
    bs_load_tot = inverse_model.bs_load_tot.fun(volume_served)
    bs_coverage = inverse_model.bs_coverage.fun(volume_clipped)
    bs_coverage_band = [interpolant.fun(volume_clipped) for interpolant in inverse_model.bs_coverage_band]
    bs_coverage_cat = [interpolant.fun(volume_clipped) for interpolant in inverse_model.bs_coverage_cat]
    ue_throughput = inverse_model.ue_throughput.fun(volume_clipped)
    ue_throughput_band = [interpolant.fun(volume_clipped) for interpolant in inverse_model.ue_throughput_band]
    ue_throughput_cat = [interpolant.fun(volume_clipped) for interpolant in inverse_model.ue_throughput_cat]
    ue_throughput_pctl = [interpolant.fun(volume_clipped) for interpolant in inverse_model.ue_throughput_pctl]
    qos = QoS(
        resources=pd.DataFrame(np.column_stack([bs_availability, bs_load_avail, bs_load_tot]), index=hour_idx, columns=res_idx),
        coverage=pd.DataFrame(bs_coverage, index=hour_idx, columns=cov_idx),
        coverage_per_band=pd.DataFrame(np.column_stack(bs_coverage_band), index=hour_idx, columns=band_idx),
        coverage_per_category=pd.DataFrame(np.column_stack(bs_coverage_cat), index=hour_idx, columns=cat_idx),
        throughput=pd.DataFrame(np.column_stack([ue_throughput] + ue_throughput_pctl) / 1e6, index=hour_idx, columns=thr_idx),
        throughput_per_band=pd.DataFrame(np.column_stack(ue_throughput_band) / 1e6, index=hour_idx, columns=band_idx),
        throughput_per_category=pd.DataFrame(np.column_stack(ue_throughput_cat) / 1e6, index=hour_idx, columns=cat_idx),
    )

    # Hourly energy consumption
    energy_total = inverse_model.bs_energy.fun(volume_served)[:, None]
    energy_comp = [interpolant.fun(volume_served) for interpolant in inverse_model.bs_energy_comp]
    energy_band = [interpolant.fun(volume_served) for interpolant in inverse_model.bs_energy_band]
    energy = Energy(
        total=pd.DataFrame(energy_total, index=hour_idx, columns=total_idx),
        per_component=pd.DataFrame(np.column_stack(energy_comp), index=hour_idx, columns=comp_idx),
        per_band=pd.DataFrame(np.column_stack(energy_band), index=hour_idx, columns=band_idx),
    )

    return volume, qos, energy
