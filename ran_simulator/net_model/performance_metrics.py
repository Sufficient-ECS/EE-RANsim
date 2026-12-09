"""Performance metrics for the Monte-Carlo simulation."""

import warnings

import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.special import ndtri

from ..bs_power_model import POWER_COMPONENTS
from .data_structures import Metric, PerfData, BSstate, BSperf

__all__ = ["UE_SCHEDULED_MAX_PERCENTILE", "THROUGHPUT_PERCENTILES",
           "net_performance_initialization", "net_performance_accumulation",
           "net_performance_estimation", "net_performance_smoothing"]


# Percentile estimating the maximum number of scheduled users
UE_SCHEDULED_MAX_PERCENTILE: int = 95
# Percentiles of the throughput metrics
THROUGHPUT_PERCENTILES: tuple[int, ...] = (5, 50, 95)


def _new_metric(shape: tuple[int, int], dtype: type = float) -> Metric:
    """Build a `Metric` of `(n_frame_max, n_activity_ratio)` shape, NaN-filled for `dtype` float,
    `None`-filled for `dtype` object."""
    return Metric(all=np.empty(shape, dtype=object) if dtype is object else np.full(shape, np.nan))


def net_performance_initialization(activity_ratios: np.ndarray, n_frame_max: int, n_band: int,
    n_cat: int) -> PerfData:
    """Initialize the performance metric accumulator.

    Pre-allocate NaN-filled arrays for every performance metric, to be filled in progressively by
    `net_performance_accumulation`.

    Parameters
    ----------
    activity_ratios : np.ndarray
        Input sweep of user activity ratios.
    n_frame_max : int
        Maximum number of frame realizations per activity ratio.
    n_band : int
        Number of frequency bands.
    n_cat : int
        Number of user categories.

    Returns
    -------
    PerfData
        Initialized performance metric accumulator.
    """

    shape = (n_frame_max, len(activity_ratios))

    return PerfData(
        ue_activity_ratio_input=activity_ratios,
        ue_activity_ratio=_new_metric(shape),
        bs_volume=_new_metric(shape),
        ue_volume=_new_metric(shape),
        ue_volume_band=[_new_metric(shape) for _ in range(n_band)],
        ue_volume_cat=[_new_metric(shape) for _ in range(n_cat)],
        bs_load=_new_metric(shape),
        bs_availability=_new_metric(shape),
        bs_load_tot=_new_metric(shape),
        ue_scheduled=_new_metric(shape, dtype=object),
        ue_scheduled_max=Metric(all=None),
        bs_coverage=_new_metric(shape, dtype=object),
        bs_coverage_band=[_new_metric(shape, dtype=object) for _ in range(n_band)],
        bs_coverage_cat=[_new_metric(shape, dtype=object) for _ in range(n_cat)],
        ue_throughput=_new_metric(shape, dtype=object),
        ue_throughput_band=[_new_metric(shape, dtype=object) for _ in range(n_band)],
        ue_throughput_cat=[_new_metric(shape, dtype=object) for _ in range(n_cat)],
        ue_throughput_pctl=[Metric(all=None) for _ in THROUGHPUT_PERCENTILES],
        bs_power=_new_metric(shape),
        bs_power_comp=[_new_metric(shape) for _ in POWER_COMPONENTS],
        bs_power_band=[_new_metric(shape) for _ in range(n_band)],
    )


def net_performance_accumulation(perf_data: PerfData, bs_state: BSstate, bs_perf: BSperf,
    category_dist: np.ndarray, i: int, j: int) -> PerfData:
    """Store every performance metric of one frame realization into the metric accumulator at
    position `(i, j)` (i.e., as the `i`-th realization for the `j`-th user activity ratio).

    Without any user connected to the base station, the user activity ratio and the traffic volumes
    per user are NaN. For the number of scheduled users, coverage and throughput metrics, the
    samples of the realization are stored instead of their average (i.e., the number of scheduled
    users and boolean coverage of the active pairs, and the throughputs of the covered pairs),
    possibly empty.

    Parameters
    ----------
    perf_data : PerfData
        Performance metric accumulator, updated in place.
    bs_state : BSstate
        State of the central base station for the frame realization.
    bs_perf : BSperf
        Performance of the central base station for the frame realization.
    category_dist : np.ndarray
        Share of each user category among the users, shape `(n_cat,)`.
    i : int
        Index of the frame realization for the user activity ratio.
    j : int
        Index of the user activity ratio in the sweep.

    Returns
    -------
    PerfData
        Same `perf_data` instance, with the metrics of the frame realization recorded at `(i, j)`.
    """

    # Number of connected users
    n_ue_connected = np.float64(bs_state.n_ue_connected)

    # Throughput per subframe
    ue_category = bs_perf.category
    ue_throughput_band = bs_perf.throughput_band
    ue_throughput = ue_throughput_band.sum(axis=1)
    bs_throughput = np.nansum(ue_throughput, axis=0)
    bs_throughput_band = np.nansum(ue_throughput_band, axis=0)

    # Active (user, subframe) pairs
    is_ue_active = bs_state.is_ue_active_sf
    ue_throughput_active = ue_throughput[is_ue_active]
    is_ue_covered = ue_throughput_active > 0
    ue_throughput_covered = ue_throughput_active[is_ue_covered]
    ue_throughput_band_active = ue_throughput_band.transpose(0, 2, 1)[is_ue_active]  # shape (n_active_pair, n_band)
    ue_category_active = np.broadcast_to(ue_category[:, None], is_ue_active.shape)[is_ue_active]

    with np.errstate(invalid="ignore", divide="ignore"):
        # User activity
        n_ue_active_sect = bs_state.n_ue_active_sect_sf
        perf_data.ue_activity_ratio.all[i, j] = np.mean(n_ue_active_sect.sum(axis=0)) / n_ue_connected
        # Traffic volume
        perf_data.bs_volume.all[i, j] = np.mean(bs_throughput) * 3600 / 8
        perf_data.ue_volume.all[i, j] = perf_data.bs_volume.all[i, j] / n_ue_connected
        for k, metric in enumerate(perf_data.ue_volume_band):
            metric.all[i, j] = np.mean(bs_throughput_band[k, :]) * 3600 / 8 / n_ue_connected
        for k, metric in enumerate(perf_data.ue_volume_cat):
            bs_throughput_cat = np.nansum(ue_throughput[ue_category == k], axis=0)
            metric.all[i, j] = np.mean(bs_throughput_cat) * 3600 / 8 / (n_ue_connected * category_dist[k])
    # QoS metrics
    perf_data.bs_load.all[i, j] = np.mean(bs_state.load_sf)
    perf_data.bs_availability.all[i, j] = bs_perf.availability
    perf_data.bs_load_tot.all[i, j] = perf_data.bs_load.all[i, j] * bs_perf.availability
    perf_data.ue_scheduled.all[i, j] = n_ue_active_sect[n_ue_active_sect > 0]
    perf_data.bs_coverage.all[i, j] = is_ue_covered
    for k, metric in enumerate(perf_data.bs_coverage_band):
        is_ue_covered_band = ue_throughput_band_active[:, k] > 0
        metric.all[i, j] = is_ue_covered_band
    for k, metric in enumerate(perf_data.bs_coverage_cat):
        is_cat = ue_category_active == k
        metric.all[i, j] = is_ue_covered[is_cat]
    perf_data.ue_throughput.all[i, j] = ue_throughput_covered
    for k, metric in enumerate(perf_data.ue_throughput_band):
        is_ue_covered_band = ue_throughput_band_active[:, k] > 0
        metric.all[i, j] = ue_throughput_band_active[is_ue_covered_band, k]
    for k, metric in enumerate(perf_data.ue_throughput_cat):
        is_cat = ue_category_active == k
        metric.all[i, j] = ue_throughput_active[is_cat & is_ue_covered]
    # Power consumption
    perf_data.bs_power.all[i, j] = np.mean(bs_perf.power_total)
    for k, metric in enumerate(perf_data.bs_power_comp):
        metric.all[i, j] = np.mean(bs_perf.power_breakdown[:, k, :].sum(axis=0))
    for k, metric in enumerate(perf_data.bs_power_band):
        metric.all[i, j] = np.mean(bs_perf.power_breakdown[k, :, :].sum(axis=0))

    return perf_data


def _avg_metric(metric: Metric, origin_start: bool = False) -> None:
    """Average `metric.all` over the realizations (ignoring NaNs), with the standard error of the
    average (NaN with fewer than 2 realizations). If `origin_start` is True, the zero user activity
    ratio is set to 0."""
    start = 1 if origin_start else 0
    values = metric.all[:, start:]
    n_values = np.sum(~np.isnan(values), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        est = np.nanmean(values, axis=0)
        se = np.nanstd(values, axis=0, ddof=1) / np.sqrt(n_values)
    se = np.where(n_values >= 2, se, np.nan)
    if origin_start:
        est = np.concatenate(([0.0], est))
        se = np.concatenate(([np.nan], se))
    metric.est = est
    metric.se = se


def _clustered_se(sums: np.ndarray, counts: np.ndarray, ratio: float) -> float:
    """Standard error of a ratio estimate `sum(sums) / sum(counts)` with samples clustered by
    realization (NaN with fewer than 2 realizations holding samples)."""
    has_samples = counts > 0
    n_cluster = np.count_nonzero(has_samples)
    if n_cluster < 2:
        return np.nan
    residuals = sums[has_samples] - ratio * counts[has_samples]
    return float(np.sqrt(n_cluster / (n_cluster - 1) * np.sum(residuals**2)) / np.sum(counts))


def _pooled_avg_metric(metric: Metric) -> None:
    """Average the samples of `metric.all` pooled across the realizations, for each user activity
    ratio, with the standard error of the average clustered by realization (both NaN without any
    sample)."""
    n_activity_ratio = metric.all.shape[1]
    est, se = np.full(n_activity_ratio, np.nan), np.full(n_activity_ratio, np.nan)
    for j in range(n_activity_ratio):
        clusters = [np.asarray(samples, dtype=float) for samples in metric.all[:, j] if samples is not None]
        counts = np.array([samples.size for samples in clusters], dtype=float)
        if np.sum(counts) == 0:
            continue
        sums = np.array([samples.sum() for samples in clusters])
        est[j] = np.mean(np.concatenate(clusters))
        se[j] = _clustered_se(sums, counts, est[j])
    metric.est = est
    metric.se = se


def _pooled_pctl_metric(metric: Metric, samples_metric: Metric, q: float) -> None:
    """Estimate `metric` as the percentile `q` of the samples of `samples_metric.all` pooled across
    the realizations, for each user activity ratio, with its standard error (both NaN without any
    sample)."""
    n_activity_ratio = samples_metric.all.shape[1]
    est, se = np.full(n_activity_ratio, np.nan), np.full(n_activity_ratio, np.nan)
    p = q / 100
    z = ndtri(p)
    for j in range(n_activity_ratio):
        clusters = [np.asarray(samples, dtype=float) for samples in samples_metric.all[:, j] if samples is not None]
        pooled = np.concatenate(clusters) if clusters else np.empty(0)
        if pooled.size == 0:
            continue
        est[j] = np.percentile(pooled, q, method="hazen")
        # Clustered standard error of the share of samples below the percentile
        counts = np.array([samples.size for samples in clusters], dtype=float)
        below = np.array([np.count_nonzero(samples <= est[j]) for samples in clusters], dtype=float)
        se_share = _clustered_se(below, counts, np.sum(below) / pooled.size)
        # Inverse of the probability density at the percentile
        bandwidth = pooled.size ** (-1 / 3) * ndtri(0.975) ** (2 / 3) * (1.5 * np.exp(-z**2) / (2 * np.pi) / (2 * z**2 + 1)) ** (1 / 3)
        p_low, p_high = max(p - bandwidth, 0.0), min(p + bandwidth, 1.0)
        q_low, q_high = np.percentile(pooled, [100 * p_low, 100 * p_high], method="hazen")
        se[j] = se_share * (q_high - q_low) / (p_high - p_low)
    metric.est = est
    metric.se = se


def net_performance_estimation(perf_data: PerfData) -> PerfData:
    """Estimate the average performance metrics for each user activity ratio based on frame
    realization data, with their standard errors.

    Average the realizations, ignoring NaNs for user activity ratios that simulate fewer
    realizations than the maximum of `NframeRange`. The number of scheduled users, coverage and
    throughput metrics are instead computed from the samples pooled across realizations, and are NaN
    without any sample (i.e., without any load for the number of scheduled users, without any active
    user for the coverage, without any covered user for the throughput). The standard errors account
    for the correlation of the samples within a realization (i.e., clustered by realization), and
    are NaN with fewer than 2 realizations.

    Parameters
    ----------
    perf_data : PerfData
        Performance metric accumulator (as filled in by `net_performance_accumulation`).

    Returns
    -------
    PerfData
        Same `perf_data` instance with every average metric computed.
    """

    # Average user activity
    _avg_metric(perf_data.ue_activity_ratio, origin_start=True)
    # Average traffic volume
    _avg_metric(perf_data.bs_volume, origin_start=True)
    _avg_metric(perf_data.ue_volume, origin_start=True)
    for metric in perf_data.ue_volume_band:
        _avg_metric(metric, origin_start=True)
    for metric in perf_data.ue_volume_cat:
        _avg_metric(metric, origin_start=True)
    # Average QoS metrics
    _avg_metric(perf_data.bs_load)
    _avg_metric(perf_data.bs_availability)
    _avg_metric(perf_data.bs_load_tot)
    _pooled_avg_metric(perf_data.ue_scheduled)
    _pooled_pctl_metric(perf_data.ue_scheduled_max, perf_data.ue_scheduled, UE_SCHEDULED_MAX_PERCENTILE)
    _pooled_avg_metric(perf_data.bs_coverage)
    for metric in perf_data.bs_coverage_band:
        _pooled_avg_metric(metric)
    for metric in perf_data.bs_coverage_cat:
        _pooled_avg_metric(metric)
    _pooled_avg_metric(perf_data.ue_throughput)
    for metric in perf_data.ue_throughput_band:
        _pooled_avg_metric(metric)
    for metric in perf_data.ue_throughput_cat:
        _pooled_avg_metric(metric)
    for metric, q in zip(perf_data.ue_throughput_pctl, THROUGHPUT_PERCENTILES):
        _pooled_pctl_metric(metric, perf_data.ue_throughput, q)
    # Average power consumption
    _avg_metric(perf_data.bs_power)
    for metric in perf_data.bs_power_comp:
        _avg_metric(metric)
    for metric in perf_data.bs_power_band:
        _avg_metric(metric)

    return perf_data


def _smooth_metric(metric: Metric, x: np.ndarray, smoothing: float, upper_bound: float = np.inf) -> None:
    """Smooth the estimates of `metric` across the user activity ratios as a function of `x`,
    bounded to [0, `upper_bound`]."""
    est, se = metric.est[1:], metric.se[1:]
    fit = est.copy()
    is_defined = ~np.isnan(est)
    n_defined = np.count_nonzero(is_defined)
    se_def = se[is_defined]
    is_valid_se = np.isfinite(se_def) & (se_def > 0)
    if smoothing > 0 and n_defined >= 5 and np.any(is_valid_se):
        x_def, est_def = x[is_defined], est[is_defined]
        se_def = np.where(is_valid_se, se_def, np.median(se_def[is_valid_se]))
        weights = se_def ** -2.0
        fit_def = est_def
        SMOOTHING_LAMBDAS = np.logspace(-8, 4, 61)
        for lam in SMOOTHING_LAMBDAS:
            candidate = make_smoothing_spline(x_def, est_def, w=weights / np.mean(weights), lam=lam)(x_def)
            if np.sum(weights * (candidate - est_def) ** 2) > smoothing * n_defined:
                break
            fit_def = candidate
        fit[is_defined] = fit_def
    metric.fit = np.clip(np.concatenate((metric.est[:1], fit)), 0.0, upper_bound)


def _strictly_increasing(values: np.ndarray) -> np.ndarray:
    """Raise each value to slightly above the previous one where needed, so that `values` is
    strictly increasing."""
    values = values.copy()
    step = 1e-9 * np.nanmax(np.abs(values))
    for j in range(1, values.size):
        values[j] = max(values[j], values[j - 1] + step)
    return values


def _rescale_metric(total: Metric, parts: list[Metric]) -> None:
    """Rescale the smoothed estimates of `parts` by a common factor per user activity ratio, so that
    they add up to the smoothed estimate of `total`."""
    fit_sum = np.sum([metric.fit for metric in parts], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = total.fit / fit_sum
    scale = np.where(np.isfinite(scale), scale, 1.0)
    for metric in parts:
        metric.fit = metric.fit * scale


def net_performance_smoothing(perf_data: PerfData, n_ue_sect: float, model_smoothing: float) -> PerfData:
    """Smooth the performance metric estimates across the sweep of user activity ratios.

    Each metric is smoothed by a spline weighted by the inverse squared standard errors of its
    estimates, as a function of the expected share of loaded sectors
    `1 - exp(-activity_ratio * n_ue_sect)`. The smoothing remains consistent with the Monte-Carlo
    noise, and the zero user activity ratio is unchanged. The load relative to the total resources
    is derived from the smoothed load rather than smoothed on its own. The smoothed estimates are
    bounded to their physical range, and the user activity ratio, load and volume served per user
    are kept strictly increasing for the interpolation of the forward and inverse models. The
    smoothed volumes served per user per band, and the smoothed power consumptions per component and
    per band, are finally rescaled to add up to the smoothed totals.

    Parameters
    ----------
    perf_data : PerfData
        Performance metric accumulator (as produced by `net_performance_estimation`).
    n_ue_sect : float
        Expected number of users connected to a sector, in #.
    model_smoothing : float
        Model smoothing level, between 0 (no smoothing) and 1.

    Returns
    -------
    PerfData
        Same `perf_data` instance with every smoothed estimate computed.
    """

    # Smoothing coordinate
    activity_ratios = perf_data.ue_activity_ratio_input[1:]
    x = -np.expm1(-activity_ratios * n_ue_sect)
    if np.any(np.diff(x) <= 0):
        x = np.log10(activity_ratios)

    # Smoothed user activity
    _smooth_metric(perf_data.ue_activity_ratio, x, model_smoothing)
    # Smoothed traffic volume
    _smooth_metric(perf_data.bs_volume, x, model_smoothing)
    _smooth_metric(perf_data.ue_volume, x, model_smoothing)
    for metric in perf_data.ue_volume_band:
        _smooth_metric(metric, x, model_smoothing)
    for metric in perf_data.ue_volume_cat:
        _smooth_metric(metric, x, model_smoothing)
    # Smoothed QoS metrics
    _smooth_metric(perf_data.bs_load, x, model_smoothing)
    _smooth_metric(perf_data.bs_availability, x, model_smoothing, upper_bound=1.0)
    _smooth_metric(perf_data.ue_scheduled, x, model_smoothing)
    _smooth_metric(perf_data.ue_scheduled_max, x, model_smoothing)
    _smooth_metric(perf_data.bs_coverage, x, model_smoothing, upper_bound=1.0)
    for metric in perf_data.bs_coverage_band:
        _smooth_metric(metric, x, model_smoothing, upper_bound=1.0)
    for metric in perf_data.bs_coverage_cat:
        _smooth_metric(metric, x, model_smoothing, upper_bound=1.0)
    _smooth_metric(perf_data.ue_throughput, x, model_smoothing)
    for metric in perf_data.ue_throughput_band:
        _smooth_metric(metric, x, model_smoothing)
    for metric in perf_data.ue_throughput_cat:
        _smooth_metric(metric, x, model_smoothing)
    for metric in perf_data.ue_throughput_pctl:
        _smooth_metric(metric, x, model_smoothing)
    # Smoothed power consumption
    _smooth_metric(perf_data.bs_power, x, model_smoothing)
    for metric in perf_data.bs_power_comp:
        _smooth_metric(metric, x, model_smoothing)
    for metric in perf_data.bs_power_band:
        _smooth_metric(metric, x, model_smoothing)

    # Interpolation domains of the models
    perf_data.ue_activity_ratio.fit = _strictly_increasing(perf_data.ue_activity_ratio.fit)
    perf_data.bs_load.fit = _strictly_increasing(perf_data.bs_load.fit)
    perf_data.ue_volume.fit = _strictly_increasing(perf_data.ue_volume.fit)

    # Additivity of the breakdowns
    _rescale_metric(perf_data.ue_volume, perf_data.ue_volume_band)
    _rescale_metric(perf_data.bs_power, perf_data.bs_power_comp)
    _rescale_metric(perf_data.bs_power, perf_data.bs_power_band)

    # Load relative to the total resources
    if model_smoothing == 0:
        perf_data.bs_load_tot.fit = perf_data.bs_load_tot.est.copy()
    else:
        load_tot_est = perf_data.bs_load_tot.est
        load_est = perf_data.bs_load.est
        load_fit = perf_data.bs_load.fit
        with np.errstate(invalid="ignore", divide="ignore"):
            load_share = load_tot_est / load_est
        perf_data.bs_load_tot.fit = np.where(load_est > 0, load_fit * load_share, load_tot_est)

    return perf_data
