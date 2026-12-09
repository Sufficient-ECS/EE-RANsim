"""Hourly forward model simulation."""

import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..params import NETparams, CHANparams, BSparams, UEparams, TECHparams, SIMUparams
from ..bs_power_model import POWER_COMPONENTS, POWERresults, bs_power_consumption_avg
from ..bs_communication_model import UEcentral, COMMresults, ue_radio_channels, bs_communication_performance
from .data_structures import BSstate, BSperf, Interpolant, PerfData, ForwardModel
from .power_savings import PSSparams, set_dynamic_pss_params, apply_active_config
from .monte_carlo import ue_activity_ratios, net_frame_realizations, net_traffic_model, bs_central_state
from .performance_metrics import (net_performance_initialization, net_performance_accumulation,
                                  net_performance_estimation, net_performance_smoothing)


__all__ = ["net_subframe_forward_assessment", "net_frame_forward_assessment",
           "net_forward_model_construction", "net_hourly_forward_model"]


def net_subframe_forward_assessment(n_ue_active_sect_net: np.ndarray, is_loaded_sect: np.ndarray,
    ue_central: UEcentral, is_ue_active: np.ndarray, chan_params: CHANparams,
    bs_params_dynamic_config: BSparams, ue_params: UEparams, tech_params: TECHparams,
    rng: np.random.Generator | None = None) -> tuple[COMMresults, POWERresults]:
    """Assess the communication performance and power consumption of the central base station for
    one subframe.

    The communication performance of the active users connected to the central base station is
    computed against the interference of all loaded sectors of the network. The power consumption of
    the central base station is computed from the load of its own sectors (load is 1 if the sector
    serves at least one active user, 0 otherwise). For a base station shared by multiple operators,
    the power consumption is given for the entire base station (i.e., for all operators).

    Parameters
    ----------
    n_ue_active_sect_net : np.ndarray
        Number of active users per sector in the network, shape `(n_sect_net,)`, in #.
    is_loaded_sect : np.ndarray
        Boolean load of each sector of the central base station, shape `(n_sect,)`.
    ue_central : UEcentral
        Users connected to the central base station.
    is_ue_active : np.ndarray
        Boolean activity per user connected to the central base station, aligned with `ue_central`,
        shape `(n_ue,)`.
    chan_params : CHANparams
        Channel parameters.
    bs_params_dynamic_config : BSparams
        Base station parameters of the dynamic active configuration for the subframe.
    ue_params : UEparams
        User equipment parameters.
    tech_params : TECHparams
        Technology parameters.
    rng : np.random.Generator, optional
        Random number generator used in the base station communication performance model.

    Returns
    -------
    comm_results : COMMresults
        Communication performance of the central base station.
    power_results : POWERresults
        Power consumption of the central base station.
    """

    # Communication performance
    comm_results = bs_communication_performance(n_ue_active_sect_net, ue_central, is_ue_active,
                   bs_params_dynamic_config, ue_params, chan_params, tech_params, rng)

    # Power consumption
    load_sect = is_loaded_sect.astype(float)
    power_results = bs_power_consumption_avg(load_sect, bs_params_dynamic_config, tech_params)

    return comm_results, power_results


def net_frame_forward_assessment(activity_ratio: float, net_params: NETparams,
    chan_params: CHANparams, bs_params_fixed_config: BSparams, dynamic_pss_params: PSSparams,
    ue_params: UEparams, tech_params: TECHparams, simu_params: SIMUparams,
    rng: np.random.Generator | None = None) -> tuple[BSstate, BSperf]:
    """Simulate one frame realization of the network and assess the performance of the central base
    station in each subframe.

    Users are randomly activated over the network and throughout the frame duration. The dynamic
    power saving strategy then selects the lowest active configuration whose activation threshold is
    not exceeded by the average load of the central base station. Both the load and the thresholds
    are relative to the total resources of the base station. The radio channels, communication
    performance and power consumption of the central base station are then assessed with this
    configuration, in each subframe. The radio channel gains do not depend on the configuration,
    which only sets the bands on which they are computed.

    Throughputs are NaN for inactive users, and 0 for active users that are not covered or not
    served on the band, or when the band is inactive.

    Parameters
    ----------
    activity_ratio : float
        Target ratio of (user, subframe) pairs to mark as active.
    net_params : NETparams
        Network deployment parameters.
    chan_params : CHANparams
        Channel parameters.
    bs_params_fixed_config : BSparams
        Base station parameters of the fixed active configuration for the frame realization.
    dynamic_pss_params : PSSparams
        Dynamic power saving strategy parameters.
    ue_params : UEparams
        User equipment parameters.
    tech_params : TECHparams
        Technology parameters.
    simu_params : SIMUparams
        Simulation parameters.
    rng : np.random.Generator, optional
        Random number generator used for all random draws of the frame realization.

    Returns
    -------
    bs_state : BSstate
        State of the central base station for the frame realization.
    bs_perf : BSperf
        Performance of the central base station for the frame realization.
    """

    # Network state
    net_state = net_traffic_model(activity_ratio, net_params, bs_params_fixed_config, simu_params, rng)
    bs_state = bs_central_state(net_state, bs_params_fixed_config)

    # Apply dynamic power saving strategy
    bw = bs_params_fixed_config.BW * bs_params_fixed_config.TauDL
    res_tot = np.sum(bs_params_fixed_config.NlayerMax * bw)
    res_act = np.sum(bs_params_fixed_config.NlayerMax_act * bw)
    load_tot = np.mean(bs_state.load_sf) * res_act / res_tot
    idx_dynamic_config = int(np.searchsorted(dynamic_pss_params.ThresholdTot, load_tot, side="left"))
    bs_params_dynamic_config = apply_active_config(bs_params_fixed_config, dynamic_pss_params, idx_dynamic_config)
    availability = float(np.sum(bs_params_dynamic_config.NlayerMax_act * bw) / res_tot)

    # Radio channels of active users connected to the central base station
    n_ue_active_sect = bs_state.n_ue_active_sect
    ue_central, _ = ue_radio_channels(n_ue_active_sect, net_params, chan_params,
                    bs_params_dynamic_config, ue_params, tech_params, simu_params, rng)
    ue_category = ue_central.category

    # Per-subframe assessments
    n_band = bs_params_dynamic_config.Nband
    n_ue_active_sect_sf = net_state.n_ue_active_sect_sf
    is_loaded_sect_sf = bs_state.is_loaded_sect_sf
    is_ue_active_sf = bs_state.is_ue_active_sf
    n_ue_active, n_subframe = is_ue_active_sf.shape
    n_comp = len(POWER_COMPONENTS)
    throughput_band = np.full((n_ue_active, n_band, n_subframe), np.nan)
    power_total = np.empty(n_subframe)
    power_breakdown = np.empty((n_band, n_comp, n_subframe))
    for i in range(n_subframe):
        comm_results, power_results = net_subframe_forward_assessment(n_ue_active_sect_sf[:, i],
                                      is_loaded_sect_sf[:, i], ue_central, is_ue_active_sf[:, i],
                                      chan_params, bs_params_dynamic_config, ue_params, tech_params, rng)
        throughput_band[:, :, i] = comm_results.per_band
        power_total[i] = power_results.total
        power_breakdown[:, :, i] = power_results.breakdown
    bs_perf = BSperf(availability=availability, category=ue_category, throughput_band=throughput_band,
              power_total=power_total, power_breakdown=power_breakdown)

    return bs_state, bs_perf


def _new_interpolant(x: np.ndarray, y: np.ndarray) -> Interpolant:
    """Build an `Interpolant` from `x`/`y`, without extrapolation outside the range of `x`."""
    is_defined = ~np.isnan(x) & ~np.isnan(y)
    if np.count_nonzero(is_defined) < 2:
        return Interpolant(x=x, y=y, fun=lambda x_query: np.full(np.shape(x_query), np.nan))
    return Interpolant(x=x, y=y, fun=PchipInterpolator(x[is_defined], y[is_defined], extrapolate=False))


def net_forward_model_construction(perf_data: PerfData) -> ForwardModel:
    """Build the hourly forward model by interpolating the performance metric estimates across the
    load domain.

    Assume that the performance metric estimates from multiple frame realizations are representative
    of the hourly average performance metrics.

    Parameters
    ----------
    perf_data : PerfData
        Performance metric accumulator (as produced by `net_performance_smoothing`).

    Returns
    -------
    ForwardModel
        Hourly forward model for the active base station configuration.
    """

    bs_load = perf_data.bs_load.fit

    return ForwardModel(
        # Hourly UE activity
        ue_activity_ratio=_new_interpolant(perf_data.ue_activity_ratio_input, perf_data.ue_activity_ratio.fit),
        # Hourly traffic volume
        bs_volume=_new_interpolant(bs_load, perf_data.bs_volume.fit),
        ue_volume=_new_interpolant(bs_load, perf_data.ue_volume.fit),
        ue_volume_band=[_new_interpolant(bs_load, metric.fit) for metric in perf_data.ue_volume_band],
        ue_volume_cat=[_new_interpolant(bs_load, metric.fit) for metric in perf_data.ue_volume_cat],
        # Hourly QoS metrics
        bs_load=_new_interpolant(perf_data.ue_activity_ratio.fit, bs_load),
        bs_availability=_new_interpolant(bs_load, perf_data.bs_availability.fit),
        bs_load_tot=_new_interpolant(bs_load, perf_data.bs_load_tot.fit),
        ue_scheduled=_new_interpolant(bs_load, perf_data.ue_scheduled.fit),
        ue_scheduled_max=_new_interpolant(bs_load, perf_data.ue_scheduled_max.fit),
        bs_coverage=_new_interpolant(bs_load[1:], perf_data.bs_coverage.fit[1:]),
        bs_coverage_band=[_new_interpolant(bs_load[1:], metric.fit[1:]) for metric in perf_data.bs_coverage_band],
        bs_coverage_cat=[_new_interpolant(bs_load[1:], metric.fit[1:]) for metric in perf_data.bs_coverage_cat],
        ue_throughput=_new_interpolant(bs_load[1:], perf_data.ue_throughput.fit[1:]),
        ue_throughput_band=[_new_interpolant(bs_load[1:], metric.fit[1:]) for metric in perf_data.ue_throughput_band],
        ue_throughput_cat=[_new_interpolant(bs_load[1:], metric.fit[1:]) for metric in perf_data.ue_throughput_cat],
        ue_throughput_pctl=[_new_interpolant(bs_load[1:], metric.fit[1:]) for metric in perf_data.ue_throughput_pctl],
        # Hourly power consumption
        bs_power=_new_interpolant(bs_load, perf_data.bs_power.fit),
        bs_power_comp=[_new_interpolant(bs_load, metric.fit) for metric in perf_data.bs_power_comp],
        bs_power_band=[_new_interpolant(bs_load, metric.fit) for metric in perf_data.bs_power_band],
    )


def _print_progress(message: str) -> None:
    """Print a time-stamped progress message on the standard error stream."""
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {message}\n")
    sys.stderr.flush()


def _show_progress(n_done: int, n_total: int, time_start: float) -> None:
    """Display a progress bar on the standard error stream, updated in place."""
    width = 32
    ratio = n_done / n_total
    n_filled = round(width * ratio)
    time_elapsed = time.perf_counter() - time_start
    bar = "#" * n_filled + "-" * (width - n_filled)
    sys.stderr.write(f"\r         [{bar}] {ratio:4.0%} | {n_done}/{n_total} realizations | {time_elapsed:.1f} s elapsed")
    if n_done == n_total:
        sys.stderr.write("\n")
    sys.stderr.flush()


def net_hourly_forward_model(net_params: NETparams, chan_params: CHANparams, bs_params: BSparams,
    fixed_pss_params: PSSparams, ue_params: UEparams, tech_params: TECHparams,
    simu_params: SIMUparams) -> tuple[list[ForwardModel], list[PerfData]]:
    """Run the Monte-Carlo simulation and build one hourly forward model per active configuration
    determined by the fixed power saving strategy.

    For each active configuration, multiple frame realizations are simulated across a sweep of user
    activity ratios. The number of realizations for each activity ratio is set to simulate about
    `NactiveSampleTarget` active (user, subframe) samples and a single realization is simulated for
    the zero activity ratio, which is the only one simulated for a deep sleep configuration. The
    performance metrics are then averaged over the realizations, smoothed across the user activity
    ratios, and interpolated across the load domain.

    The random number generator of each active configuration is created from `RandomSeed` and the
    active resources of the configuration, then propagated to every frame realization. A
    configuration shared by several fixed power saving strategies is thus simulated with the same
    random draws, for reproducible results. Progress of the Monte-Carlo simulation is displayed on
    the standard error stream according to `ProgressInfo`: a time-stamped message and progress bar
    for each active configuration with "bar", a time-stamped message for each user activity ratio
    and active configuration with "verbose", or nothing with "no".

    Parameters
    ----------
    net_params : NETparams
        Network deployment parameters.
    chan_params : CHANparams
        Channel parameters.
    bs_params : BSparams
        Base station parameters.
    fixed_pss_params : PSSparams
        Fixed power saving strategy parameters.
    ue_params : UEparams
        User equipment parameters.
    tech_params : TECHparams
        Technology parameters.
    simu_params : SIMUparams
        Simulation parameters.

    Returns
    -------
    forward_models : list of ForwardModel
        Hourly forward model for each active configuration.
    perf_data : list of PerfData
        Performance metric accumulator for each active configuration.
    """

    # User activity ratios
    activity_ratios = ue_activity_ratios(net_params, bs_params, simu_params)
    n_activity_ratio = activity_ratios.size

    # Number of frame realizations per user activity ratio
    n_frame = net_frame_realizations(activity_ratios, net_params, bs_params, simu_params)

    # Seed of the random number generators
    random_seed = simu_params.RandomSeed
    seed_sequence = np.random.SeedSequence(None if random_seed is None else int(random_seed))

    # Hourly forward model for each active configuration
    n_band = bs_params.Nband
    n_cat = ue_params.Ncat
    category_dist = ue_params.CategoryDist
    n_config = fixed_pss_params.Nconfig
    n_band_config = fixed_pss_params.Configs_Nband
    n_layer_max_config = fixed_pss_params.Configs_NlayerMax
    n_trx_config = fixed_pss_params.Configs_NTRX
    n_frame_max = int(simu_params.NframeRange[1])
    n_ue_sect = net_params.UEdensity * bs_params.Area / bs_params.Nsect
    model_smoothing = simu_params.ModelSmoothing
    progress_info = simu_params.ProgressInfo
    perf_data: list[PerfData] = []
    forward_models: list[ForwardModel] = []
    for k in range(n_config):
        time_start = time.perf_counter()
        label = f"Active base station configuration {k + 1} of {n_config}"
        is_deep_sleep = n_band_config[k] == 0
        n_frame_config = np.concatenate(([1], np.zeros(n_activity_ratio - 1, dtype=int))) if is_deep_sleep else n_frame
        n_total = int(np.sum(n_frame_config))
        n_done = 0
        if progress_info != "no":
            _print_progress(f"{label}: {n_total} frame realizations to simulate")
        perf_data_config = net_performance_initialization(activity_ratios, n_frame_max, n_band, n_cat)
        # Random number generator of the configuration
        n_band_active = int(n_band_config[k])
        config_key = (*n_layer_max_config[k][:n_band_active].astype(int), *n_trx_config[k][:n_band_active].astype(int))
        rng = np.random.default_rng(np.random.SeedSequence(seed_sequence.entropy, spawn_key=config_key))
        # Apply fixed power saving strategy
        bs_params_fixed_config = apply_active_config(bs_params, fixed_pss_params, k)
        # Dynamic power saving strategy parameters
        dynamic_pss_params = set_dynamic_pss_params(bs_params_fixed_config)
        for j in range(n_activity_ratio):
            if progress_info == "verbose":
                _print_progress(f"   - user activity ratio {j + 1} of {n_activity_ratio} "
                                f"({n_frame_config[j]} frame realizations to simulate).")
            for i in range(n_frame_config[j]):
                bs_state, bs_perf = net_frame_forward_assessment(activity_ratios[j], net_params,
                                    chan_params, bs_params_fixed_config, dynamic_pss_params,
                                    ue_params, tech_params, simu_params, rng)
                perf_data_config = net_performance_accumulation(perf_data_config, bs_state, bs_perf,
                                   category_dist, i, j)
                n_done += 1
                if progress_info == "bar":
                    _show_progress(n_done, n_total, time_start)
        perf_data_config = net_performance_estimation(perf_data_config)
        perf_data_config = net_performance_smoothing(perf_data_config, n_ue_sect, model_smoothing)
        forward_model_config = net_forward_model_construction(perf_data_config)
        perf_data.append(perf_data_config)
        forward_models.append(forward_model_config)
        if progress_info == "verbose":
            _print_progress(f"   => configuration simulated in {time.perf_counter() - time_start:.1f} s.")
    if progress_info != "no":
        sys.stderr.write("\n")

    return forward_models, perf_data
