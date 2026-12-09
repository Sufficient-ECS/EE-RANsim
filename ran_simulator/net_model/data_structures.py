"""Mutable data structures for the simulation."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

__all__ = ["NETstate", "BSstate", "BSperf", "Metric", "PerfData", "Interpolant", "ForwardModel", "InverseModel"]


@dataclass(frozen=False, eq=False)
class NETstate:
    """Network state for one frame realization.

    Attributes
    ----------
    n_ue_connected_sect : np.ndarray
        Number of users connected to each sector, shape `(n_sect_net,)`, in #.
    is_ue_active_sect_sf : list of np.ndarray
        Per-sector boolean activation matrix, one array of shape `(n_ue_in_sector, n_subframe)` per
        sector.
    n_ue_active_sect_sf : np.ndarray
        Number of active users per sector and per subframe, shape `(n_sect_net, n_subframe)`, in #.
    is_loaded_sect_sf : np.ndarray
        Boolean load of each sector per subframe, shape `(n_sect_net, n_subframe)`.
    """

    n_ue_connected_sect: np.ndarray
    is_ue_active_sect_sf: list[np.ndarray]
    n_ue_active_sect_sf: np.ndarray
    is_loaded_sect_sf: np.ndarray


@dataclass(frozen=False, eq=False)
class BSstate:
    """State of the central base station for one frame realization.

    Attributes
    ----------
    n_ue_connected : int
        Total number of users connected to the base station, in #.
    n_ue_active_sect : np.ndarray
        Number of distinct users active at least once per sector, shape `(n_sect,)`, in #.
    is_ue_active_sf : np.ndarray
        Boolean activation matrix of all users active at least once across sectors, shape
        `(n_ue_active_sect.sum(), n_subframe)`.
    n_ue_active_sect_sf : np.ndarray
        Number of active users in each sector per subframe, shape `(n_sect, n_subframe)`, in #.
    is_loaded_sect_sf : np.ndarray
        Boolean load of each sector per subframe, shape `(n_sect, n_subframe)`.
    load_sf : np.ndarray
        Fraction of active sectors per subframe (mean of `is_loaded_sect_sf` over sectors), shape
        `(n_subframe,)`.
    """

    n_ue_connected: int
    n_ue_active_sect: np.ndarray
    is_ue_active_sf: np.ndarray
    n_ue_active_sect_sf: np.ndarray
    is_loaded_sect_sf: np.ndarray
    load_sf: np.ndarray


@dataclass(frozen=False, eq=False)
class BSperf:
    """Performance of the central base station for one frame realization.

    Attributes
    ----------
    availability : float
        Physical resource availability relative to total resources.
    category : np.ndarray
        User category index, shape `(n_ue,)`.
    throughput_band : np.ndarray
        User downlink throughput, per band, shape `(n_ue, n_band, n_subframe)`, in bit/s.
    power_total : np.ndarray
        Base station power consumption, total, shape `(n_subframe,)`, in W.
    power_breakdown : np.ndarray
        Base station power consumption, per band and component, shape
        `(n_band, n_comp, n_subframe)`, in W.
    """

    availability: float
    category: np.ndarray
    throughput_band: np.ndarray
    power_total: np.ndarray
    power_breakdown: np.ndarray


@dataclass(frozen=False, eq=False)
class Metric:
    """One performance metric across multiple frame realizations.

    Attributes
    ----------
    all : np.ndarray or None
        Frame realization data, shape `(n_frame_max, n_activity_ratio)`. For a metric averaged over
        a random number of samples per realization, each element holds the samples of the
        realization as a 1-D array (object array, `None` for realizations that are not simulated).
        `None` for a metric estimated from the samples of another metric.
    est : np.ndarray or None
        Performance estimate across all frame realizations, one value per activity ratio, shape
        `(n_activity_ratio,)`. `None` until computed by `net_performance_estimation`.
    se : np.ndarray or None
        Standard error of `est`, one value per activity ratio, shape `(n_activity_ratio,)`. `None`
        until computed by `net_performance_estimation`.
    fit : np.ndarray or None
        Smoothed performance estimate across the sweep of activity ratios, shape
        `(n_activity_ratio,)`. `None` until computed by `net_performance_smoothing`.
    """

    all: np.ndarray
    est: np.ndarray | None = None
    se: np.ndarray | None = None
    fit: np.ndarray | None = None


@dataclass(frozen=False, eq=False)
class PerfData:
    """All performance metrics obtained through the hourly forward simulation.

    Attributes
    ----------
    ue_activity_ratio_input : np.ndarray
        Input user activity ratios, shape `(n_activity_ratio,)`.
    ue_activity_ratio : Metric
        Achieved user activity ratio.
    bs_volume : Metric
        Total data traffic volume served per base station, in Bytes.
    ue_volume : Metric
        Average data traffic volume served per user, total, in Bytes.
    ue_volume_band : list of Metric
        Average data traffic volume served per user, per band, in Bytes.
    ue_volume_cat : list of Metric
        Average data traffic volume served per user, per user category, in Bytes.
    bs_load : Metric
        Average physical resource load relative to active resources.
    bs_availability : Metric
        Average physical resource availability relative to total resources.
    bs_load_tot : Metric
        Average physical resource load relative to total resources.
    ue_scheduled : Metric
        Average number of scheduled users per loaded subframe, in #.
    ue_scheduled_max : Metric
        Maximum number of scheduled users per loaded subframe, in #.
    bs_coverage : Metric
        Downlink coverage ratio, overall.
    bs_coverage_band : list of Metric
        Downlink coverage ratio, per band.
    bs_coverage_cat : list of Metric
        Downlink coverage ratio, per user category.
    ue_throughput : Metric
        Average downlink throughput per user, overall, in bit/s.
    ue_throughput_band : list of Metric
        Average downlink throughput per user, per band, in bit/s.
    ue_throughput_cat : list of Metric
        Average downlink throughput per user, per user category, in bit/s.
    ue_throughput_pctl : list of Metric
        Percentiles of the downlink throughput per user, in bit/s.
    bs_power : Metric
        Average base station power consumption, total, in W.
    bs_power_comp : list of Metric
        Average base station power consumption, per component, in W.
    bs_power_band : list of Metric
        Average base station power consumption, per band, in W.
    """

    # User activity
    ue_activity_ratio_input: np.ndarray
    ue_activity_ratio: Metric
    # Traffic volume
    bs_volume: Metric
    ue_volume: Metric
    ue_volume_band: list[Metric]
    ue_volume_cat: list[Metric]
    # QoS metrics
    bs_load: Metric
    bs_availability: Metric
    bs_load_tot: Metric
    ue_scheduled: Metric
    ue_scheduled_max: Metric
    bs_coverage: Metric
    bs_coverage_band: list[Metric]
    bs_coverage_cat: list[Metric]
    ue_throughput: Metric
    ue_throughput_band: list[Metric]
    ue_throughput_cat: list[Metric]
    ue_throughput_pctl: list[Metric]
    # Power consumption
    bs_power: Metric
    bs_power_comp: list[Metric]
    bs_power_band: list[Metric]


@dataclass(frozen=False, eq=False)
class Interpolant:
    """One PCHIP interpolant with the domain and co-domain data.

    Attributes
    ----------
    x : np.ndarray
        Interpolation domain (independent variable), shape `(n_data,)`.
    y : np.ndarray
        Interpolation co-domain (dependent variable), shape `(n_data,)`.
    fun : scipy.interpolate.PchipInterpolator
        Shape-preserving piecewise cubic interpolator built from `x`/`y`.
    """

    x: np.ndarray
    y: np.ndarray
    fun: PchipInterpolator


@dataclass(frozen=False, eq=False)
class ForwardModel:
    """Hourly forward model for one active base station configuration.

    Attributes
    ----------
    ue_activity_ratio : Interpolant
        Achieved user activity ratio as a function of the input user activity ratio.
    bs_volume : Interpolant
        Total data traffic volume served per base station as a function of average load, in Bytes.
    ue_volume : Interpolant
        Average data traffic volume served per user as a function of average load, total, in Bytes.
    ue_volume_band : list of Interpolant
        Average data traffic volume served per user as a function of average load, per band, in
        Bytes.
    ue_volume_cat : list of Interpolant
        Average data traffic volume served per user as a function of average load, per user
        category, in Bytes.
    bs_load : Interpolant
        Average physical resource load relative to active resources as a function of achieved user
        activity ratio.
    bs_availability : Interpolant
        Average physical resource availability relative to total resources as a function of average
        load.
    bs_load_tot : Interpolant
        Average physical resource load relative to total resources as a function of average load.
    ue_scheduled : Interpolant
        Average number of scheduled users per loaded subframe as a function of average load, in #.
    ue_scheduled_max : Interpolant
        Maximum number of scheduled users per loaded subframe as a function of average load, in #.
    bs_coverage : Interpolant
        Downlink coverage ratio as a function of average load, overall.
    bs_coverage_band : list of Interpolant
        Downlink coverage ratio as a function of average load, per band.
    bs_coverage_cat : list of Interpolant
        Downlink coverage ratio as a function of average load, per user category.
    ue_throughput : Interpolant
        Average downlink throughput per user as a function of average load, overall, in bit/s.
    ue_throughput_band : list of Interpolant
        Average downlink throughput per user as a function of average load, per band, in bit/s.
    ue_throughput_cat : list of Interpolant
        Average downlink throughput per user as a function of average load, per user category,
        in bit/s.
    ue_throughput_pctl : list of Interpolant
        Percentiles of the downlink throughput per user as a function of average load, in bit/s.
    bs_power : Interpolant
        Average base station power consumption as a function of average load, total, in W.
    bs_power_comp : list of Interpolant
        Average base station power consumption as a function of average load, per component, in W.
    bs_power_band : list of Interpolant
        Average base station power consumption as a function of average load, per band, in W.
    """

    # Hourly user activity
    ue_activity_ratio: Interpolant
    # Hourly traffic volume
    bs_volume: Interpolant
    ue_volume: Interpolant
    ue_volume_band: list[Interpolant]
    ue_volume_cat: list[Interpolant]
    # Hourly QoS metrics
    bs_load: Interpolant
    bs_availability: Interpolant
    bs_load_tot: Interpolant
    ue_scheduled: Interpolant
    ue_scheduled_max: Interpolant
    bs_coverage: Interpolant
    bs_coverage_band: list[Interpolant]
    bs_coverage_cat: list[Interpolant]
    ue_throughput: Interpolant
    ue_throughput_band: list[Interpolant]
    ue_throughput_cat: list[Interpolant]
    ue_throughput_pctl: list[Interpolant]
    # Hourly power consumption
    bs_power: Interpolant
    bs_power_comp: list[Interpolant]
    bs_power_band: list[Interpolant]


@dataclass(frozen=False, eq=False)
class InverseModel:
    """Hourly inverse model for the base station.

    Attributes
    ----------
    range : tuple of (float, float)
        Valid domain of data traffic volume served per user for this model, in Bytes.
    ue_volume_band : list of Interpolant
        Average data traffic volume served per user per band as a function of total volume served
        per user, in Bytes.
    ue_volume_cat : list of Interpolant
        Average data traffic volume served per user per user category as a function of total volume
        served per user, in Bytes.
    bs_availability : Interpolant
        Average physical resource availability relative to total resources as a function of volume
        served per user.
    bs_load_avail : Interpolant
        Average physical resource load relative to active resources as a function of volume served
        per user.
    bs_load_tot : Interpolant
        Average physical resource load relative to total resources as a function of volume served
        per user.
    bs_coverage : Interpolant
        Downlink coverage ratio as a function of volume served per user, overall.
    bs_coverage_band : list of Interpolant
        Downlink coverage ratio as a function of volume served per user, per band.
    bs_coverage_cat : list of Interpolant
        Downlink coverage ratio as a function of volume served per user, per user category.
    ue_throughput : Interpolant
        Average downlink throughput per user as a function of volume served per user, overall,
        in bit/s.
    ue_throughput_band : list of Interpolant
        Average downlink throughput per user as a function of volume served per user, per band,
        in bit/s.
    ue_throughput_cat : list of Interpolant
        Average downlink throughput per user as a function of volume served per user, per user
        category, in bit/s.
    ue_throughput_pctl : list of Interpolant
        Percentiles of the downlink throughput per user as a function of volume served per user,
        in bit/s.
    bs_energy : Interpolant
        Base station energy consumption as a function of volume served per user, total, in Wh.
    bs_energy_comp : list of Interpolant
        Base station energy consumption as a function of volume served per user, per component, in
        Wh.
    bs_energy_band : list of Interpolant
        Base station energy consumption as a function of volume served per user, per band, in Wh.
    """

    # Model domain
    range: tuple[float, float]
    # Hourly traffic volume
    ue_volume_band: list[Interpolant]
    ue_volume_cat: list[Interpolant]
    # Hourly QoS metrics
    bs_availability: Interpolant
    bs_load_avail: Interpolant
    bs_load_tot: Interpolant
    bs_coverage: Interpolant
    bs_coverage_band: list[Interpolant]
    bs_coverage_cat: list[Interpolant]
    ue_throughput: Interpolant
    ue_throughput_band: list[Interpolant]
    ue_throughput_cat: list[Interpolant]
    ue_throughput_pctl: list[Interpolant]
    # Hourly energy consumption
    bs_energy: Interpolant
    bs_energy_comp: list[Interpolant]
    bs_energy_band: list[Interpolant]
