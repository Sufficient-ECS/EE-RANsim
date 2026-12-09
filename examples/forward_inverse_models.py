"""FORWARD AND INVERSE MODELS: hourly performance models built by the integrated simulator.

This example shows the two intermediate models that the integrated simulator builds before assessing
a data traffic volume demand. A Monte-Carlo simulation of the network first yields, for each active
configuration of the fixed power saving strategy, a forward model of the hourly performance metrics
as a function of the physical resource load. These forward models are then transformed into a single
inverse model of the same metrics as a function of the downlink data traffic volume served per user,
which switches between the active configurations at the activation thresholds. The integrated
simulator evaluates this inverse model at the hourly volume demand.

The script is organized in the following sections:

- INPUTS: set the system configuration.
- SIMULATION:
    - run the Monte-Carlo simulation and build the forward model of each active configuration;
    - transform the forward models into the inverse model.
- OUTPUTS - TABLES: print the Monte-Carlo estimates for each active configuration.
- OUTPUTS - FIGURES (SETTINGS): choose the elements to display and other settings.
- OUTPUTS - FIGURES (FORWARD MODELS): plot the physical resource load as a function of the user
  activity ratio, and the other performance metrics as a function of the physical resource load,
  together with the combined model obtained with the fixed power saving strategy.
- OUTPUTS - FIGURES (INVERSE MODEL): plot the performance metrics as a function of the downlink data
  traffic volume served per user.

Usage
-----
This script must be run from the root of the repository, so that `ran_simulator` can be imported:
copy it from `examples/` to the repository root, then run it there.

Notes
-----
- Load (total): average share of the downlink physical resources of the fully-active base station
  used over an hour. The forward models are plotted as a function of this load, so that all active
  configurations share the same axis.
- Load (available): average share of the downlink physical resources of the active configuration
  used over an hour. This is the load at which the performance models are evaluated.
- Monte-Carlo estimates: each realization simulates the network over a few subframes. The estimate
  of a metric at a given user activity ratio combines all realizations at this ratio. The estimates
  are then smoothed according to their standard errors (`ModelSmoothing`, 0 for no smoothing), and
  the forward models interpolate the smoothed estimates across the load range.
- Combined model: performance of the base station under the fixed power saving strategy. It follows
  the performance model of an active configuration until its load (available) reaches the activation
  threshold, then switches to the next configuration. The same volume is then served with more
  resources, so that the load (total) can jump: the range skipped by such a jump is never reached.
- Only the downlink data traffic is simulated: the data traffic volumes are in downlink.
- Shared base stations (if `Nop > 1`): the quality of service is computed with the resources of one
  operator, while the power consumption is given for the entire base station (i.e., for all
  operators), unlike the integrated simulator, which allocates it per operator.
"""

# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from ran_simulator.params import set_all_params
from ran_simulator.net_model import set_fixed_pss_params, net_hourly_forward_model, net_inverse_model_construction
from ran_simulator.bs_power_model import POWER_COMPONENTS


# %% ========== INPUTS ==========
# ---- System configuration ----
# Parameters not provided here take their default values.
input_params = {
    # Network deployment
    "net": {
        "Nband": 3,  # [#]
        "BSdensity": 1 / 3,  # [#/km^2]
        "UEdensity": 750 / 3,  # [#/km^2]
    },
    # Radio channel
    "chan": {
        "Model": "WINNERII",
        "Environment": "Suburban",
    },
    # Base station
    "bs": {
        "Nsect": 3,  # [#]
        "Nop": 1,  # [#]
        # Band configuration (one value per band, the first band is the coverage band)
        "Fc": [0.8, 1.8, 2.6],  # [GHz]
        "BW": [10, 20, 20],  # [MHz]
        "Protocol": ["LTE", "LTE", "LTE"],
        "Duplex": ["FDD", "FDD", "FDD"],
        "Scheduling": ["Uniform", "Uniform", "Uniform"],
        "RUtype": ["RFU", "RRU", "RRU"],
        "WithABF": [False, False, False],
        "NlayerMax": [2, 2, 4],  # [#]
        "NTRX": [2, 2, 4],  # [#]
        "PTXperPA": [40, 40, 20],  # [W]
        "PAarchi": ["Doherty", "Doherty", "Doherty"],
        "EtaPAsat": [0.70, 0.60, 0.50],  # [/]
        "Gant": [16, 16, 16],  # [dBi]
        "HPBWhoriz": [65, 65, 65],  # [deg]
        "HPBWvert": [10, 10, 10],  # [deg]
        # Power saving strategies
        "PSSfixed": "band",  # TRY using {"no", "deep", "band", "band+deep"}
        "PSSfixedThreshold": [0.3, 0.3],  # [/] relative to the available resources
        "PSSdynamic": "no",  # TRY using {"deep", "band", "band+deep", "layer", "layer+deep"}
        "PSSdynamicThreshold": [0.5, 0.5, 0.5],  # [/] relative to the available resources
    },
    # User equipment
    "ue": {
        "Ncat": 4,  # [#]
        # Category distribution (one value per category)
        "CategoryDist": [0.4, 0.4, 0.1, 0.1],  # [/]
        # Category configuration (one configuration per category)
        "IsIndoor": [False, True, False, True],
        "NTRX": [[2, 2, 2], [2, 2, 2], [4, 4, 4], [4, 4, 4]],  # [#]
    },
    # Technology parameters
    "tech": {
        "power": {
            # Power amplification stage
            "deltaPAdtx": 1.0,  # [/]
            "deltaPAidle": 0.25,  # [/]
            "deltaPAsleep": 0.0,  # [/]
            # Analog front end
            "deltaTRXidle": 0.75,  # [/]
            "deltaTRXsleep": 0.25,  # [/]
            "deltaPROCsleep": 0.25,  # [/]
            # Digital baseband
            "deltaPHYidle": 0.75,  # [/]
            "deltaPHYsleep": 0.25,  # [/]
        },
    },
    # Simulation parameters
    "simu": {
        # Simulated region
        "Nring": 3,  # [#]
        "UEsamplingRange": 3,  # [/]
        # Sweep of user activity ratios
        "NactivityRatio": 10,  # [#]
        "LoadRange": (0.03, 0.97),  # [/]
        # Monte-Carlo simulation
        "NactiveSampleTarget": 500,  # [#]
        "NframeRange": (30, 300),  # [#]
        "Nsubframe": 10,  # [#]
        "ModelSmoothing": 0.7,
        "RandomSeed": 42,
        "ProgressInfo": "bar",
    },
}


# %% ========== SIMULATION ==========
# ---- System parameters ----
net_params, chan_params, bs_params, ue_params, tech_params, simu_params = set_all_params(input_params)
# Active configurations of the fixed power saving strategy
fixed_pss_params = set_fixed_pss_params(bs_params)
n_config = fixed_pss_params.Nconfig

# ---- Forward models ----
# Monte-Carlo simulation for each active configuration over the sweep of user activity ratios
# (perf_data: raw data and performance metric estimates; forward_models: their interpolation)
forward_models, perf_data = net_hourly_forward_model(net_params, chan_params, bs_params, fixed_pss_params, ue_params, tech_params, simu_params)

# ---- Inverse model ----
# Reprojection of the forward models onto the data traffic volume, and selection of the active
# configuration at the activation thresholds of the fixed power saving strategy
inverse_model = net_inverse_model_construction(forward_models, fixed_pss_params, simu_params)


# %% ========== OUTPUTS - TABLES ==========
# Domain of the inverse model: the coverage and throughput are defined from the lower bound, and the
# network saturates at the upper bound
print(f"Inverse model domain:  {inverse_model.range[0] / 1e6:.2f} MB/user (lower-bound clipping) to {inverse_model.range[1] / 1e6:.2f} MB/user (saturation)", end="\n\n")

# Monte-Carlo estimates of each active configuration: one row per user activity ratio
for i, data in enumerate(perf_data):
    estimates = pd.DataFrame(
        {
            "user activity [/]": data.ue_activity_ratio.fit,
            "load (avail.) [/]": data.bs_load.fit,
            "load (total) [/]": data.bs_load_tot.fit,
            "volume [MB/user]": data.ue_volume.fit / 1e6,
            "coverage [/]": data.bs_coverage.fit,
            "throughput [Mbps/user]": data.ue_throughput.fit / 1e6,
            "power [W/BS]": data.bs_power.fit,
        },
        index=pd.Index(np.arange(data.ue_activity_ratio_input.size), name="ratio"),
    )
    print(f"Monte-Carlo estimates of active configuration #{i}")
    print(estimates.to_string(float_format="{:.3g}".format), end="\n\n")


# %% ========== OUTPUTS - FIGURES (SETTINGS) ==========
SHOW_DATA = True
SHOW_CONFIGS = True
SHOW_COMBINED = True
SAVE_FIGURES = True
RESULTS_DIR = Path("results") / "forward_inverse_models"
FIGURE_FORMATS = ("png",)

plt.rcParams.update({
    "figure.figsize": (6.4, 4.8),
    "figure.constrained_layout.use": True,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 12,
    "figure.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.titleweight": "bold",
    "legend.fontsize": 11,
    "axes.grid": True,
    "axes.grid.axis": "both",
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

COLOR_BANDS = ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f"]
COLOR_COMPONENTS = ["#117733", "#f28000", "#5959f2", "#990099", "#ff59e6"]
COLOR_CONFIGS = plt.cm.viridis(np.linspace(0.0, 0.85, n_config))

config_labels = [f"Active config. #{i}" for i in range(n_config)]
n_band = bs_params.Nband
band_labels = [f"{fc:g} GHz" for fc in bs_params.Fc]
n_comp = len(POWER_COMPONENTS)
component_labels = [comp.upper() for comp in POWER_COMPONENTS]

nice_ticks = MaxNLocator(nbins=5, steps=[1, 2, 5, 10])
volume_max = inverse_model.range[1] / 1e6
volume_ylim = nice_ticks.tick_values(0, volume_max)[-1]
user_max = np.nanmax([data.ue_scheduled_max.fit for data in perf_data])
user_ylim = nice_ticks.tick_values(0, 1.1 * user_max)[-1]
coverage_min = np.nanmin([data.bs_coverage.fit for data in perf_data])
coverage_ylim = min(0.95, np.floor(coverage_min * 20) / 20)
avg_throughput_max = np.nanmax([data.ue_throughput.fit for data in perf_data]) / 1e6
avg_throughput_ylim = nice_ticks.tick_values(0, 1.1 * avg_throughput_max)[-1]
p5_throughput_max = np.nanmax([data.ue_throughput_pctl[0].fit for data in perf_data]) / 1e6
p5_throughput_ylim = nice_ticks.tick_values(0, p5_throughput_max)[-1]
power_max = np.nanmax([data.bs_power.fit for data in perf_data])
power_ylim = nice_ticks.tick_values(0, power_max)[-1]

ratio_min = np.log10(np.nanmin([data.ue_activity_ratio.fit[1] for data in perf_data]))
ratio_max = np.log10(np.nanmax([data.ue_activity_ratio.fit[-1] for data in perf_data]))
ratio_sweep = np.logspace(ratio_min, ratio_max, 1001)
load_sweep = np.linspace(0.0, 1.0, 1001)
volume_sweep = np.linspace(0.0, inverse_model.range[1], 1001)

combined_volume = inverse_model.bs_load_tot.x
combined_load_tot = inverse_model.bs_load_tot.y
combined_load_avail = inverse_model.bs_load_avail.y
combined_switch_idx = np.flatnonzero(np.diff(combined_load_avail) < -1e-6) + 1
combined_volume_segments = np.split(np.arange(combined_volume.size), combined_switch_idx)
combined_unused_loads = [(combined_load_tot[k - 1], combined_load_tot[k]) for k in combined_switch_idx if combined_load_tot[k] > combined_load_tot[k - 1]]


# %% ========== OUTPUTS - FIGURES (FORWARD MODELS) ==========
# ---- Physical resource load (avail.) vs. user activity ratio ----
fig, ax = plt.subplots(num="11_forward_resource_load", clear=True)
if SHOW_DATA:
    for i, data in enumerate(perf_data):
        ax.plot(data.ue_activity_ratio.all.ravel(), data.bs_load.all.ravel(), "o", color=COLOR_CONFIGS[i], alpha=0.2)
handles = []
for i, (model, data) in enumerate(zip(forward_models, perf_data)):
    ax.plot(ratio_sweep, model.bs_load.fun(ratio_sweep), "k:", linewidth=2)
    handles += ax.plot(data.ue_activity_ratio.fit, data.bs_load.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
handles = handles[::-1]
if SHOW_COMBINED:
    n_ue_sect = net_params.UEdensity * bs_params.Area / bs_params.Nsect
    (line_approx,) = ax.plot(ratio_sweep, 1 - np.exp(-ratio_sweep * n_ue_sect), "k-", linewidth=3, label="Approximation")
    handles = [line_approx] + handles
ax.set_xscale("log")
ax.grid(True, axis="x", which="both")
ax.set_xlim(10 ** np.floor(ratio_min), 10 ** np.ceil(ratio_max))
ax.set_ylim(0, 1)
ax.set_xlabel("User activity ratio [ / ]")
ax.set_ylabel("Physical resource load (avail.) [ / ]")
ax.legend(handles=handles, loc="upper left")
ax.set_title("Forward models: physical resource load")


# ---- Scheduled users vs. physical resource load (avail.) ----
fig, ax = plt.subplots(num="12_forward_scheduled_users", clear=True)
if SHOW_DATA:
    for i, data in enumerate(perf_data):
        ue_scheduled_all = np.array([[np.mean(s) if s is not None and len(s) > 0 else np.nan for s in row] for row in data.ue_scheduled.all])
        ax.plot(data.bs_load.all.ravel(), ue_scheduled_all.ravel(), "o", color=COLOR_CONFIGS[i], alpha=0.2)
handles_max = []
handles_avg = []
for i, (model, data) in enumerate(zip(forward_models, perf_data)):
    ax.plot(load_sweep, model.ue_scheduled_max.fun(load_sweep), ":", color="0.5", linewidth=2)
    handles_max += ax.plot(data.bs_load.fit, data.ue_scheduled_max.fit, "x", markersize=8, markeredgewidth=3, color=COLOR_CONFIGS[i], label=config_labels[i] + " (95th pctl.)")
    ax.plot(load_sweep, model.ue_scheduled.fun(load_sweep), "k:", linewidth=2)
    handles_avg += ax.plot(data.bs_load.fit, data.ue_scheduled.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i] + " (average)")
handles_max = handles_max[::-1]
handles_avg = handles_avg[::-1]
ax.set_xlim(0, 1)
ax.set_ylim(0, user_ylim)
ax.set_xlabel("Physical resource load (avail.) [ / ]")
ax.set_ylabel("Number of scheduled users [#]")
ax.legend(handles=handles_max + handles_avg, loc="upper left")
ax.set_title("Forward models: simultaneously scheduled users")


# ---- Available vs. total physical resource load ----
fig, ax = plt.subplots(num="13_forward_resource_activation", clear=True)
if SHOW_COMBINED:
    for load_start, load_end in combined_unused_loads:
        ax.axvspan(load_start, load_end, color="0.9")
    for threshold_avail in np.unique(fixed_pss_params.ThresholdAvail):
        ax.axhline(threshold_avail, color="0.5", linestyle="--", linewidth=1)
    for k in combined_switch_idx:
        ax.axvline(combined_load_tot[k - 1], color="0.5", linestyle="--", linewidth=1)
if SHOW_DATA:
    for i, data in enumerate(perf_data):
        ax.plot(data.bs_load_tot.all.ravel(), data.bs_load.all.ravel(), "o", color=COLOR_CONFIGS[i], alpha=0.2)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.bs_load_tot.fun(load_sweep), load_sweep, "k:", linewidth=2)
        handles += ax.plot(data.bs_load_tot.fit, data.bs_load.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    for seg in combined_volume_segments:
        (line_comb,) = ax.plot(combined_load_tot[seg], combined_load_avail[seg], "k-", linewidth=3, label="Combined model")
    handles = [line_comb] + handles
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Physical resource load [ / ]")
ax.set_ylabel("Physical resource load (avail.) [ / ]")
ax.legend(handles=handles, loc="lower right")
ax.set_title("Forward models: physical resource activation")


# ---- Downlink data traffic volume ----
fig, ax = plt.subplots(num="14_forward_volume", clear=True)
if SHOW_COMBINED:
    for load_start, load_end in combined_unused_loads:
        ax.axvspan(load_start, load_end, color="0.9")
    for i, threshold_avail in enumerate(fixed_pss_params.ThresholdAvail):
        ax.axhline(forward_models[i].ue_volume.fun(threshold_avail) / 1e6, color="0.5", linestyle="--", linewidth=1)
    for k in combined_switch_idx:
        ax.axvline(combined_load_tot[k - 1], color="0.5", linestyle="--", linewidth=1)
if SHOW_DATA:
    for i, data in enumerate(perf_data):
        ax.plot(data.bs_load_tot.all.ravel(), data.ue_volume.all.ravel() / 1e6, "o", color=COLOR_CONFIGS[i], alpha=0.2)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.bs_load_tot.fun(load_sweep), model.ue_volume.fun(load_sweep) / 1e6, "k:", linewidth=2)
        handles += ax.plot(data.bs_load_tot.fit, data.ue_volume.fit / 1e6, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    combined_metric = combined_volume / 1e6
    for seg in combined_volume_segments:
        (line_comb,) = ax.plot(combined_load_tot[seg], combined_metric[seg], "k-", linewidth=3, label="Combined model")
    handles = [line_comb] + handles
ax.set_xlim(0, 1)
ax.set_ylim(0, volume_ylim)
ax.set_xlabel("Physical resource load [ / ]")
ax.set_ylabel("Data traffic volume [MB/user]")
ax.legend(handles=handles, loc="lower right")
ax.set_title("Forward models: downlink data traffic volume")


# ---- Coverage ----
fig, ax = plt.subplots(num="15_forward_coverage", clear=True)
if SHOW_COMBINED:
    for load_start, load_end in combined_unused_loads:
        ax.axvspan(load_start, load_end, color="0.9")
    for k in combined_switch_idx:
        ax.axvline(combined_load_tot[k - 1], color="0.5", linestyle="--", linewidth=1)
if SHOW_DATA:
    for i, data in enumerate(perf_data):
        coverage_all = np.array([[np.mean(s) if s is not None and len(s) > 0 else np.nan for s in row] for row in data.bs_coverage.all])
        ax.plot(data.bs_load_tot.all.ravel(), coverage_all.ravel(), "o", color=COLOR_CONFIGS[i], alpha=0.2)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.bs_load_tot.fun(load_sweep), model.bs_coverage.fun(load_sweep), "k:", linewidth=2)
        handles += ax.plot(data.bs_load_tot.fit, data.bs_coverage.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    combined_metric = inverse_model.bs_coverage.fun(combined_volume)
    for seg in combined_volume_segments:
        (line_comb,) = ax.plot(combined_load_tot[seg], combined_metric[seg], "k-", linewidth=3, label="Combined model")
    handles = [line_comb] + handles
ax.set_xlim(0, 1)
ax.set_ylim(coverage_ylim, 1)
ax.set_xlabel("Physical resource load [ / ]")
ax.set_ylabel("Share of active users covered [ / ]")
ax.legend(handles=handles, loc="upper right")
ax.set_title("Forward models: downlink coverage")


# ---- Average throughput per user ----
fig, ax = plt.subplots(num="16_forward_throughput_avg", clear=True)
if SHOW_COMBINED:
    for load_start, load_end in combined_unused_loads:
        ax.axvspan(load_start, load_end, color="0.9")
    for k in combined_switch_idx:
        ax.axvline(combined_load_tot[k - 1], color="0.5", linestyle="--", linewidth=1)
if SHOW_DATA:
    for i, data in enumerate(perf_data):
        throughput_all = np.array([[np.mean(s) if s is not None and len(s) > 0 else np.nan for s in row] for row in data.ue_throughput.all])
        ax.plot(data.bs_load_tot.all.ravel(), throughput_all.ravel() / 1e6, "o", color=COLOR_CONFIGS[i], alpha=0.2)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.bs_load_tot.fun(load_sweep), model.ue_throughput.fun(load_sweep) / 1e6, "k:", linewidth=2)
        handles += ax.plot(data.bs_load_tot.fit, data.ue_throughput.fit / 1e6, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    combined_metric = inverse_model.ue_throughput.fun(combined_volume) / 1e6
    for seg in combined_volume_segments:
        (line_comb,) = ax.plot(combined_load_tot[seg], combined_metric[seg], "k-", linewidth=3, label="Combined model")
    handles = [line_comb] + handles
ax.set_xlim(0, 1)
ax.set_ylim(0, avg_throughput_ylim)
ax.set_xlabel("Physical resource load [ / ]")
ax.set_ylabel("Average data throughput [Mbps/user]")
ax.legend(handles=handles, loc="upper right")
ax.set_title("Forward models: average downlink throughput per user")


# ---- 5th percentile throughput per user ----
fig, ax = plt.subplots(num="16_forward_throughput_min", clear=True)
if SHOW_COMBINED:
    for load_start, load_end in combined_unused_loads:
        ax.axvspan(load_start, load_end, color="0.9")
    for k in combined_switch_idx:
        ax.axvline(combined_load_tot[k - 1], color="0.5", linestyle="--", linewidth=1)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.bs_load_tot.fun(load_sweep), model.ue_throughput_pctl[0].fun(load_sweep) / 1e6, "k:", linewidth=2)
        handles += ax.plot(data.bs_load_tot.fit, data.ue_throughput_pctl[0].fit / 1e6, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    combined_metric = inverse_model.ue_throughput_pctl[0].fun(combined_volume) / 1e6
    for seg in combined_volume_segments:
        (line_comb,) = ax.plot(combined_load_tot[seg], combined_metric[seg], "k-", linewidth=3, label="Combined model")
    handles = [line_comb] + handles
ax.set_xlim(0, 1)
ax.set_ylim(0, p5_throughput_ylim)
ax.set_xlabel("Physical resource load [ / ]")
ax.set_ylabel("Data throughput [Mbps/user]")
ax.legend(handles=handles, loc="upper right")
ax.set_title("Forward models: 5th percentile downlink throughput per user")


# ---- Power consumption ----
fig, ax = plt.subplots(num="17_forward_power", clear=True)
if SHOW_COMBINED:
    for load_start, load_end in combined_unused_loads:
        ax.axvspan(load_start, load_end, color="0.9")
    for k in combined_switch_idx:
        ax.axvline(combined_load_tot[k - 1], color="0.5", linestyle="--", linewidth=1)
if SHOW_DATA:
    for i, data in enumerate(perf_data):
        ax.plot(data.bs_load_tot.all.ravel(), data.bs_power.all.ravel(), "o", color=COLOR_CONFIGS[i], alpha=0.2)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.bs_load_tot.fun(load_sweep), model.bs_power.fun(load_sweep), "k:", linewidth=2)
        handles += ax.plot(data.bs_load_tot.fit, data.bs_power.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    combined_metric = inverse_model.bs_energy.fun(combined_volume)
    for seg in combined_volume_segments:
        (line_comb,) = ax.plot(combined_load_tot[seg], combined_metric[seg], "k-", linewidth=3, label="Combined model")
    handles = [line_comb] + handles
ax.set_xlim(0, 1)
ax.set_ylim(0, power_ylim)
ax.set_xlabel("Physical resource load [ / ]")
ax.set_ylabel("Power consumption [W/BS]")
ax.legend(handles=handles, loc="lower right")
ax.set_title("Forward models: power consumption")


# ---- Saving the figures ----
if SAVE_FIGURES:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for num in plt.get_fignums():
        fig = plt.figure(num)
        for fmt in FIGURE_FORMATS:
            fig.savefig(RESULTS_DIR / f"{fig.get_label()}.{fmt}")
    print(f"Figures saved in {RESULTS_DIR.resolve()}")


plt.show()


# %% ========== OUTPUTS - FIGURES (INVERSE MODEL) ==========
# ---- Physical resource activation ----
fig, ax = plt.subplots(num="21_inverse_resource_activation", clear=True)
if SHOW_COMBINED:
    for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
        ax.axhline(threshold, color="0.5", linestyle="--", linewidth=1)
        ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.ue_volume.fun(load_sweep) / 1e6, load_sweep, ":", color=COLOR_CONFIGS[i], linewidth=3)
        handles += ax.plot(data.ue_volume.fit / 1e6, data.bs_load.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    (line,) = ax.plot(volume_sweep / 1e6, inverse_model.bs_load_avail.fun(volume_sweep), "k-", linewidth=2, label="Combined model")
    handles = [line] + handles
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(0, 1)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Physical resource load (avail.) [ / ]")
ax.legend(handles=handles, loc="lower right")
ax.set_title("Inverse model: physical resource activation")


# ---- Physical resource use ----
availability = inverse_model.bs_availability.fun(volume_sweep)
fig, ax = plt.subplots(num="22_inverse_resource_use", clear=True)
if SHOW_COMBINED:
    for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
        ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.ue_volume.fun(load_sweep) / 1e6, model.bs_load_tot.fun(load_sweep), ":", color=COLOR_CONFIGS[i], linewidth=3)
        handles += ax.plot(data.ue_volume.fit / 1e6, data.bs_load_tot.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    area_off = ax.fill_between(volume_sweep / 1e6, availability, 1.0, color="0.85", label="Deactivated")
    (line_avail,) = ax.plot(volume_sweep / 1e6, availability, ":", color="0.5", linewidth=1.5, label="Available")
    (line_load,) = ax.plot(volume_sweep / 1e6, inverse_model.bs_load_tot.fun(volume_sweep), "k-", linewidth=2, label="Loaded (total)")
    handles = [area_off, line_avail, line_load] + handles
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(0, 1)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Physical resources [ / ]")
ax.legend(handles=handles, loc="lower right")
ax.set_title("Inverse model: downlink physical resource use")


# ---- Coverage ----
fig, ax = plt.subplots(num="23_inverse_coverage", clear=True)
if SHOW_COMBINED:
    for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
        ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.ue_volume.fun(load_sweep) / 1e6, model.bs_coverage.fun(load_sweep), ":", color=COLOR_CONFIGS[i], linewidth=3)
        handles += ax.plot(data.ue_volume.fit / 1e6, data.bs_coverage.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    (line,) = ax.plot(volume_sweep / 1e6, inverse_model.bs_coverage.fun(volume_sweep), "k-", linewidth=2, label="Combined model")
    handles = [line] + handles
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(coverage_ylim, 1)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Share of active users covered [ / ]")
ax.legend(handles=handles, loc="lower left")
ax.set_title("Inverse model: downlink coverage")


# ---- Average throughput per user ----
fig, ax = plt.subplots(num="24_inverse_throughput_avg", clear=True)
if SHOW_COMBINED:
    for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
        ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.ue_volume.fun(load_sweep) / 1e6, model.ue_throughput.fun(load_sweep) / 1e6, ":", color=COLOR_CONFIGS[i], linewidth=3)
        handles += ax.plot(data.ue_volume.fit / 1e6, data.ue_throughput.fit / 1e6, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    (line,) = ax.plot(volume_sweep / 1e6, inverse_model.ue_throughput.fun(volume_sweep) / 1e6, "k-", linewidth=2, label="Combined model")
    handles = [line] + handles
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(0, avg_throughput_ylim)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Data throughput [Mbps/user]")
ax.legend(handles=handles, loc="upper right")
ax.set_title("Inverse model: average downlink throughput per user")


# ---- 5th percentile throughput per user ----
fig, ax = plt.subplots(num="24_inverse_throughput_min", clear=True)
if SHOW_COMBINED:
    for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
        ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.ue_volume.fun(load_sweep) / 1e6, model.ue_throughput_pctl[0].fun(load_sweep) / 1e6, ":", color=COLOR_CONFIGS[i], linewidth=3)
        handles += ax.plot(data.ue_volume.fit / 1e6, data.ue_throughput_pctl[0].fit / 1e6, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    (line,) = ax.plot(volume_sweep / 1e6, inverse_model.ue_throughput_pctl[0].fun(volume_sweep) / 1e6, "k-", linewidth=2, label="Combined model")
    handles = [line] + handles
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(0, p5_throughput_ylim)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Data throughput [Mbps/user]")
ax.legend(handles=handles, loc="upper right")
ax.set_title("Inverse model: 5th percentile downlink throughput per user")


# ---- Power consumption ----
fig, ax = plt.subplots(num="25_inverse_power", clear=True)
if SHOW_COMBINED:
    for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
        ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
handles = []
if SHOW_CONFIGS:
    for i, (model, data) in enumerate(zip(forward_models, perf_data)):
        ax.plot(model.ue_volume.fun(load_sweep) / 1e6, model.bs_power.fun(load_sweep), ":", color=COLOR_CONFIGS[i], linewidth=3)
        handles += ax.plot(data.ue_volume.fit / 1e6, data.bs_power.fit, "ks", markersize=8, markerfacecolor=COLOR_CONFIGS[i], label=config_labels[i])
    handles = handles[::-1]
if SHOW_COMBINED:
    (line,) = ax.plot(volume_sweep / 1e6, inverse_model.bs_energy.fun(volume_sweep), "k-", linewidth=2, label="Combined model")
    handles = [line] + handles
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(0, power_ylim)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Power consumption [W/BS]")
ax.legend(handles=handles, loc="lower right")
ax.set_title("Inverse model: power consumption")


# ---- Power consumption per band ----
power_band = [interpolant.fun(volume_sweep) for interpolant in inverse_model.bs_energy_band]  # [W]
fig, ax = plt.subplots(num="25_inverse_power_per_band", clear=True)
for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
    ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
areas = ax.stackplot(volume_sweep / 1e6, power_band, colors=COLOR_BANDS[:n_band], labels=band_labels)
(line,) = ax.plot(volume_sweep / 1e6, inverse_model.bs_energy.fun(volume_sweep), "k-", linewidth=2, label="Total")
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(0, power_ylim)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Power consumption [W/BS]")
ax.legend(handles=[line] + areas[::-1], loc="upper left")
ax.set_title("Inverse model: power consumption")


# ---- Power consumption per component ----
power_comp = [interpolant.fun(volume_sweep) for interpolant in inverse_model.bs_energy_comp]  # [W]
fig, ax = plt.subplots(num="25_inverse_power_per_component", clear=True)
for i, threshold in enumerate(fixed_pss_params.ThresholdAvail):
    ax.axvline(forward_models[i].ue_volume.fun(threshold) / 1e6, color="0.5", linestyle="--", linewidth=1)
areas = ax.stackplot(volume_sweep / 1e6, power_comp, colors=COLOR_COMPONENTS[:n_comp], labels=component_labels)
(line,) = ax.plot(volume_sweep / 1e6, inverse_model.bs_energy.fun(volume_sweep), "k-", linewidth=2, label="Total")
ax.set_xlim(0, 1.02 * volume_max)
ax.set_ylim(0, power_ylim)
ax.set_xlabel("Data traffic volume [MB/user]")
ax.set_ylabel("Power consumption [W/BS]")
ax.legend(handles=[line] + areas[::-1], loc="upper left")
ax.set_title("Inverse model: power consumption")


# ---- Saving the figures ----
if SAVE_FIGURES:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for num in plt.get_fignums():
        fig = plt.figure(num)
        for fmt in FIGURE_FORMATS:
            fig.savefig(RESULTS_DIR / f"{fig.get_label()}.{fmt}")
    print(f"Figures saved in {RESULTS_DIR.resolve()}")


plt.show()
