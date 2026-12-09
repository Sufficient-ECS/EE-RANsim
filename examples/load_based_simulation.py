"""LOAD-BASED SIMULATION: hourly energy consumption and life-cycle impacts for a given load profile.

This example assesses the energy consumption and the life-cycle environmental impacts of a base
station without simulating the communication with users. Instead of a data traffic volume demand,
the input is an hourly profile of the physical resource load over a typical day. As in the
integrated simulator, a power consumption model is first built over a sweep of loads for each active
configuration of the fixed power saving strategy, then evaluated at the hourly loads.

The script is organized in the following sections:

- INPUTS: set the hourly load profile and the base station configuration.
- SIMULATION:
    - build a power consumption model for each active configuration of the base station;
    - combine the active configuration power models under the fixed power saving strategy;
    - evaluate the combined power consumption model at the hourly loads;
    - compute the life-cycle environmental impacts.
- OUTPUTS - TABLES: print the hourly results and life-cycle environmental impacts.
- OUTPUTS - FIGURES: plot the power consumption model, the hourly results and life-cycle
  environmental impacts.

Usage
-----
This script must be run from the root of the repository, so that `ran_simulator` can be imported:
copy it from `examples/` to the repository root, then run it there.

Notes
-----
- Load (total): average share of the downlink physical resources of the fully-active base station
  used over an hour, assumed to be identical in all sectors. This is the input load.
- Load (available): average share of the available downlink physical resources used over an hour
  (i.e., the load relative to the active resources of the active base station configuration). This
  is the load at which the power consumption models of the active configurations are evaluated.
- Fixed power saving strategy: at each load, the active configuration is the one with the fewest
  available resources whose activation threshold is not exceeded. The combined power model is
  interpolated across the load sweep, and is thus smoothed at the thresholds over one interval of
  the sweep.
- The dynamic power saving strategy (`PSSdynamic`) is not considered here, as it depends on load
  fluctuations within each hour (i.e., at the frame timescale), which are not simulated.
- Shared base stations (if `Nop > 1`): results are given for the entire base station (i.e., for all
  operators), unlike the integrated simulator, which provides results per operator.
"""

# %% Imports
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import PchipInterpolator

from ran_simulator.params import set_all_params, labeled_resolved_params
from ran_simulator.net_model import set_fixed_pss_params, apply_active_config
from ran_simulator.bs_power_model import POWER_COMPONENTS, bs_power_consumption_avg
from ran_simulator.bs_life_cycle_model import bs_life_cycle_impacts


# %% ========== INPUTS ==========
# ---- Hourly downlink physical resource load ----
# Normalized profile over a typical day (one value per hour)
DAILY_SHAPE = np.array([0.65, 0.45, 0.30, 0.25, 0.20, 0.25, 0.40, 0.70, 0.95, 1.10, 1.20, 1.25,
                        1.50, 1.40, 1.40, 1.45, 1.45, 1.45, 1.40, 1.35, 1.35, 1.35, 1.25, 0.95])
# UNCOMMENT for an alternative sinusoidal profile
# DAILY_SHAPE = np.maximum(1 - 1.2 * np.sin(2 * np.pi * (np.arange(24) + 2) / 24), 0.0)
AVG_LOAD = 0.25  # [/] daily average load, relative to the total resources

# ---- System configuration ----
# Parameters not provided here take their default values.
input_params = {
    # Network deployment
    "net": {
        "Nband": 3,  # [#]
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
        "RUtype": ["RFU", "RRU", "RRU"],
        "WithABF": [False, False, False],
        "NlayerMax": [2, 2, 4],  # [#]
        "NTRX": [2, 2, 4],  # [#]
        "PTXperPA": [40, 40, 20],  # [W]
        "PAarchi": ["Doherty", "Doherty", "Doherty"],
        "EtaPAsat": [0.70, 0.60, 0.50],  # [/]
        "Gant": [16, 16, 16],  # [dBi]
        "HPBWhoriz": [65, 65, 65],  # [deg]
        # Fixed power saving strategy
        "PSSfixed": "band",  # TRY using {"no", "deep", "band", "band+deep"}
        "PSSfixedThreshold": [0.5, 0.5],  # [/] relative to the available resources
        # Life cycle
        "DistInter": 20e3,  # [km]
        "DistLoc": 500,  # [km]
        "ElecSource": "grid",
        "Tbackup": 0.25,  # [h]
        "Lifetime": 10,  # [years]
        "WasteRoute": "disposal",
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
}


# %% ========== SIMULATION ==========
# ---- System parameters ----
_, _, bs_params, _, tech_params, _ = set_all_params(input_params)
# Active configurations of the fixed power saving strategy
fixed_pss_params = set_fixed_pss_params(bs_params)
n_config = fixed_pss_params.Nconfig
# Downlink physical resources available in each active configuration
resources_config = bs_params.BW * bs_params.TauDL  # [MHz] per spatial layer, per band
n_layer_max_config = fixed_pss_params.Configs_NlayerMax  # [#] per band
availability_config = (n_layer_max_config @ resources_config) / (bs_params.NlayerMax @ resources_config)  # [/] shape (n_config,)

# ---- Power consumption model for each active configuration ----
# Sweep of physical resource load relative to the available resources
N_SWEEP = 1001
load_sweep = np.linspace(0.0, 1.0, N_SWEEP)  # [/]
# Model computation (total and breakdown per band and component)
n_band, n_comp = bs_params.Nband, len(POWER_COMPONENTS)
power_sweep_total = np.zeros((n_config, N_SWEEP))  # [W]
power_sweep_breakdown = np.zeros((n_config, N_SWEEP, n_band, n_comp))  # [W]
for i in range(n_config):
    bs_params_config = apply_active_config(bs_params, fixed_pss_params, i)
    for k, load in enumerate(load_sweep):
        power_results = bs_power_consumption_avg(load, bs_params_config, tech_params)
        power_sweep_total[i, k] = power_results.total
        power_sweep_breakdown[i, k] = power_results.breakdown
power_models_total = PchipInterpolator(load_sweep, power_sweep_total, axis=1)
power_models_breakdown = PchipInterpolator(load_sweep, power_sweep_breakdown, axis=1)

# ---- Combined power consumption model under the fixed power saving strategy ----
# Active configuration at each load
config_idx_sweep = np.searchsorted(fixed_pss_params.ThresholdTot, load_sweep, side="left")
availability_sweep = availability_config[config_idx_sweep]  # [/]
# Load relative to the available resources (zero if no resource is available)
load_avail_sweep = np.divide(load_sweep, availability_sweep, out=np.zeros(N_SWEEP), where=availability_sweep > 0)  # [/]
load_avail_sweep = np.minimum(load_avail_sweep, 1.0)
# Power consumption of the active configuration at each load
sweep_idx = np.arange(N_SWEEP)
power_combined_total = power_models_total(load_avail_sweep)[config_idx_sweep, sweep_idx]  # [W] shape (N_SWEEP,)
power_combined_breakdown = power_models_breakdown(load_avail_sweep)[config_idx_sweep, sweep_idx]  # [W] shape (N_SWEEP, n_band, n_comp)
power_model_combined_total = PchipInterpolator(load_sweep, power_combined_total)
power_model_combined_breakdown = PchipInterpolator(load_sweep, power_combined_breakdown, axis=0)

# ---- Hourly power consumption ----
load_total = AVG_LOAD * DAILY_SHAPE / np.mean(DAILY_SHAPE)  # [/]
if np.any(load_total > 1):
    raise ValueError(f"The hourly load exceeds 1 (maximum: {load_total.max():.2f}): reduce AVG_LOAD")
n_hour = load_total.size
# Evaluation of the combined model at the hourly load
power_total = power_model_combined_total(load_total)  # [W] shape (n_hour,)
power_breakdown = power_model_combined_breakdown(load_total)  # [W] shape (n_hour, n_band, n_comp)
# Corresponding active configuration, resource availability, and relative load
config_idx = np.searchsorted(fixed_pss_params.ThresholdTot, load_total, side="left")
availability = availability_config[config_idx]  # [/]
load_avail = np.divide(load_total, availability, out=np.zeros(n_hour), where=availability > 0)  # [/]
load_avail = np.minimum(load_avail, 1.0)

# ---- Life-cycle environmental impacts ----
# The power supply unit is sized for the fully-active configuration at full load
power_supply = bs_power_consumption_avg(1.0, bs_params, tech_params).total  # [W]
# The use stage scales with the hourly power consumption
impacts = bs_life_cycle_impacts(power_total, power_supply, bs_params, tech_params)  # [<units>]


# %% ========== OUTPUTS - TABLES ==========
# UNCOMMENT to display the resolved parameters used in this example
# print("Resolved base station parameters")
# print(labeled_resolved_params(bs_params).to_string(max_colwidth=40), end="\n\n")
# print("Resolved technology parameters")
# print(labeled_resolved_params(tech_params, ("subdomain", "group", "parameter")).to_string(max_colwidth=40), end="\n\n")

# Hourly results: one row per hour, one column per metric
hourly_results = pd.DataFrame(
    {
        "load (total) [/]": load_total,
        "active config.": config_idx,
        "availability [/]": availability,
        "load (avail.) [/]": load_avail,
        "energy [Wh]": power_total,
    },
    index=pd.Index(np.arange(n_hour), name="hour"),
)
print("Hourly results")
print(hourly_results.to_string(float_format="{:.3f}".format), end="\n\n")

# Energy consumption: the hourly energy in Wh equals the hourly average power in W
lifetime = bs_params.Lifetime
print(f"Maximum power supply:         {power_supply:8.1f} W")
print(f"Average power consumption:    {power_total.mean():8.1f} W")
print(f"Daily energy consumption:     {power_total.sum() / 1e3:8.2f} kWh/day")
print(f"Lifetime energy consumption:  {power_total.mean() * 24 * 365 * lifetime / 1e6:8.2f} MWh", end="\n\n")

hourly_power_band = pd.DataFrame(power_breakdown.sum(axis=2), index=pd.Index(np.arange(n_hour), name="hour"), columns=pd.Index(np.arange(n_band), name="band"))
print("Daily energy consumption per band [kWh/day]")
print((hourly_power_band.sum() / 1e3).to_frame("energy").T.to_string(float_format="{:.3f}".format), end="\n\n")

hourly_power_component = pd.DataFrame(power_breakdown.sum(axis=1), index=pd.Index(np.arange(n_hour), name="hour"), columns=pd.Index(POWER_COMPONENTS, name="component"))
print("Daily energy consumption per component [kWh/day]")
print((hourly_power_component.sum() / 1e3).to_frame("energy").T.to_string(float_format="{:.3f}".format), end="\n\n")

# Life-cycle environmental impacts: one row per impact category
print("Life-cycle environmental impacts per stage")
print(pd.concat([impacts.per_stage, impacts.total], axis=1).to_string(float_format="{:.1e}".format), end="\n\n")

# UNCOMMENT to display the detailed climate change impacts per foreground process
# print("Climate change impacts per foreground process")
# print(impacts.per_process.loc["CC"].T.to_string(float_format="{:.3f}".format), end="\n\n")


# %% ========== OUTPUTS - FIGURES ==========
# ---- Figure settings ----
SAVE_FIGURES = True
RESULTS_DIR = Path("results") / "load_based_simulation"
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
    "axes.grid.axis": "y",
    "grid.alpha": 0.3,
    "axes.axisbelow": True,
})

COLOR_BANDS = ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f"]
COLOR_COMPONENTS = ["#117733", "#f28000", "#5959f2", "#990099", "#ff59e6"]
COLOR_STAGES = ["#db143b", "#33cc33", "#87ccfa", "#cc8540"]
COLOR_CONFIGS = plt.cm.viridis(np.linspace(0.0, 0.85, n_config))

hour_center = np.arange(n_hour) + 0.5
config_labels = [f"Active config. #{i}" for i in range(n_config)]
band_labels = [f"{fc:g} GHz" for fc in bs_params.Fc]
component_labels = [comp.upper() for comp in POWER_COMPONENTS]
n_impact, n_stage = impacts.per_stage.shape
impact_labels = impacts.total.index.get_level_values("acronym")
impact_units = [re.sub(r"([_^])(?:\{([^}]*)\}|(.))", r"$\1{\2\3}$", unit) for unit in impacts.total.index.get_level_values("unit")]
stage_labels = [stage.capitalize() for stage in impacts.per_stage.columns.values]

nice_ticks = MaxNLocator(nbins=5, steps=[1, 2, 5, 10])
power_ylim = nice_ticks.tick_values(0, power_supply)[-1]
energy_ylim = nice_ticks.tick_values(0, 1.1 * power_total.max())[-1]


# ---- Power consumption model ----
fig, ax = plt.subplots(num="1_power_models", clear=True)
handles = []
for threshold in fixed_pss_params.ThresholdTot:
    ax.axvline(threshold, color="0.5", linestyle="--", linewidth=1)
for i in range(n_config):
    handles += ax.plot(load_sweep * availability_config[i], power_sweep_total[i], "s:", markevery=40, color=COLOR_CONFIGS[i], label=config_labels[i])
(line_model,) = ax.plot(load_sweep, power_combined_total, "k-", linewidth=2, label="Combined model")
(line_hour,) = ax.plot(load_total, power_total, "ko", markerfacecolor="0.9", markersize=8, label="Hourly results")
ax.set_xlim(0, 1)
ax.set_ylim(0, power_ylim)
ax.grid(True)
ax.set_xlabel("Physical resource load [ / ]")
ax.set_ylabel("Total power consumption [W/BS]")
ax.legend(handles=[line_hour, line_model] + handles[::-1], loc="lower right")
ax.set_title("Hourly power consumption model of the base station")


# ---- Hourly physical resource use ----
fig, ax = plt.subplots(num="2_resource_use", clear=True)
ax.fill_between(hour_center, availability, 1.0, color="0.85", label="Deactivated")
ax.plot(hour_center, availability, "x:", color="0.5", linewidth=1.5, label="Available")
ax.plot(hour_center, load_total, "ko--", linewidth=1.5, markersize=7, label="Loaded")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, 1)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Physical resources [ / ]")
ax.legend(loc="lower right")
ax.set_title("Hourly downlink physical resource use")


# ---- Hourly energy consumption per band ----
energy_band = power_breakdown.sum(axis=2)  # [Wh/h] shape (n_hour, n_band)
fig, ax = plt.subplots(num="3_energy", clear=True)
handles = []
bottom = np.zeros(n_hour)
for j in range(n_band):
    handles.append(ax.bar(hour_center, energy_band[:, j], width=0.85, bottom=bottom, color=COLOR_BANDS[j], label=band_labels[j]))
    bottom += energy_band[:, j]
(line,) = ax.plot(hour_center, power_total, "ko--", linewidth=1.5, markersize=7, label="Total")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, energy_ylim)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Energy consumption [Wh/BS]")
ax.legend(handles=[line] + handles[::-1], loc="upper left")
ax.set_title("Hourly energy consumption per base station")


# ---- Hourly energy consumption per component ----
energy_comp = power_breakdown.sum(axis=1)  # [Wh/h] shape (n_hour, n_comp)
fig, ax = plt.subplots(num="3_energy_per_component", clear=True)
handles = []
bottom = np.zeros(n_hour)
for j in range(n_comp):
    handles.append(ax.bar(hour_center, energy_comp[:, j], width=0.85, bottom=bottom, color=COLOR_COMPONENTS[j], label=component_labels[j]))
    bottom += energy_comp[:, j]
(line,) = ax.plot(hour_center, power_total, "ko--", linewidth=1.5, markersize=7, label="Total")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, energy_ylim)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Energy consumption [Wh/BS]")
ax.legend(handles=[line] + handles[::-1], loc="upper left")
ax.set_title("Hourly energy consumption per base station")


# ---- Life-cycle environmental impacts ----
shares = impacts.per_stage.div(impacts.total["total"], axis=0)
lefts = shares.cumsum(axis=1).shift(1, axis=1, fill_value=0)
y_pos = np.arange(n_impact)[::-1]
fig, ax = plt.subplots(num="4_life_cycle_impacts", clear=True)
for k, (stage, values) in enumerate(shares.items()):
    ax.barh(y_pos, values, left=lefts[stage], color=COLOR_STAGES[k], label=stage_labels[k])
ax.set_xlim(0, 1)
ax.set_ylim(-0.5, n_impact - 0.5)
ax.set_yticks(y_pos, impact_labels)
ax.grid(False)
ax.set_xlabel("Impact contribution [ / ]")
ax_right = ax.twinx()
ax_right.set_ylim(ax.get_ylim())
ax_right.set_yticks(y_pos, [f"{value:.1e} [{unit}]" for value, unit in zip(impacts.total["total"], impact_units)], fontsize=11)
ax_right.grid(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=n_stage, columnspacing=0.5, handlelength=0.9, handletextpad=0.3)
fig.suptitle("Life-cycle environmental impacts per base station")


# ---- Saving the figures ----
if SAVE_FIGURES:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for num in plt.get_fignums():
        fig = plt.figure(num)
        for fmt in FIGURE_FORMATS:
            fig.savefig(RESULTS_DIR / f"{fig.get_label()}.{fmt}")
    print(f"Figures saved in {RESULTS_DIR.resolve()}")


plt.show()
