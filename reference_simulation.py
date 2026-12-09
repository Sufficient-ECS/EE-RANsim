"""REFERENCE SIMULATION: hourly quality of service and energy consumption, and life-cycle impacts.

This example runs the complete radio access network simulator for a given system configuration. The
input is an hourly profile of the data traffic volume demand per user over a typical day. The
simulator returns, for each hour, the served data traffic volume per user, the corresponding quality
of service for users and energy consumption per base station, and the life-cycle environmental
impacts of the base station over its lifetime.

The script is organized in the following sections:

- INPUTS: set the hourly data traffic volume demand per user and the system configuration.
- SIMULATION: compute the downlink traffic demand and run the integrated simulator.
- OUTPUTS - TABLES: print the hourly results and life-cycle environmental impacts.
- OUTPUTS - FIGURES: plot the hourly results and life-cycle environmental impacts.

Usage
-----
This script must be run from the root of the repository, so that `ran_simulator` can be imported:
copy it from `examples/` to the repository root, then run it there.

Notes
-----
- Only the downlink data traffic is simulated: the demand and served volumes are in downlink.
- Runtime: the Monte-Carlo simulation of the network is repeated for every active configuration of
  the simulated fixed power saving strategy. Use the Monte-Carlo parameters in `SIMUparams` to
  adjust the sampling effort of the simulation: fewer samples give quicker but noisier results.
- Reproducibility: all random draws are derived from `RandomSeed` in `SIMUparams` (one generator per
  active configuration of the power saving strategy). The results are identical for a given seed and
  system configuration.
- Shared base stations (if `Nop > 1`): all results are given per operator. The quality of service
  is computed with the resources of one operator, while the energy consumption and life-cycle
  impacts of the entire base station are equally allocated among the operators.
"""

# %% Imports
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from ran_simulator import integrated_simulator


# %% ========== INPUTS ==========
# ---- Hourly data traffic volume demand per user ----
# Normalized profile over a typical day (one value per hour)
DAILY_SHAPE = np.array([0.65, 0.45, 0.30, 0.25, 0.20, 0.25, 0.40, 0.70, 0.95, 1.10, 1.20, 1.25,
                        1.50, 1.40, 1.40, 1.45, 1.45, 1.45, 1.40, 1.35, 1.35, 1.35, 1.25, 0.95])
# UNCOMMENT for an alternative sinusoidal profile
# DAILY_SHAPE = np.maximum(1 - 1.2 * np.sin(2 * np.pi * (np.arange(24) + 2) / 24), 0.0)
DAILY_VOLUME = 1000  # [MB/user/day] total volume demanded per user over one day
DL_RATIO = 0.9  # [/] downlink share of the data traffic volume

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
        # Life cycle
        "DistInter": 20e3,  # [km]
        "DistLoc": 500,  # [km]
        "ElecSource": "grid",
        "Tbackup": 0.25,  # [h]
        "Lifetime": 10,  # [years]
        "WasteRoute": "disposal",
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
volume_demand_tot = DAILY_VOLUME / DAILY_SHAPE.size * DAILY_SHAPE / np.mean(DAILY_SHAPE)  # [MB/user/h]
volume_demand_dl = DL_RATIO * volume_demand_tot  # [MB/user/h]
volume_demand_ul = volume_demand_tot - volume_demand_dl

volume, qos, energy, impacts, resolved_params = integrated_simulator(volume_demand_dl, input_params)


# %% ========== OUTPUTS - TABLES ==========
# UNCOMMENT to display the resolved parameters used by the simulator
# print("Resolved network deployment parameters")
# print(resolved_params.net.to_string(max_colwidth=40), end="\n\n")
# print("Resolved channel parameters")
# print(resolved_params.chan.to_string(max_colwidth=40), end="\n\n")
# print("Resolved base station parameters")
# print(resolved_params.bs.to_string(max_colwidth=40), end="\n\n")
# print("Resolved user equipment parameters")
# print(resolved_params.ue.to_string(max_colwidth=40), end="\n\n")
# print("Resolved technology parameters")
# print(resolved_params.tech.to_string(max_colwidth=40), end="\n\n")
# print("Resolved simulation parameters")
# print(resolved_params.simu.to_string(max_colwidth=40), end="\n\n")

# Hourly results: one row per hour, one column per metric
hourly_results = pd.DataFrame(
    {
        "demand [MB/user]": volume_demand_dl,
        "served [MB/user]": volume.total["total"],
        "availability [/]": qos.resources["availability"],
        "load [/]": qos.resources["load_total"],
        "coverage [/]": qos.coverage["overall"],
        "throughput [Mbps/user]": qos.throughput["mean"],
        "energy [Wh]": energy.total["total"],
    }
)
print("Hourly results")
print(hourly_results.to_string(float_format="{:.3f}".format), end="\n\n")

# Energy consumption: the hourly energy in Wh equals the hourly average power in W
energy_total = energy.total["total"].to_numpy()  # [Wh]
lifetime = resolved_params.bs.loc["Lifetime", "value"]
print(f"Average power consumption:    {energy_total.mean():8.1f} W")
print(f"Daily energy consumption:     {energy_total.sum() / 1e3:8.2f} kWh/day")
print(f"Lifetime energy consumption:  {energy_total.mean() * 24 * 365 * lifetime / 1e6:8.2f} MWh", end="\n\n")

print("Daily energy consumption per band [kWh/day]")
print((energy.per_band.sum() / 1e3).to_frame("energy").T.to_string(float_format="{:.3f}".format), end="\n\n")

print("Daily energy consumption per component [kWh/day]")
print((energy.per_component.sum() / 1e3).to_frame("energy").T.to_string(float_format="{:.3f}".format), end="\n\n")

# Life-cycle environmental impacts: one row per impact category
print("Life-cycle environmental impacts per stage")
print(pd.concat([impacts.per_stage, impacts.total], axis=1).to_string(float_format="{:.1e}".format), end="\n\n")

# UNCOMMENT to display the detailed climate change impacts per foreground process
# print("Climate change impacts per foreground process")
# print(impacts.per_process.loc["CC"].T.to_string(float_format="{:.3f}".format), end="\n\n")


# %% ========== OUTPUTS - FIGURES ==========
# ---- Figure settings ----
SHOW_BREAKDOWN = True
SAVE_FIGURES = True
RESULTS_DIR = Path("results") / "reference_simulation"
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
COLOR_CATEGORIES = ["#1b9e77", "#a6761d", "#7570b3", "#b2182b", "#e6ab02", "#636363"]
COLOR_COMPONENTS = ["#117733", "#f28000", "#5959f2", "#990099", "#ff59e6"]
COLOR_STAGES = ["#db143b", "#33cc33", "#87ccfa", "#cc8540"]

n_hour = volume_demand_tot.size
hour_center = np.arange(n_hour) + 0.5
band_labels = [f"{fc:g} GHz" for fc in resolved_params.bs.loc["Fc", "value"]]
n_cat = volume.per_category.shape[1]
ue_is_indoor = resolved_params.ue.loc["IsIndoor", "value"]
ue_n_trx = resolved_params.ue.loc["NTRX", "value"]
category_labels = [f"{'/'.join(f'{n:g}' for n in dict.fromkeys(ue_n_trx[k]))} Rx, {'in  ' if ue_is_indoor[k] else 'out'}" for k in range(n_cat)]
component_labels = [comp.upper() for comp in energy.per_component.columns.values]
n_impact, n_stage = impacts.per_stage.shape
stage_labels = [stage.capitalize() for stage in impacts.per_stage.columns.values]
impact_labels = impacts.total.index.get_level_values("acronym")
impact_units = [re.sub(r"([_^])(?:\{([^}]*)\}|(.))", r"$\1{\2\3}$", unit) for unit in impacts.total.index.get_level_values("unit")]

nice_ticks = MaxNLocator(nbins=5, steps=[1, 2, 5, 10])
volume_max = volume_demand_tot.max()
volume_cat_max = volume.per_category.max(axis=None)
volume_all_max = np.nanmax([volume_max, volume_cat_max])
volume_ylim = nice_ticks.tick_values(0, 1.1 * volume_all_max)[-1]
coverage_min = qos.coverage[qos.coverage > 0].min(axis=None)
coverage_band_min = qos.coverage_per_band[qos.coverage_per_band > 0].min(axis=None)
coverage_cat_min = qos.coverage_per_category[qos.coverage_per_category > 0].min(axis=None)
coverage_all_min = np.nanmin([coverage_min, coverage_band_min, coverage_cat_min])
coverage_ylim = min(0.95, np.floor(coverage_all_min * 20) / 20)
throughput_max = qos.throughput["mean"].max()
throughput_band_max = qos.throughput_per_band.max(axis=None)
throughput_cat_max = qos.throughput_per_category.max(axis=None)
throughput_all_max = np.nanmax([throughput_max, throughput_band_max, throughput_cat_max])
throughput_ylim = nice_ticks.tick_values(0, 1.1 * throughput_all_max)[-1]
energy_ylim = nice_ticks.tick_values(0, 1.1 * energy.total["total"].max())[-1]


# ---- Hourly data traffic volume demand ----
fig, ax = plt.subplots(num="1_volume_demand", clear=True)
bar_dl = ax.bar(hour_center, volume_demand_dl, width=0.85, color="0.5", label="Downlink")
bar_ul = ax.bar(hour_center, volume_demand_ul, width=0.85, bottom=volume_demand_dl, color="0.8", label="Uplink")
(line,) = ax.plot(hour_center, volume_demand_tot, "k.:", linewidth=1.5, label="Total")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, volume_ylim)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Data traffic volume [MB/user]")
ax.legend(handles=[line, bar_ul, bar_dl], loc="upper left")
ax.set_title("Hourly data traffic volume demand per user")


# ---- Hourly downlink data traffic volume ----
fig, ax = plt.subplots(num="2_volume_served", clear=True)
handles = []
if SHOW_BREAKDOWN:
    bottoms = volume.per_band.cumsum(axis=1).shift(1, axis=1, fill_value=0)
    for k, values in volume.per_band.items():
        handles.append(ax.bar(hour_center, values, width=0.85, bottom=bottoms[k], color=COLOR_BANDS[k], label=band_labels[k]))
(line_dem,) = ax.plot(hour_center, volume_demand_dl, "x:", color="0.5", linewidth=1.5, markersize=7, label="Demand")
(line_ser,) = ax.plot(hour_center, volume.total["total"], "ko--", linewidth=1.5, markersize=7, label="Served")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, volume_ylim)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Data traffic volume [MB/user]")
ax.legend(handles=[line_dem, line_ser] + handles[::-1], loc="upper left")
ax.set_title("Hourly downlink data traffic volume per user")


if SHOW_BREAKDOWN:
    fig, ax = plt.subplots(num="2_volume_served_per_category", clear=True)
    handles = []
    for k, values in volume.per_category.items():
        handles += ax.plot(hour_center, values, "o--", linewidth=1.5, color=COLOR_CATEGORIES[k], markerfacecolor="1", label=category_labels[k] + " (avg.)")
    (line,) = ax.plot(hour_center, volume.total["total"], "ko--", linewidth=1.5, markersize=7, label="Average overall")
    ax.set_xlim(0, n_hour)
    ax.set_xticks(np.arange(0, n_hour + 1, 4))
    ax.set_ylim(0, volume_ylim)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Data traffic volume [MB/user]")
    ax.legend(handles=[line] + handles[::-1], loc="upper left")
    ax.set_title("Hourly downlink data traffic volume per user")


# ---- Hourly physical resource use ----
fig, ax = plt.subplots(num="3_resource_use", clear=True)
ax.fill_between(hour_center, qos.resources["availability"], 1.0, color="0.85", label="Deactivated")
ax.plot(hour_center, qos.resources["availability"], "x:", color="0.5", linewidth=1.5, label="Available")
ax.plot(hour_center, qos.resources["load_total"], "ko--", linewidth=1.5, markersize=7, label="Loaded")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, 1)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Physical resources [ / ]")
ax.legend(loc="lower right")
ax.set_title("Hourly downlink physical resource use")


# ---- Hourly coverage ----
fig, ax = plt.subplots(num="4_coverage", clear=True)
handles = []
if SHOW_BREAKDOWN:
    for k, values in qos.coverage_per_band.items():
        handles += ax.plot(hour_center, values, "o--", linewidth=1.5, color=COLOR_BANDS[k], markerfacecolor="1", label=band_labels[k])
(line,) = ax.plot(hour_center, qos.coverage["overall"], "ko--", linewidth=1.5, markersize=7, label="Overall")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(coverage_ylim, 1)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Share of active users covered [ / ]")
ax.legend(handles=[line] + handles[::-1], loc="lower left")
ax.set_title("Hourly downlink coverage")


if SHOW_BREAKDOWN:
    fig, ax = plt.subplots(num="4_coverage_per_category", clear=True)
    handles = []
    for k, values in qos.coverage_per_category.items():
        handles += ax.plot(hour_center, values, "o--", linewidth=1.5, color=COLOR_CATEGORIES[k], markerfacecolor="1", label=category_labels[k])
    (line,) = ax.plot(hour_center, qos.coverage["overall"], "ko--", linewidth=1.5, markersize=7, label="Overall")
    ax.set_xlim(0, n_hour)
    ax.set_xticks(np.arange(0, n_hour + 1, 4))
    ax.set_ylim(coverage_ylim, 1)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Share of active users covered [ / ]")
    ax.legend(handles=[line] + handles[::-1], loc="lower left")
    ax.set_title("Hourly downlink coverage")


# ---- Hourly downlink throughput ----
fig, ax = plt.subplots(num="5_throughput", clear=True)
handles = []
if SHOW_BREAKDOWN:
    for k, values in qos.throughput_per_band.items():
        handles += ax.plot(hour_center, values, "o--", linewidth=1.5, color=COLOR_BANDS[k], markerfacecolor="1", label=band_labels[k] + " (avg.)")
(line_avg,) = ax.plot(hour_center, qos.throughput["mean"], "ko--", linewidth=1.5, markersize=7, label="Average overall")
(line_p5,) = ax.plot(hour_center, qos.throughput["p5"], "x:", color="0.5", linewidth=1.5, markersize=7, label="5th pctl. overall")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, throughput_ylim)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Data throughput [Mbps/user]")
ax.legend(handles=[line_avg, line_p5] + handles[::-1], loc="upper left")
ax.set_title("Hourly downlink throughput per user")


if SHOW_BREAKDOWN:
    fig, ax = plt.subplots(num="5_throughput_per_category", clear=True)
    handles = []
    for k, values in qos.throughput_per_category.items():
        handles += ax.plot(hour_center, values, "o--", linewidth=1.5, color=COLOR_CATEGORIES[k], markerfacecolor="1", label=category_labels[k] + " (avg.)")
    (line_avg,) = ax.plot(hour_center, qos.throughput["mean"], "ko--", linewidth=1.5, markersize=7, label="Average overall")
    (line_p5,) = ax.plot(hour_center, qos.throughput["p5"], "x:", color="0.5", linewidth=1.5, markersize=7, label="5th pctl. overall")
    ax.set_xlim(0, n_hour)
    ax.set_xticks(np.arange(0, n_hour + 1, 4))
    ax.set_ylim(0, throughput_ylim)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Data throughput [Mbps/user]")
    ax.legend(handles=[line_avg, line_p5] + handles[::-1], loc="upper left")
    ax.set_title("Hourly downlink throughput per user")


# ---- Hourly energy consumption ----
fig, ax = plt.subplots(num="6_energy", clear=True)
handles = []
if SHOW_BREAKDOWN:
    bottoms = energy.per_band.cumsum(axis=1).shift(1, axis=1, fill_value=0)
    for k, values in energy.per_band.items():
        handles.append(ax.bar(hour_center, values, width=0.85, bottom=bottoms[k], color=COLOR_BANDS[k], label=band_labels[k]))
(line,) = ax.plot(hour_center, energy.total["total"], "ko--", linewidth=1.5, markersize=7, label="Total")
ax.set_xlim(0, n_hour)
ax.set_xticks(np.arange(0, n_hour + 1, 4))
ax.set_ylim(0, energy_ylim)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Energy consumption [Wh/BS/operator]")
ax.legend(handles=[line] + handles[::-1], loc="upper left")
ax.set_title("Hourly energy consumption per base station per operator")


if SHOW_BREAKDOWN:
    fig, ax = plt.subplots(num="6_energy_per_component", clear=True)
    handles = []
    bottoms = energy.per_component.cumsum(axis=1).shift(1, axis=1, fill_value=0)
    for k, (comp, values) in enumerate(energy.per_component.items()):
        handles.append(ax.bar(hour_center, values, width=0.85, bottom=bottoms[comp], color=COLOR_COMPONENTS[k], label=component_labels[k]))
    (line,) = ax.plot(hour_center, energy.total["total"], "ko--", linewidth=1.5, markersize=7, label="Total")
    ax.set_xlim(0, n_hour)
    ax.set_xticks(np.arange(0, n_hour + 1, 4))
    ax.set_ylim(0, energy_ylim)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Energy consumption [Wh/BS/operator]")
    ax.legend(handles=[line] + handles[::-1], loc="upper left")
    ax.set_title("Hourly energy consumption per base station per operator")


# ---- Life-cycle environmental impacts ----
shares = impacts.per_stage.div(impacts.total["total"], axis=0)
lefts = shares.cumsum(axis=1).shift(1, axis=1, fill_value=0)
y_pos = np.arange(n_impact)[::-1]
fig, ax = plt.subplots(num="7_life_cycle_impacts", clear=True)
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
fig.suptitle("Life-cycle environmental impacts per base station per operator")


# ---- Saving the figures ----
if SAVE_FIGURES:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for num in plt.get_fignums():
        fig = plt.figure(num)
        for fmt in FIGURE_FORMATS:
            fig.savefig(RESULTS_DIR / f"{fig.get_label()}.{fmt}")
    print(f"Figures saved in {RESULTS_DIR.resolve()}")


plt.show()
