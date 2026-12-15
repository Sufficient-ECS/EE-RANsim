# EE-RANsim

**EE-RANsim** is an environmentally-extended system-level simulator for 4G/5G cellular radio access
networks (RANs). It focuses on large-cell (macro and micro), multi-band, sub-6 GHz base stations
(BSs) under the assumption of homogeneous, regular network deployment and uniformly distributed user
equipment (UEs).

For a given **hourly data traffic volume demand** per user, the simulator assesses:

- the **hourly quality of service** (QoS) delivered to UEs,
- the **hourly energy consumption** per BS,
- the **life-cycle environmental impacts** per BS across multiple impact categories.

The simulator is written in *Python* and distributed under the *GNU General Public License v3*
(GPLv3) or later.

## Simulator overview

EE-RANsim integrates the assessment of QoS, energy consumption, and life-cycle environmental impacts
for a given RAN configuration and data traffic demand. In the simulated network, multiple BSs with a
single configuration are placed ring by ring on a regular grid around a central BS, and UEs of one
or several categories are uniformly distributed in space. The central BS is considered
representative of a typical BS in this network, such that all results are given for this BS and its
UEs. Therefore, BSs at specific locations and heterogeneous networks are not modeled directly.

### General architecture

<p align="center">
  <img src="documentation/figures/integrated_ran_model.svg" width="750"
       alt="General architecture of EE-RANsim: network model and base station models, with their inputs and outputs">
</p>

The integrated simulator combines four models, each implemented separately:

- the **network model** randomly activates UEs across the network, applies the power saving
  strategies, and builds the hourly performance models of the central BS;
- the **communication performance model** generates the radio channels for UEs connected to the
  central BS, schedules physical resources in each sector, and computes communication performance
  for active UEs (including coverage and data throughput per user);
- the **power consumption model** computes the power consumption of the BS components (including
  digital baseband, analog front end, power amplification stage, active cooling systems, and
  uninterruptible power supply);
- the **life-cycle environmental impact model** computes the environmental impacts of the BS over
  its entire life cycle (including production, distribution, use, and end-of-life stages).

The communication performance, power consumption and life-cycle environmental impact models together
form the base station model, while the traffic model of the network model determines the physical
resource load.

The *physical resource load* links the network model to the communication and power models. In each
subframe, a sector is loaded when it serves at least one active UE: the loaded sectors of the
network interfere with the UEs of the central BS, degrading its QoS, and the per-sector loads of the
central BS determines its power consumption.

The code follows a *functional style*: each model is a set of functions operating on immutable
parameter and result dataclasses. Each model can thus also be used independently of the integrated
simulator.

### Simulation workflow

A full simulation runs in five steps:

1. The user-provided parameters are verified against their allowed values, completed with default
   values, and resolved into the parameter sets used by the models.
2. A Monte-Carlo simulation of UE positions, radio channels and UE activity builds one
   *hourly forward model* per active configuration of the fixed power saving strategy, relating the
   performance metrics of the central BS to its average physical resource load.
3. The forward models are transformed into a single *hourly inverse model*, relating the
   performance metrics to the downlink data traffic volume served per user.
4. The inverse model is evaluated for each hour of the input data traffic demand, which is served up
   to the saturation of the BS.
5. The hourly energy consumption of the BS feeds the use stage of the life-cycle model.

### Main features

- *Network and radio channel*: configurable BS and UE densities, propagation models in urban,
  suburban or rural environments, outdoor-to-indoor losses.
- *Base station configuration*: one or multiple frequency bands and sectors, 4G-LTE, 5G-NR or custom
  protocols, multi-antenna techniques (including adaptive beamforming), several scheduling
  strategies, radio unit types, and power amplifier architectures, identical per-band configuration
  for all sectors, configurable number of operators sharing the BS.
- *Power saving strategies*: deep-sleep, band-sleep, layer-sleep (and their combinations), applied
  at the hourly timescale (fixed strategy) or at the frame timescale (dynamic strategy).
- *Life cycle options*: configurable electricity source (grid, diesel generator, or photovoltaic
  system), BS lifetime, distribution distances, waste management route (disposal or recycling).
- *Technology parameters*: all numerical parameters of the communication, power and life-cycle
  models have default values that can be overridden, including custom protocols and power amplifier
  architectures.
- *User equipment*: configurable UE categories, each with a specific share, indoor or outdoor
  location, per-band number of transceivers and antenna gain.
- *Result breakdowns*: hourly results are given in total, per band, and per UE category or BS
  component where relevant. Environmental impacts are given per life-cycle stage and per foreground
  process for the 16 impact categories of the Environmental Footprint (EF) 3.1 method.
- *Reproducibility*: all random draws originate from a single seed, and a given active BS
  configuration is always simulated with the same draws, ensuring that power saving strategies are
  compared on a common basis. The resolved values of all parameters are returned with the results.

### Key assumptions

- *System boundaries*: only the communication components of the BSs are modeled, while support
  components, site infrastructure, the core network, and the UEs are out of scope (except for UE
  parameters affecting QoS).
- *Traffic direction*: only the downlink is assessed for QoS metrics, while the entire BS, including
  subcomponents for both the downlink and uplink, is assessed for energy consumption and life-cycle
  environmental impacts.
- *Timescales*: QoS and energy results are assessed per hour, radio channels fluctuate per frame,
  the data traffic, scheduling, and power consumption of the BS components vary per subframe.
- *Network sharing*: the operators sharing a BS are identical, the input bandwidth and transmit
  power are set per operator, the QoS is computed for one operator, the energy consumption and
  life-cycle environmental impacts are first assessed for the entire BS, then equally allocated
  among the operators.

### Life-cycle data

The environmental impacts are computed from impact assessment factors (IAFs) calculated beforehand
with the ecoinvent database version 3.10 ("allocation, cut-off by classification" system model) and
EF 3.1 method without long-term effects. These IAFs are included in the simulator (see
[`README_iafs.md`](ran_simulator/bs_life_cycle_model/data/README_iafs.md)), such that no additional
package, software or database is needed to compute the life-cycle assessment results. The unit
process inventories used to calculate the IAFs are published as Online Resource 2 of the IJLCA paper
(see [Related publications](#related-publications)).

### Additional documentation

The detailed documentation of the simulator is in [`documentation/`](documentation/). In addition,
all public functions and dataclasses of the simulator have NumPy-style docstrings, which give the
types, units and shapes of their arguments and results.

## Quick start

EE-RANsim is **not an installable package**. To use it, you have to clone or download the
repository, create a dedicated environment with the dependencies, and run a simulation script.

### 1. Create a dedicated environment

EE-RANsim requires Python 3.10 or later and four scientific libraries: numpy, scipy, pandas, and
matplotlib. Their minimum versions are given in [`environment.yml`](environment.yml) and
[`requirements.txt`](requirements.txt).

Run the following commands from the root of the repository to create the dedicated environment.

**With conda** (recommended for Spyder users):

```bash
conda env create -f environment.yml
conda activate ee-ransim
```

**With pip** and a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**To use this environment in Spyder**, install the required version of `spyder-kernels` in the
environment. If the installed version is not compatible, Spyder will indicate the required version.

```bash
conda install -c conda-forge "spyder-kernels=<version>"    # with pip: pip install "spyder-kernels==<version>"
```

Then, in Spyder, select the Python executable of the environment as interpreter
(*Tools > Preferences > Python interpreter > Use the following Python interpreter*, e.g.,
`<conda directory>/envs/ee-ransim/python.exe` on Windows or
`<conda directory>/envs/ee-ransim/bin/python` on Linux and macOS), and restart the console.

### 2. Run the reference simulation

The root of the repository contains the reference simulation script
[`reference_simulation.py`](reference_simulation.py). In this script, the simulator is called
through the function `integrated_simulator` imported from `ran_simulator`. It takes the hourly
downlink data traffic volume demand per user (in MB) as input variable, and is configured by a
dictionary of input parameters organized in six domains: `net` (network configuration), `chan`
(radio channel configuration), `bs` (base station configuration), `ue` (user equipment
configuration), `tech` (technology parameters) and `simu` (simulation parameters). Any parameter
that is not provided takes its default value. The results are pandas DataFrames, indexed by hour or
by impact category. All inputs, outputs and parameters are described in
[`documentation/`](documentation/).

The script is divided into cells (`# %%`) that can be run one by one in Spyder or another IDE. It
prints tables of results and saves the figures in `results/reference_simulation/`. Since the
script imports `ran_simulator` and saves the figures relative to the working directory, the working
directory must be the **root of the repository**.

**From Spyder**, the directory of the executed file is the working directory by default, such that
the script runs as is. In other IDEs, check the working directory of the run configuration.

**From a terminal**, at the root of the repository:

```bash
python reference_simulation.py
```

A simulation takes from about ten seconds to a few minutes on a laptop, depending on the number of
bands, the power saving strategy, and the Monte-Carlo parameters of the `simu` domain.

### 3. Run the example scripts

Other example scripts are provided in [`examples/`](examples/), which are described in
[`examples/README.md`](examples/README.md). These scripts are also divided into cells (`# %%`),
import `ran_simulator` (or some of its models), print tables of results, and save the
figures in `results/<script name>/`. Therefore, their working directory must also be the
**root of the repository**.

**From Spyder**, copy the script from `examples/` to the root of the repository, and run it there
(as the reference simulation). In other IDEs, check the working directory of the run
configuration before copying and running the scripts.

**From a terminal**, run the script as a module from the root of the repository:

```bash
python -m examples.<script_name>    # without the `.py` extension
```

In that case, there is no need to copy the script, as running it as a module (`-m`) adds the current
directory (i.e., the root of the repository) to the import path.

## Repository structure

```text
ee-ransim/
├── ran_simulator/                    Simulator code
│   ├── simulator.py                  Integrated simulator (main entry point)
│   ├── params/                       Parameter definitions and resolution
│   ├── net_model/                    Network model
│   ├── bs_communication_model/       Base station communication performance model
│   ├── bs_power_model/               Base station power consumption model
│   ├── bs_life_cycle_model/          Base station life-cycle environmental impact model
│   └── utils/                        Utility functions
├── reference_simulation.py           Reference simulation script
├── examples/                         Other example scripts
├── results/                          Figures saved by the scripts
├── documentation/                    Documentation
├── requirements.txt                  Dependencies (pip)
├── environment.yml                   Dependencies (conda)
├── CITATION.cff                      Citation metadata
├── COPYRIGHT                         Copyright notice
└── LICENSE                           GNU General Public License v3
```

## Citation

If you use EE-RANsim in your work, please cite the software as below.

```bibtex
@software{ee_ransim,
  author    = {Louis Golard and David Bol and Jérôme Louveaux},
  title     = {{Environmentally-Extended Radio Access Network simulator (EE-RANsim)}},
  version   = {1.0},
  year      = {2026},
  publisher = {Open Data @ UCLouvain},
  doi       = {[DATAVERSE DOI]},
  url       = {https://github.com/sufficient-ecs/ee-ransim}
}
```

The citation metadata of the software are also given in [`CITATION.cff`](CITATION.cff), displayed by
GitHub under *Cite this repository*.

## Related publications

The models implemented in EE-RANsim are described in the following publications:

- L\. Golard,
  *Toward environmental sustainability in mobile Internet access: An integrated parametric model for radio access networks*,
  PhD thesis, UCLouvain, 2026.
  DIAL.pr (open access): https://hdl.handle.net/2078.5/276841.
- L\. Golard, R. Dethienne, J. Louveaux, and D. Bol,
  "A parametric life-cycle model for assessing environmental impacts of 4G and 5G cellular base stations,"
  *The International Journal of Life Cycle Assessment*, 2026.
  DOI: https://doi.org/10.1007/s11367-026-02597-1.
  DIAL.pr (open access): https://hdl.handle.net/2078.5/272376.
- L\. Golard, Y. Agram, F. Rottenberg, F. Quitin, D. Bol, and J. Louveaux,
  "A parametric power model of multi-band sub-6 GHz cellular base stations using on-site measurements,"
  in *35th IEEE International Symposium on Personal, Indoor and Mobile Radio Communications (PIMRC)*, 2024.
  DOI: https://doi.org/10.1109/PIMRC59610.2024.10817448.
  DIAL.pr (open access): https://hdl.handle.net/2078.5/255329.

## License

EE-RANsim is free software distributed under the GNU General Public License v3 or later. Permissions
of this strong copyleft license are conditioned on making available complete source code of licensed
works and modifications, which include larger works using a licensed work, under the same license.
Copyright and license notices must be preserved. See [`LICENSE`](LICENSE) for the full license text
and [`COPYRIGHT`](COPYRIGHT) for the copyright notice.

## Acknowledgements

The authors of this simulator acknowledge the contributions of Youssef Agram, Prof. François
Rottenberg, and Prof. François Quitin to the development of the base station power consumption model
and of Robin Dethienne to the development of the base station life-cycle environmental impact model.

The development of the network and base station models implemented in this simulator was supported
by **Proximus**.

The development of this simulator as open-source Python software was supported by the **EECONE**
project funded by the Chips Joint Undertaking under grant agreement 101112065.

## Contact

- Dr. Louis Golard — ICTEAM/UCLouvain — <louis.golard@uclouvain.be>
- Prof. David Bol — ICTEAM/UCLouvain — <david.bol@uclouvain.be>
- Prof. Jérôme Louveaux — ICTEAM/UCLouvain — <jerome.louveaux@uclouvain.be>
