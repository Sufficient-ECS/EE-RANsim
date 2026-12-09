# Data

## `iafs.csv` — Impact assessment factors

Impact assessment factors (IAFs) of the reference processes used by the life-cycle
environmental impact model (`integrated_ran_model/bs_life_cycle_model/`). Each IAF gives the
environmental impact of one unit of a reference process, for one impact category.

The IAFs were calculated by background modeling with the ecoinvent 3.10 database and the
Environmental Footprint (EF) 3.1 impact assessment method. The unit process inventories used
for this calculation are published as Online Resource 2 of:

> L. Golard, R. Dethienne, J. Louveaux, D. Bol, "A parametric life-cycle model for assessing
> environmental impacts of 4G and 5G cellular base stations", *The International Journal of
> Life Cycle Assessment*, 2026. DOI: [10.1007/s11367-026-02597-1](https://doi.org/10.1007/s11367-026-02597-1)

### Format

- One row per impact category (16 EF 3.1 categories).
- Three descriptive columns:
  - `category`: name of the impact category;
  - `acronym`: abbreviated name of the impact category;
  - `unit`: unit of the impact category.
- One numeric column per reference process, named after its identifier. Each value is
  expressed in the unit of the impact category per unit of the reference process (see table below).
- Numbers are written with their shortest exact decimal representation. They are read without
  loss with `pandas.read_csv(path, float_precision="round_trip")`.

### Reference processes

| Identifier | Description | Unit |
|---|---|---|
| `e_link` | Production of the data link layer boards (baseband unit) | cm² |
| `e_phy` | Production of the physical layer boards (baseband unit) | cm² |
| `e_anci` | Production of the ancillary electronics (baseband unit) | cm² |
| `m_bbu`, `m_bbu_r` | Production of the mechanical structure of the baseband unit (primary / recycled materials) | kg |
| `e_sup` | Production of the power management and supply unit (radio unit) | cm² |
| `e_proc` | Production of the processing units (radio unit) | cm² |
| `e_trx` | Production of the transceivers (radio unit) | cm² |
| `e_pa` | Production of the power amplifiers (radio unit) | cm² |
| `m_ru`, `m_ru_r` | Production of the mechanical structure of the radio unit (primary / recycled materials) | kg |
| `e_ae` | Production of the antenna elements | kg |
| `m_au`, `m_au_r` | Production of the mechanical structure of a traditional antenna unit (primary / recycled materials) | kg |
| `m_au_aau` | Production of the mechanical structure of an active antenna unit | kg |
| `e_conv` | Production of the power converters (power supply unit) | kg |
| `e_batt` | Production of the backup batteries (power supply unit) | kg |
| `m_psu`, `m_psu_r` | Production of the mechanical structure of the power supply unit (primary / recycled materials) | kg |
| `e_opt` | Production of the optical fibers | m |
| `e_coax` | Production of the coaxial cables | m |
| `e_pwr` | Production of the power cables | m |
| `t_up` | Upstream and downstream transport of subcomponents | kg·km |
| `a_elec` | Electricity consumption for the final assembly of components | Wh |
| `m_pack` | Production and disposal of the packaging | kg |
| `t_inter` | International distribution | kg·km |
| `t_loc` | Local distribution and collection | km |
| `elec_grid` | Electricity from the grid (use stage, installation, de-installation, disassembly) | Wh |
| `elec_diesel` | Electricity from a diesel generator (use stage) | Wh |
| `elec_pv` | Electricity from photovoltaic panels (use stage) | Wh |
| `e_waste`, `e_waste_r` | Waste management of the electronic subcomponents (disposal / recycling) | kg |
| `m_waste`, `m_waste_r` | Waste management of the mechanical subcomponents (disposal / recycling) | kg |

### Custom IAFs

A custom table can be used by passing its path as `iaf_path` to `bs_life_cycle_impacts` or
`impact_assessment_factors`. It must follow the same format. Additional columns are allowed.
Column names are matched case-insensitively and must be unique regardless of case. Every
reference process selected for the simulated configuration must be present, and no value may
be missing.
