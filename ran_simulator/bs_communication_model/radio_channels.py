"""Radio channels of the user equipments connected to the central base station.

The radio channels are generated once per frame realization in five steps:

1. The network layout is created.
2. Candidate user equipments are randomly sampled around the central base station.
3. Radio channels and corresponding link budgets are computed between each candidate and every
   sector of the network.
4. The best sector of the network is selected for each candidate based on the coverage band only.
5. Only user equipments connected to sectors of the central base station are kept.

Radio channels connect user equipments to every sector of the network. Radio channel arrays have one
row per user equipment and one column per sector, ordered by base station
(`k = i_bs * n_sect + j_sect`).
"""

from dataclasses import dataclass

import numpy as np

from ..params import NETparams, CHANparams, BSparams, UEparams, TECHparams, SIMUparams
from .channel import (BSlayout, UEsample, Positions, Fading, create_bs_layout, generate_ue_sample,
                      relative_positions, generate_random_fading, propagation_loss_db,
                      link_budget_db, full_load_sir_db)

__all__ = ["UEcentral", "ue_radio_channels"]


@dataclass(frozen=False, eq=False)
class UEcentral(UEsample):
    """User equipments connected to the central base station.

    Attributes
    ----------
    coordinates : np.ndarray
        User equipment coordinates, shape `(n_ue, 2)`, in km.
    category : np.ndarray
        Category index per user equipment, shape `(n_ue,)`.
    best_sect : np.ndarray
        Index of the best sector per user equipment, shape `(n_ue,)`.
    channels_db : np.ndarray
        Gain per radio channel in the network, shape `(n_ue, n_sect_net, n_band)`, in dB.
    sir_full_db : np.ndarray
        Full-load signal-to-interference ratio per user equipment on its best sector, shape
        `(n_ue, n_band)`, in dB.
    """

    best_sect: np.ndarray
    channels_db: np.ndarray
    sir_full_db: np.ndarray


def ue_radio_channels(n_ue_sect: np.ndarray, net_params: NETparams, chan_params: CHANparams,
    bs_params: BSparams, ue_params: UEparams, tech_params: TECHparams, simu_params: SIMUparams,
    rng: np.random.Generator | None = None) -> tuple[UEcentral, BSlayout]:
    """Generate the radio channels of user equipments connected to the central base station.

    User equipments are sampled randomly around the central base station. The link budget of each
    candidate from every sector of the network is first computed on the coverage band (first band)
    only, which determines its best sector. Candidates whose best sector belongs to the central base
    station are kept until each sector gathers its target number of user equipments. The link budget
    of the kept user equipments is then completed on the other active bands, reusing their positions
    and random large-scale fading realizations (line-of-sight state, shadowing, and
    outdoor-to-indoor loss, drawn per base station and shared by its sectors).

    The size of each sample is set from the largest number of user equipments still missing in a
    sector, divided by the prior share of candidates served by a sector,
    `1 / (Nsect * UEsamplingRange**2)` in a homogeneous network. This prior sample size is
    multiplied by the margin `UEsamplingMargin`, and increased linearly with the sample index, up to
    `NUEsampleMax` samples.

    If no band is active (`Nband_act = 0`), no user equipment is sampled and `ue_central` is
    returned with undefined attributes (i.e., NaN coordinates, -1 category indexes, NaN channels).

    Parameters
    ----------
    n_ue_sect : np.ndarray
        Number of user equipments per sector of the central base station, shape `(n_sect,)`, in #.
    net_params : NETparams
        Network deployment parameters.
    chan_params : CHANparams
        Channel parameters.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.
    tech_params : TECHparams
        Technology parameters.
    simu_params : SIMUparams
        Simulation parameters.
    rng : np.random.Generator, optional
        Random number generator used for user equipment sampling and channel realizations. If None,
        a fallback generator is created.

    Returns
    -------
    ue_central : UEcentral
        User equipments connected to the central base station.
    bs_layout : BSlayout
        Base station layout of the network.

    Raises
    ------
    ValueError
        If the combination of radio propagation model, environment, and cell type is not supported.
    RuntimeError
        If some sector of the central base station still lacks user equipments after `NUEsampleMax`
        samples.
    """

    # Random number generator fallback
    if rng is None:
        rng = np.random.default_rng()

    # System configuration
    n_bs = net_params.Nbs
    n_sect = bs_params.Nsect
    n_band = bs_params.Nband
    n_band_act = bs_params.Nband_act
    # Specific technology parameters
    ref_situation = tech_params.ref
    loss_params = tech_params.comm.loss

    # BS layout
    bs_layout = create_bs_layout(net_params, bs_params)

    # Initialization of central UEs
    n_ue = n_ue_sect.sum()
    n_sect_net = n_bs * n_sect
    ue_central = UEcentral(coordinates=np.full((n_ue, 2), np.nan), category=np.full(n_ue, -1),
                           best_sect=np.repeat(np.arange(n_sect), n_ue_sect),
                           channels_db=np.full((n_ue, n_sect_net, n_band), np.nan),
                           sir_full_db=np.full((n_ue, n_band), np.nan))

    # No active central UE
    if n_ue == 0 or n_band_act == 0:
        return ue_central, bs_layout

    # At least one active central UE
    positions = Positions(distances=np.empty((n_ue, n_bs)),
                          azimuths=np.empty((n_ue, n_sect_net)),
                          elevations=np.empty((n_ue, n_bs)))
    fading = Fading(is_los=np.full((n_ue, n_bs), False),
                    shadowing_db=np.empty((n_ue, n_bs)),
                    indoor_loss_db=np.empty((n_ue, n_bs)))
    share_prior = min(1.0, 1 / (n_sect * simu_params.UEsamplingRange**2))
    sampling_margin = simu_params.UEsamplingMargin
    n_sample_max = simu_params.NUEsampleMax
    n_ue_kept = np.zeros(n_sect, dtype=int)
    idx_sect_start = np.cumsum(n_ue_sect) - n_ue_sect
    sample = 0
    while np.any(n_ue_kept < n_ue_sect):
        if sample >= n_sample_max:
            raise RuntimeError(f"User equipment sampling failed after {n_sample_max} samples: "
                               f"{n_ue_kept} UEs found for the central base station "
                               f"({n_ue_sect} UEs requested)")
        # Sample size
        n_ue_missing = n_ue_sect - n_ue_kept
        n_draw = int(np.ceil(sampling_margin * (sample + 1) * np.max(n_ue_missing) / share_prior))
        # Coverage-band channels of candidate UEs
        ue_sample = generate_ue_sample(n_draw, bs_params, ue_params, simu_params, rng)
        positions_sample = relative_positions(ue_sample, bs_layout, bs_params, ue_params)
        fading_sample = generate_random_fading(ue_sample, positions_sample, chan_params, bs_params, ue_params, rng)
        band = 0  # coverage band
        propagation_loss_cov = propagation_loss_db(ue_sample, positions_sample, fading_sample, band,
                                                   chan_params, bs_params, ue_params, ref_situation)
        channels_cov = link_budget_db(ue_sample, positions_sample, propagation_loss_cov, band,
                                      bs_params, ue_params, loss_params)
        # Cell selection on the coverage band
        best_sect = np.argmax(channels_cov, axis=1)
        idx_sample, idx_central = [], []
        for j in range(n_sect):
            idx_connected = np.flatnonzero(best_sect == j)
            idx_sample.append(idx_connected[:n_ue_missing[j]])
            n_ue_sample = idx_sample[-1].size
            idx_central.append(idx_sect_start[j] + n_ue_kept[j] + np.arange(n_ue_sample))
            n_ue_kept[j] += n_ue_sample
        idx_sample, idx_central = np.concatenate(idx_sample), np.concatenate(idx_central)
        # UEs connected to the central BS
        ue_central.coordinates[idx_central] = ue_sample.coordinates[idx_sample]
        ue_central.category[idx_central] = ue_sample.category[idx_sample]
        ue_central.channels_db[idx_central, :, 0] = channels_cov[idx_sample]
        positions.distances[idx_central] = positions_sample.distances[idx_sample]
        positions.azimuths[idx_central] = positions_sample.azimuths[idx_sample]
        positions.elevations[idx_central] = positions_sample.elevations[idx_sample]
        fading.is_los[idx_central] = fading_sample.is_los[idx_sample]
        fading.shadowing_db[idx_central] = fading_sample.shadowing_db[idx_sample]
        fading.indoor_loss_db[idx_central] = fading_sample.indoor_loss_db[idx_sample]
        # Iterate
        sample += 1

    # Channels on the other active bands
    for band in range(1, n_band_act):
        propagation_loss = propagation_loss_db(ue_central, positions, fading, band, chan_params,
                                               bs_params, ue_params, ref_situation)
        ue_central.channels_db[:, :, band] = link_budget_db(ue_central, positions, propagation_loss,
                                                            band, bs_params, ue_params, loss_params)

    # Full-load SIR
    ue_central.sir_full_db[:, :n_band_act] = full_load_sir_db(ue_central.channels_db[:, :, :n_band_act], ue_central.best_sect)

    return ue_central, bs_layout
