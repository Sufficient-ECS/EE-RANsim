"""Link quality model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...params import BSparams, UEparams, CHANparams, LOSSparams, PROTparams
from ...utils import db_to_lin, dbm_to_w, lin_to_db, w_to_dbm
from .scheduling import BSallocation, UEallocation

if TYPE_CHECKING:
    from ..radio_channels import UEcentral

__all__ = ["Quality", "noise_power_dbm", "sinr_db", "effective_snr_db", "link_quality"]


@dataclass(frozen=False, eq=False)
class Quality:
    """Link quality per active user equipment connected to the central base station.

    Attributes
    ----------
    snr_txd_db : np.ndarray
        Downlink effective signal-to-noise ratio with transmit diversity per band and user
        equipment, shape `(n_ue, n_band)`, in dB.
    snr_mux_db : np.ndarray
        Downlink effective signal-to-noise ratio with spatial multiplexing per band and user
        equipment, shape `(n_ue, n_band)`, in dB.
    rank : np.ndarray
        Downlink channel rank per band and user equipment, shape `(n_ue, n_band)`, in #.
    """

    snr_txd_db: np.ndarray
    snr_mux_db: np.ndarray
    rank: np.ndarray


def noise_power_dbm(noise_temp: float) -> float:
    """Thermal noise power density.

    Parameters
    ----------
    noise_temp : float
        Noise temperature, in K.

    Returns
    -------
    float
        Thermal noise power density, in dBm/Hz.
    """

    BOLTZMANN_CONSTANT = 1.380649e-23  # J/K

    return w_to_dbm(BOLTZMANN_CONSTANT * noise_temp)


def sinr_db(signal_dbm: np.ndarray, interference_dbm: np.ndarray, noise_dbm: float, noise_figure_db: float) -> np.ndarray:
    """Signal-to-interference-plus-noise ratio.

    Use `n_interf = 0` for a signal-to-noise ratio.

    Parameters
    ----------
    signal_dbm : np.ndarray
        Received signal power density, shape `(n_ue,)`, in dBm/Hz.
    interference_dbm : np.ndarray
        Received power density per interferer, shape `(n_ue, n_interf)`, in dBm/Hz.
    noise_dbm : float
        Thermal noise power density, in dBm/Hz.
    noise_figure_db : float
        Noise figure of the receiver, in dB.

    Returns
    -------
    np.ndarray
        Signal-to-interference-plus-noise ratio, shape `(n_ue,)`, in dB.
    """

    signal = dbm_to_w(signal_dbm)
    interference = np.sum(dbm_to_w(interference_dbm), axis=1)
    noise = dbm_to_w(noise_dbm) * db_to_lin(noise_figure_db)

    with np.errstate(divide="ignore"):
        return lin_to_db(signal / (interference + noise))


def effective_snr_db(sinr: np.ndarray, rank: np.ndarray, n_rx: np.ndarray, sinr_alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Effective signal-to-noise ratios with transmit diversity and spatial multiplexing.

    With transmit diversity, all receive antennas combine a single data stream. With spatial
    multiplexing, the receive antennas are shared between the `rank` data streams. Effective
    signal-to-noise ratios are obtained by mapping the signal-to-interference-plus-noise ratios
    using the exponent `sinr_alpha`.

    Parameters
    ----------
    sinr : np.ndarray
        Signal-to-interference-plus-noise ratio, any shape, in dB.
    rank : np.ndarray
        Channel rank, same shape as `sinr`, in #.
    n_rx : np.ndarray
        Number of receive antennas, same shape as `sinr`, in #.
    sinr_alpha : float
        Exponent of the effective signal-to-interference-plus-noise ratio mapping.

    Returns
    -------
    snr_txd : np.ndarray
        Effective signal-to-noise ratio with transmit diversity, same shape as `sinr`, in dB.
    snr_mux : np.ndarray
        Effective signal-to-noise ratio with spatial multiplexing, same shape as `sinr`, in dB.
    """

    sinr_lin = db_to_lin(sinr)
    sinr_txd_lin = n_rx * sinr_lin
    sinr_mux_lin = n_rx / rank * sinr_lin
    with np.errstate(divide="ignore"):
        snr_txd = lin_to_db((1 + sinr_txd_lin) ** sinr_alpha - 1)
        snr_mux = lin_to_db((1 + sinr_mux_lin) ** sinr_alpha - 1)

    return snr_txd, snr_mux


def link_quality(ue_active: UEcentral, ue_allocation: UEallocation, bs_allocation: BSallocation,
    bs_params: BSparams, ue_params: UEparams, chan_params: CHANparams, loss_params: LOSSparams,
    prot_params: PROTparams, rng: np.random.Generator) -> Quality:
    """Link quality indicators in the downlink for the active user equipments connected to the
    central base station.

    The received signal power density is the beam transmit power density of the serving cell,
    increased by the number of beams assigned to the user equipment. Without adaptive beamforming,
    every other cell interferes over its whole sector (single beam), with its beam transmit power
    density if it serves active user equipments and with its broadcast transmit power density
    otherwise.

    With adaptive beamforming, each beam leaks its transmit power density in the directions it does
    not cover (attenuated by `BeamAttenuation`), as the beams are not perfectly orthogonal. The user
    equipment thus receives intra-cell (multi-user) interference from the beams of its serving cell
    that are not assigned to it, with the same channel gain as the signal. Every other cell covers
    the user equipment with one of its beams independently for each user equipment, with the beam
    interference probability of the cell. It interferes with this beam plus the leakage of its other
    beams if the user equipment is covered, and with its broadcast transmit power density plus the
    leakage of all its beams otherwise. The beamforming gain of every cell is reduced by the ratio
    of installed to active transceivers determined by the power saving strategy.

    The inter-cell interference is reduced by `ICIreduction`, the intra-cell interference is not.
    The channel rank is drawn from a binomial distribution over the decorrelation of the spatial
    data layers available to the user equipment. User equipments that are not served get a rank of 0
    and effective signal-to-noise ratios of -inf.

    Parameters
    ----------
    ue_active : UEcentral
        Active user equipments connected to the central base station.
    ue_allocation : UEallocation
        Allocation of beams, spatial data layers, and bandwidth per active user equipment connected
        to the central base station.
    bs_allocation : BSallocation
        Allocation of beams and transmit power per cell in the network.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.
    chan_params : CHANparams
        Channel parameters.
    loss_params : LOSSparams
        Loss parameters.
    prot_params : PROTparams
        Protocol parameters.
    rng : np.random.Generator
        Random number generator used for the interfering beams and the channel ranks.

    Returns
    -------
    Quality
        Link quality per active user equipment connected to the central base station.
    """

    # System configuration
    noise_temp = chan_params.NoiseTemp
    rank_prob = chan_params.RankProb
    sinr_alpha = chan_params.SINRalpha
    n_band = bs_params.Nband
    n_band_act = bs_params.Nband_act
    with_abf = bs_params.WithABF
    n_trx = bs_params.NTRX
    n_trx_act = bs_params.NTRX_act
    n_trx_ue = ue_params.NTRX
    # Specific technology parameters
    noise_figure_ue = loss_params.NFue
    beam_attenuation = loss_params.BeamAttenuation
    ici_reduction = prot_params.ICIreduction
    # Specific variables
    category = ue_active.category
    best_sect = ue_active.best_sect
    channels = ue_active.channels_db
    n_ue, n_sect_net, _ = channels.shape
    n_beams_ue = ue_allocation.n_beams
    n_layer_max_ue = ue_allocation.n_layer_max
    n_beams_cell = bs_allocation.n_beams
    prob_beam_interf = bs_allocation.prob_beam_interf
    ptx_beam_dbm = bs_allocation.ptx_beam_dbm
    ptx_broad_dbm = bs_allocation.ptx_broad_dbm

    # Initialization
    quality = Quality(snr_txd_db=np.full((n_ue, n_band), np.nan),
                      snr_mux_db=np.full((n_ue, n_band), np.nan),
                      rank=np.full((n_ue, n_band), np.nan))

    # Noise and interfering sectors
    noise = noise_power_dbm(noise_temp)
    is_interf = np.arange(n_sect_net) != best_sect[:, None]

    idx_ue = np.arange(n_ue)
    for b in range(n_band_act):
        channels_b = channels[:, :, b]
        pss_trx_b = lin_to_db(n_trx[b] / n_trx_act[b]) if with_abf[b] else 0.0
        # Received signal power density
        with np.errstate(divide="ignore"):
            signal = ptx_beam_dbm[best_sect, b] + lin_to_db(n_beams_ue[:, b]) - pss_trx_b + channels_b[idx_ue, best_sect]
        # Received interference power density
        if with_abf[b]:
            # Intra-cell (multi-user) interference
            with np.errstate(divide="ignore"):
                n_beams_interf = n_beams_cell[best_sect, b] - n_beams_ue[:, b]
                interference_intra = ptx_beam_dbm[best_sect, b] + lin_to_db(n_beams_interf) - beam_attenuation - pss_trx_b + channels_b[idx_ue, best_sect]
            # Inter-cell interference
            prob_beam_interf_b = np.broadcast_to(prob_beam_interf[:, b], (n_ue, n_sect_net))
            is_beam_interf = prob_beam_interf_b == 1
            is_drawn = is_interf & (prob_beam_interf_b > 0) & (prob_beam_interf_b < 1)
            is_beam_interf[is_drawn] = rng.random(np.count_nonzero(is_drawn)) < prob_beam_interf_b[is_drawn]
            ptx_leak = db_to_lin(ptx_beam_dbm[:, b] - beam_attenuation)
            with np.errstate(divide="ignore"):
                ptx_covered_dbm = lin_to_db(db_to_lin(ptx_beam_dbm[:, b]) + np.maximum(n_beams_cell[:, b] - 1, 0) * ptx_leak)
                ptx_uncovered_dbm = lin_to_db(db_to_lin(ptx_broad_dbm[:, b]) + n_beams_cell[:, b] * ptx_leak)
            ptx_interf_dbm = np.where(is_beam_interf, ptx_covered_dbm, ptx_uncovered_dbm)
            interference_inter = np.where(is_interf, ptx_interf_dbm - pss_trx_b + channels_b - ici_reduction[b], -np.inf)
            interference = np.column_stack((interference_intra[:, None], interference_inter))
        else:
            # Inter-cell interference only
            ptx_interf_dbm = np.where(n_beams_cell[:, b] == 1, ptx_beam_dbm[:, b], ptx_broad_dbm[:, b])
            interference = np.where(is_interf, ptx_interf_dbm - pss_trx_b + channels_b - ici_reduction[b], -np.inf)
        # SINR, rank, and effective SNR, for served UEs only
        sinr = sinr_db(signal, interference, noise, noise_figure_ue)
        n_rx_ue = n_trx_ue[category, b]
        is_served = n_beams_ue[:, b] > 0
        rank = np.zeros(n_ue)
        rank[is_served] = 1 + rng.binomial(np.minimum(n_layer_max_ue[is_served, b], n_rx_ue[is_served]).astype(int) - 1, rank_prob)
        snr_txd, snr_mux = np.full(n_ue, -np.inf), np.full(n_ue, -np.inf)
        snr_txd[is_served], snr_mux[is_served] = effective_snr_db(sinr[is_served], rank[is_served], n_rx_ue[is_served], sinr_alpha)
        quality.snr_txd_db[:, b] = snr_txd
        quality.snr_mux_db[:, b] = snr_mux
        quality.rank[:, b] = rank

    return quality
