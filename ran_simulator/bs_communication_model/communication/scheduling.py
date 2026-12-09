"""Scheduling of physical resources, beams, and transmit power."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...params import BSparams, PROTparams
from ...utils import db_to_lin, w_to_dbm

if TYPE_CHECKING:
    from ..radio_channels import UEcentral

__all__ = ["BSallocation", "UEallocation", "resource_type_ratio", "transmit_power_density",
           "supported_beam_numbers", "beam_formation", "resource_allocation", "power_allocation",
           "scheduler"]


@dataclass(frozen=False, eq=False)
class BSallocation:
    """Allocation of beams and transmit power per cell in the network (i.e., per sector and band).

    Attributes
    ----------
    n_beams : np.ndarray
        Number of beams formed per cell, shape `(n_sect_net, n_band)`, in #.
    prob_beam_interf : np.ndarray
        Probability of beam interference per cell, shape `(n_sect_net, n_band)`.
    ptx_beam_dbm : np.ndarray
        Transmit power density of the beams per cell, shape `(n_sect_net, n_band)`, in dBm/Hz.
    ptx_broad_dbm : np.ndarray
        Broadcast transmit power density per cell, shape `(n_sect_net, n_band)`, in dBm/Hz.
    """

    n_beams: np.ndarray
    prob_beam_interf: np.ndarray
    ptx_beam_dbm: np.ndarray
    ptx_broad_dbm: np.ndarray


@dataclass(frozen=False, eq=False)
class UEallocation:
    """Allocation of beams, spatial data layers, and bandwidth per active user equipment connected
    to the central base station.

    Attributes
    ----------
    n_beams : np.ndarray
        Number of beams per user equipment, shape `(n_ue, n_band)`, in #.
    n_layer_max : np.ndarray
        Maximum number of spatial data layers per user equipment, shape `(n_ue, n_band)`, in #.
    bw : np.ndarray
        Bandwidth available for data per user equipment, shape `(n_ue, n_band)`, in Hz.
    """

    n_beams: np.ndarray
    n_layer_max: np.ndarray
    bw: np.ndarray


def resource_type_ratio(n_layer_max_act: np.ndarray, n_pol: np.ndarray, prot_params: PROTparams
    ) -> tuple[np.ndarray, np.ndarray]:
    """Ratios of physical resources available for data and reference signals, per band.

    The signaling time ratio scales with the maximum number of active spatial data layers per
    antenna polarization. During signaling, a fraction of the bandwidth carries the reference
    signals and another fraction is left empty.

    Parameters
    ----------
    n_layer_max_act : np.ndarray
        Maximum number of active spatial data layers, shape `(n_band,)`, in #.
    n_pol : np.ndarray
        Number of antenna polarizations, shape `(n_band,)`, in #.
    prot_params : PROTparams
        Protocol parameters.

    Returns
    -------
    data_res_ratio : np.ndarray
        Ratio of physical resources available for data, shape `(n_band,)`.
    sig_res_ratio : np.ndarray
        Ratio of physical resources carrying the reference signals, shape `(n_band,)`.
    """

    # Specific technology parameter
    tau_sig = prot_params.TauSig
    frac_sig = prot_params.FracSig
    frac_empty = prot_params.FracEmpty

    sig_time_ratio = tau_sig * n_layer_max_act / n_pol
    sig_res_ratio = sig_time_ratio * frac_sig
    empty_res_ratio = sig_time_ratio * frac_empty
    data_res_ratio = 1 - sig_res_ratio - empty_res_ratio

    return data_res_ratio, sig_res_ratio


def transmit_power_density(ptx_per_pa_full: np.ndarray, n_trx_act: np.ndarray, bw: np.ndarray,
    sig_boost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Total transmit power density of a cell, per band.

    Parameters
    ----------
    ptx_per_pa_full : np.ndarray
        Full-load transmit power per power amplifier, shape `(n_band,)`, in W.
    n_trx_act : np.ndarray
        Number of active transceivers, shape `(n_band,)`, in #.
    bw : np.ndarray
        Bandwidth, shape `(n_band,)`, in Hz.
    sig_boost : np.ndarray
        Reference signal boost, shape `(n_band,)`, in dB.

    Returns
    -------
    ptx_data : np.ndarray
        Transmit power density on data resources, shape `(n_band,)`, in W/Hz.
    ptx_sig : np.ndarray
        Transmit power density on reference signal resources, shape `(n_band,)`, in W/Hz.
    """

    ptx_data = ptx_per_pa_full * n_trx_act / bw
    ptx_sig = ptx_data * db_to_lin(sig_boost)

    return ptx_data, ptx_sig


def supported_beam_numbers(with_abf: bool, n_layer_max: float, n_pol: float) -> np.ndarray:
    """Numbers of beams that a cell can form simultaneously, for one band.

    Without adaptive beamforming, a single beam is formed. With adaptive beamforming, the number of
    beams is a power of 2 up to the maximum number of active spatial data layers per antenna
    polarization.

    Parameters
    ----------
    with_abf : bool
        Adaptive beamforming capability.
    n_layer_max : float
        Maximum number of active spatial data layers, in #.
    n_pol : float
        Number of antenna polarizations, in #.

    Returns
    -------
    np.ndarray
        Supported numbers of beams in increasing order, shape `(n_supported,)`, in #.
    """

    if not with_abf:
        return np.array([1])

    return 2 ** np.arange(int(np.log2(n_layer_max / n_pol)) + 1)


def beam_formation(n_ue: int, with_abf: bool, scheduling: str, n_beam_supported: np.ndarray) -> tuple[int, float]:
    """Number of beams formed in a cell and probability that a beam may interfere with other cells,
    for one band.

    A cell without active user equipment forms no beam and only radiates its broadcast reference
    signals. Without adaptive beamforming, a single beam covers the whole sector. With adaptive
    beamforming, the number of beams is the smallest supported number that is at least the number of
    user equipments (or the largest supported number), and is 1 when the scheduling strategy serves
    a single user equipment (`Best`). Each beam is then assumed to cover the share `1 / n_beams_max`
    of the sector, so that the formed beams interfere with other cells with probability
    `n_beams / n_beams_max`.

    Parameters
    ----------
    n_ue : int
        Number of active user equipments, in #.
    with_abf : bool
        Adaptive beamforming capability.
    scheduling : str
        Scheduling strategy.
    n_beam_supported : np.ndarray
        Supported numbers of beams in increasing order, shape `(n_supported,)`, in #.

    Returns
    -------
    n_beams : int
        Number of beams formed in the cell, in #.
    prob_beam_interf : float
        Probability of beam interference.
    """

    # No active UE
    if n_ue == 0:
        return 0, 0.0
    # Without ABF
    if not with_abf:
        return 1, 1.0
    # With ABF
    n_beams = 1 if scheduling == "Best" else n_beam_supported[min(np.searchsorted(n_beam_supported, n_ue), n_beam_supported.size - 1)]
    prob_beam_interf = n_beams / n_beam_supported[-1]

    return n_beams, prob_beam_interf


def resource_allocation(sir_full_db: np.ndarray, scheduling: str, n_beams: int, n_layer_max: float,
    bw: float, data_res_ratio: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocation of beams, spatial data layers, and bandwidth to the active user equipments
    connected to a cell.

    The user equipments are prioritized by the scheduling strategy, based on their spectral
    efficiency estimate `log2(1 + SIR)` from their full-load signal-to-interference ratio:

    - `Uniform`: in input order, with equal bandwidth shares in each beam;
    - `Proportional`: from the highest to the lowest estimate, with bandwidth shares proportional to
      the estimate in each beam;
    - `Inverse`: from the lowest to the highest estimate, with bandwidth shares inversely
      proportional to the estimate in each beam;
    - `Best`: only the user equipment with the highest estimate is served, on a single beam carrying
      all spatial data layers over the whole bandwidth. The other user equipments get no resources.

    Each beam carries `n_layer_max / n_beams` spatial data layers over the whole bandwidth available
    for data. When there are at least as many beams as user equipments, each user equipment gets its
    own beam, and the remaining beams are given to the user equipments of highest priority.
    Otherwise, the user equipments share the beams, `n_ue % n_beams` beams serving one more user
    equipment than the others. The user equipments of highest priority are placed in the beams
    serving the fewest user equipments.

    Parameters
    ----------
    sir_full_db : np.ndarray
        Full-load signal-to-interference ratio per user equipment, shape `(n_ue,)`, in dB.
    scheduling : str
        Scheduling strategy.
    n_beams : int
        Number of beams formed in the cell, in #.
    n_layer_max : float
        Maximum number of active spatial data layers, in #.
    bw : float
        Bandwidth, in Hz.
    data_res_ratio : float
        Ratio of physical resources available for data.

    Returns
    -------
    n_beams_ue : np.ndarray
        Number of beams per user equipment, shape `(n_ue,)`, in #.
    n_layer_max_ue : np.ndarray
        Maximum number of spatial data layers per user equipment, shape `(n_ue,)`, in #.
    bw_ue : np.ndarray
        Bandwidth available for data per user equipment, shape `(n_ue,)`, in Hz.
    """

    # Specific variables
    n_ue = sir_full_db.size
    bw_avail = bw * data_res_ratio
    se_estimate = np.log2(1 + db_to_lin(sir_full_db))
    if np.all(np.isposinf(se_estimate)):  # no interferer in the network
        se_estimate = np.ones(n_ue)

    # Best UE served alone
    if scheduling == "Best":
        idx_best = np.argmax(se_estimate)
        n_beams_ue, n_layer_max_ue, bw_ue = np.zeros(n_ue), np.zeros(n_ue), np.zeros(n_ue)
        n_beams_ue[idx_best], n_layer_max_ue[idx_best], bw_ue[idx_best] = 1, n_layer_max, bw_avail
        return n_beams_ue, n_layer_max_ue, bw_ue

    # All UEs served, in priority order
    if scheduling == "Uniform":
        order = np.arange(n_ue)
        weights_prio = np.ones(n_ue)
    elif scheduling == "Proportional":
        order = np.argsort(-se_estimate, kind="stable")
        weights_prio = se_estimate[order]
    elif scheduling == "Inverse":
        order = np.argsort(se_estimate, kind="stable")
        weights_prio = 1 / se_estimate[order]

    # Beams and spatial data layers, in priority order
    n_beams_prio = np.ones(n_ue)
    n_beams_prio[:max(n_beams - n_ue, 0)] += 1
    n_layer_max_prio = n_layer_max / n_beams * n_beams_prio

    # Beam of each user equipment, in priority order
    n_ue_per_beam = n_ue // n_beams
    n_beams_large = n_ue % n_beams
    beam_sizes = np.concatenate((np.full(n_beams_large, n_ue_per_beam + 1), np.full(n_beams - n_beams_large, n_ue_per_beam)))
    beam_sizes = beam_sizes[::-1]
    beam_prio = np.repeat(np.arange(n_beams), beam_sizes)

    # Bandwidth shares in each beam, in priority order
    bw_prio = bw_avail * weights_prio / np.bincount(beam_prio, weights=weights_prio)[beam_prio]

    # Results, in input order
    n_beams_ue, n_layer_max_ue, bw_ue = np.empty(n_ue), np.empty(n_ue), np.empty(n_ue)
    n_beams_ue[order], n_layer_max_ue[order], bw_ue[order] = n_beams_prio, n_layer_max_prio, bw_prio

    return n_beams_ue, n_layer_max_ue, bw_ue


def power_allocation(with_abf: bool, ptx_data: float, ptx_sig: float, sig_res_ratio: float,
    n_beams: int, n_beams_max: float) -> tuple[float, float]:
    """Allocation of the transmit power density in a cell.

    The data transmit power is shared equally between the formed beams. The reference signals are
    broadcast over the whole cell and their average power density is the boosted power density
    multiplied by their share of physical resources.

    Parameters
    ----------
    with_abf : bool
        Adaptive beamforming capability.
    ptx_data : float
        Transmit power density on data resources, in W/Hz.
    ptx_sig : float
        Transmit power density on reference signal resources, in W/Hz.
    sig_res_ratio : float
        Ratio of physical resources carrying the reference signals.
    n_beams : int
        Number of beams formed in the cell, in #.
    n_beams_max : int
        Maximum number of beams supported, in #.

    Returns
    -------
    ptx_beam : float
        Transmit power density of the beams, in W/Hz.
    ptx_broad : float
        Broadcast transmit power density, in W/Hz.
    """

    ptx_broad = ptx_sig * sig_res_ratio * (1 / n_beams_max if with_abf else 1.0)
    ptx_beam = ptx_data / n_beams if n_beams > 0 else 0.0

    return ptx_beam, ptx_broad


def scheduler(n_ue_active_sect_net: np.ndarray, ue_active: UEcentral, bs_params: BSparams,
    prot_params: PROTparams) -> tuple[BSallocation, UEallocation]:
    """Downlink allocation beams, transmit power, spatial data layers, and bandwidth in every cell
    of the network.

    Every cell in the network is scheduled from its number of active user equipments, which
    determines the beam pattern and transmit power it radiates as an interferer. User-level
    allocations are kept for the central base station only. A sector without active user equipment
    only radiates its broadcast reference signals.

    Parameters
    ----------
    n_ue_active_sect_net : np.ndarray
        Number of active user equipments per sector in the network, shape `(n_sect_net,)`, in #.
    ue_active : UEcentral
        Active user equipments connected to the central base station.
    bs_params : BSparams
        Base station parameters.
    prot_params : PROTparams
        Protocol parameters.

    Returns
    -------
    bs_allocation : BSallocation
        Allocation of beams and transmit power per cell in the network.
    ue_allocation : UEallocation
        Allocation of beams, spatial data layers, and bandwidth per active user equipment connected
        to the central base station.
    """

    # System configuration
    n_sect = bs_params.Nsect
    n_band = bs_params.Nband
    n_band_act = bs_params.Nband_act
    bw = bs_params.BW * 1e6
    scheduling = bs_params.Scheduling
    with_abf = bs_params.WithABF
    n_layer_max_act = bs_params.NlayerMax_act
    n_trx_act = bs_params.NTRX_act
    n_pol = bs_params.Npol
    ptx_per_pa_full = bs_params.PTXperPA_full
    sig_boost = bs_params.SigBoost
    # Specific variables
    best_sect = ue_active.best_sect
    sir_full_db = ue_active.sir_full_db

    # Resource type ratios and transmit power densities
    data_res_ratio, sig_res_ratio = resource_type_ratio(n_layer_max_act, n_pol, prot_params)
    ptx_data, ptx_sig = transmit_power_density(ptx_per_pa_full, n_trx_act, bw, sig_boost)

    # Initialization
    n_sect_net = n_ue_active_sect_net.size
    n_ue = n_ue_active_sect_net[:n_sect].sum()
    bs_allocation = BSallocation(n_beams=np.full((n_sect_net, n_band), np.nan),
                                 prob_beam_interf=np.full((n_sect_net, n_band), np.nan),
                                 ptx_beam_dbm=np.full((n_sect_net, n_band), np.nan),
                                 ptx_broad_dbm=np.full((n_sect_net, n_band), np.nan))
    ue_allocation = UEallocation(n_beams=np.full((n_ue, n_band), np.nan),
                                 n_layer_max=np.full((n_ue, n_band), np.nan),
                                 bw=np.full((n_ue, n_band), np.nan))

    for b in range(n_band_act):
        n_beam_supported = supported_beam_numbers(with_abf[b], n_layer_max_act[b], n_pol[b])
        n_beams_max = n_beam_supported[-1]
        for k in range(n_sect_net):
            n_ue_k = n_ue_active_sect_net[k]
            # Beam formation
            n_beams_bs, prob_beam_interf = beam_formation(n_ue_k, with_abf[b], scheduling[b], n_beam_supported)
            bs_allocation.n_beams[k, b] = n_beams_bs
            bs_allocation.prob_beam_interf[k, b] = prob_beam_interf
            # Power allocation
            ptx_beam, ptx_broad = power_allocation(with_abf[b], ptx_data[b], ptx_sig[b], sig_res_ratio[b], n_beams_bs, n_beams_max)
            with np.errstate(divide="ignore"):
                bs_allocation.ptx_beam_dbm[k, b] = w_to_dbm(ptx_beam)
                bs_allocation.ptx_broad_dbm[k, b] = w_to_dbm(ptx_broad)
            # Resource allocation, for central sectors only
            if k < n_sect and n_ue_k > 0:
                is_sect_k = best_sect == k
                n_beams_ue, n_layer_max_ue, bw_ue = resource_allocation(sir_full_db[is_sect_k, b], scheduling[b], n_beams_bs,
                                                                        n_layer_max_act[b], bw[b], data_res_ratio[b])
                ue_allocation.n_beams[is_sect_k, b] = n_beams_ue
                ue_allocation.n_layer_max[is_sect_k, b] = n_layer_max_ue
                ue_allocation.bw[is_sect_k, b] = bw_ue

    return bs_allocation, ue_allocation
