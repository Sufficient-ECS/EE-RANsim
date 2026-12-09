"""Link and service performance model."""

from dataclasses import dataclass

import numpy as np

from ...params import BSparams, PROTparams
from ...utils import db_to_lin
from .link_quality_model import Quality
from .scheduling import UEallocation

__all__ = ["Efficiency", "spectral_efficiency", "protocol_efficiency", "link_performance", "service_performance"]


@dataclass(frozen=False, eq=False)
class Efficiency:
    """Link-level spectral efficiency per active user equipment connected to the central base
    station.

    Attributes
    ----------
    se : np.ndarray
        Downlink spectral efficiency per band and user equipment, shape `(n_ue, n_band)`, in bps/Hz.
    """

    se: np.ndarray


def spectral_efficiency(snr_txd: np.ndarray, snr_mux: np.ndarray, rank: np.ndarray, snr_gap: float,
    snr_min: float, se_max: float) -> np.ndarray:
    """Link-level spectral efficiency, as the best of transmit diversity and spatial multiplexing,
    for one band.

    The spectral efficiency per data stream is the Shannon capacity with a capacity gap `snr_gap`,
    bounded by `se_max`, and zero below the minimum signal-to-noise ratio `snr_min`. With spatial
    multiplexing, it is multiplied by the channel rank.

    Parameters
    ----------
    snr_txd : np.ndarray
        Effective signal-to-noise ratio with transmit diversity, shape `(n_ue,)`, in dB.
    snr_mux : np.ndarray
        Effective signal-to-noise ratio with spatial multiplexing, shape `(n_ue,)`, in dB.
    rank : np.ndarray
        Channel rank, shape `(n_ue,)`, in #.
    snr_gap : float
        Capacity gap, in dB.
    snr_min : float
        Minimum signal-to-noise ratio, in dB.
    se_max : float
        Maximum spectral efficiency per data stream, in bps/Hz.

    Returns
    -------
    np.ndarray
        Link-level spectral efficiency, shape `(n_ue,)`, in bps/Hz.
    """

    se_txd = np.log2(1 + db_to_lin(snr_txd - snr_gap))
    se_mux = np.log2(1 + db_to_lin(snr_mux - snr_gap))
    se_txd_bounded = np.minimum(se_txd, se_max) * (snr_txd >= snr_min)
    se_mux_bounded = rank * np.minimum(se_mux, se_max) * (snr_mux >= snr_min)

    return np.maximum(se_txd_bounded, se_mux_bounded)


def protocol_efficiency(prot_params: PROTparams) -> np.ndarray:
    """Protocol efficiency accounting for the cyclic prefix, the control channel, and
    retransmissions, per band.

    Retransmissions assume that every transmission of a block fails independently with the target
    block error rate `BLER`, so each block requires `1 / (1 - BLER)` transmissions on average.

    Parameters
    ----------
    prot_params : PROTparams
        Protocol parameters.

    Returns
    -------
    np.ndarray
        Protocol efficiency, shape `(n_band,)`.
    """

    # Specific technology parameters
    cp_loss = prot_params.CPloss
    ctrl_loss = prot_params.CTRLloss
    bler = prot_params.BLER

    return (1 - cp_loss) * (1 - ctrl_loss) * (1 - bler)


def link_performance(quality: Quality, bs_params: BSparams, prot_params: PROTparams) -> Efficiency:
    """Link-level spectral efficiency in the downlink for the active user equipments connected to
    the central base station.

    The spectral efficiency is the best of transmit diversity and spatial multiplexing given the
    effective signal-to-noise ratios and the channel rank. User equipments that are not served get a
    zero spectral efficiency.

    Parameters
    ----------
    quality : Quality
        Link quality per active user equipment connected to the central base station.
    bs_params : BSparams
        Base station parameters.
    prot_params : PROTparams
        Protocol parameters.

    Returns
    -------
    Efficiency
        Link-level spectral efficiency per active user equipment connected to the central base
        station.
    """

    # System configuration
    n_band_act = bs_params.Nband_act
    # Specific technology parameters
    snr_gap = prot_params.SNRgap
    snr_min = prot_params.SNRmin
    se_max = prot_params.SEmax
    # Specific variables
    snr_txd = quality.snr_txd_db
    snr_mux = quality.snr_mux_db
    rank = quality.rank
    n_ue, n_band = rank.shape

    # Initialization
    efficiency = Efficiency(se=np.full((n_ue, n_band), np.nan))

    for b in range(n_band_act):
        efficiency.se[:, b] = spectral_efficiency(snr_txd[:, b], snr_mux[:, b], rank[:, b], snr_gap[b], snr_min[b], se_max[b])

    return efficiency


def service_performance(efficiency: Efficiency, ue_allocation: UEallocation, bs_params: BSparams,
    prot_params: PROTparams) -> tuple[np.ndarray, np.ndarray]:
    """Downlink throughput of the active user equipments connected to the central base station, per
    active band.

    The downlink throughput is the bandwidth available for data allocated to the user equipment,
    multiplied by its spectral efficiency, the downlink time ratio, and the protocol efficiency.

    Parameters
    ----------
    efficiency : Efficiency
        Link-level spectral efficiency per active user equipment connected to the central base
        station.
    ue_allocation : UEallocation
        Allocation of beams, spatial data layers, and bandwidth per active user equipment connected
        to the central base station.
    bs_params : BSparams
        Base station parameters.
    prot_params : PROTparams
        Protocol parameters.

    Returns
    -------
    throughput : np.ndarray
        Downlink throughput per active band and user equipment, shape `(n_ue, n_band_act)`, in
        bit/s.
    """

    # System configuration
    n_band_act = bs_params.Nband_act
    tau_dl = bs_params.TauDL[:n_band_act]
    # Specific technology parameters
    prot_eff = protocol_efficiency(prot_params)[:n_band_act]
    # Specific variables
    bw_ue = ue_allocation.bw
    se = efficiency.se

    throughput = bw_ue[:, :n_band_act] * se[:, :n_band_act] * tau_dl * prot_eff

    return throughput
