"""Communication performance of the central base station.

The communication performance is assessed per subframe in four steps:

1. The scheduler allocates beams, spatial data layers, bandwidth, and transmit power in every sector
   of the network, based on its number of active user equipments.
2. The link quality of the active user equipments connected to the central base station is computed
   against the interference from all other sectors of the network.
3. The link quality is mapped to the link performance in terms spectral efficiency per band.
4. The link performance is mapped to the service performance in terms of data throughput per band.

Sectors in the network are ordered by base station (`k = i_bs * n_sect + j_sect`).
"""

from dataclasses import dataclass, fields

import numpy as np

from ..params import BSparams, UEparams, CHANparams, TECHparams
from .radio_channels import UEcentral
from .communication import scheduler, link_quality, link_performance, service_performance

__all__ = ["COMMresults", "bs_communication_performance"]


@dataclass(frozen=True, eq=False)
class COMMresults:
    """Communication performance of the central base station.

    Attributes
    ----------
    total : np.ndarray
        Total downlink throughput per user equipment, shape `(n_ue,)`, in bit/s.
    per_band : np.ndarray
        Downlink throughput per band and user equipment, shape `(n_ue, n_band)`, in bit/s.
    """

    total: np.ndarray
    per_band: np.ndarray


def bs_communication_performance(n_ue_active_sect_net: np.ndarray, ue_central: UEcentral,
    is_ue_active: np.ndarray, bs_params: BSparams, ue_params: UEparams, chan_params: CHANparams,
    tech_params: TECHparams, rng: np.random.Generator | None = None) -> COMMresults:
    """Downlink communication performance of the central base station, for one subframe.

    Each active user equipment is served by its best sector of the central base station. Every
    sector of the network is scheduled from its number of active user equipments, which sets the
    transmit power density and beam pattern it radiates as an interferer. The resulting link quality
    of the active user equipments is mapped to their data throughput per band based on their
    spectral efficiency.

    The throughputs are NaN for inactive user equipments, and 0 for active user equipments that are
    not covered on the band or when the band is inactive.

    Parameters
    ----------
    n_ue_active_sect_net : np.ndarray
        Number of active user equipments per sector in the network, shape `(n_sect_net,)`, in #.
    ue_central : UEcentral
        User equipments connected to the central base station.
    is_ue_active : np.ndarray
        Boolean activity per user equipment connected to the central base station, shape `(n_ue,)`.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.
    chan_params : CHANparams
        Channel parameters.
    tech_params : TECHparams
        Technology parameters.
    rng : np.random.Generator, optional
        Random number generator used for the interferences and the channel ranks. If None, a
        fallback generator is created.

    Returns
    -------
    COMMresults
        Communication performance of the user equipments connected to the central base station.
    """

    # Random number generator fallback
    if rng is None:
        rng = np.random.default_rng()

    # System configuration
    n_band = bs_params.Nband
    n_band_act = bs_params.Nband_act
    # Specific technology parameters
    loss_params = tech_params.comm.loss
    prot_params = tech_params.comm.prot

    # Initialization
    n_ue = is_ue_active.size
    idx_ue_active = np.flatnonzero(is_ue_active)
    comm_results = COMMresults(total=np.full(n_ue, np.nan), per_band=np.full((n_ue, n_band), np.nan))
    comm_results.total[idx_ue_active] = 0.0
    comm_results.per_band[idx_ue_active] = 0.0

    # No active central UE
    if not np.any(is_ue_active) or n_band_act == 0:
        return comm_results

    # At least one active central UE
    ue_active = UEcentral(**{f.name: getattr(ue_central, f.name)[idx_ue_active] for f in fields(UEcentral)})
    # Scheduling
    bs_allocation, ue_allocation = scheduler(n_ue_active_sect_net, ue_active, bs_params, prot_params)
    # Link quality
    quality = link_quality(ue_active, ue_allocation, bs_allocation, bs_params, ue_params,
                           chan_params, loss_params, prot_params, rng)
    # Link performance
    efficiency = link_performance(quality, bs_params, prot_params)
    # Service performance
    throughput = service_performance(efficiency, ue_allocation, bs_params, prot_params)
    # Results
    comm_results.total[idx_ue_active] = throughput.sum(axis=1)
    comm_results.per_band[idx_ue_active, :n_band_act] = throughput

    return comm_results
