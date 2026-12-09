"""Monte-Carlo simulation for a single frame realization."""

import numpy as np

from ..params import NETparams, BSparams, SIMUparams
from .data_structures import NETstate, BSstate

__all__ = ["ue_activity_ratios", "net_frame_realizations", "net_traffic_model", "bs_central_state"]


def ue_activity_ratios(net_params: NETparams, bs_params: BSparams, simu_params: SIMUparams) -> np.ndarray:
    """Determine the range of user activity ratios to sweep during simulation.

    The user activity ratio is the fraction of subframes during which a given user is actively
    transmitting or receiving data. The sweep of `NactivityRatio - 1` ratios is set to cover the
    physical resource loads within `LoadRange`. The load corresponding to a given activity ratio is
    estimated as the share of sectors with at least one active user. The upper bound of the loads is
    limited to the load reached with all users active. A starting value of 0 is added to the final
    sweep. This sweep is used to run the hourly forward model over the full range of achievable
    network loads.

    Parameters
    ----------
    net_params : NETparams
        Network deployment parameters.
    bs_params : BSparams
        Base station parameters.
    simu_params : SIMUparams
        Simulation parameters.

    Returns
    -------
    np.ndarray
        Full sweep of user activity ratios to simulate (starting at 0), shape `(n_activity_ratio,)`.
    """

    ue_density = net_params.UEdensity
    bs_area = bs_params.Area
    n_sect = bs_params.Nsect
    load_min, load_max = simu_params.LoadRange
    n_activity_ratio = simu_params.NactivityRatio

    n_ue_sect = ue_density * bs_area / n_sect
    load_max = min(load_max, 1 - np.exp(-n_ue_sect))
    load_sweep = np.linspace(load_min, load_max, n_activity_ratio - 1)

    sweep = -np.log(1 - load_sweep) / n_ue_sect

    return np.concatenate(([0.0], sweep))


def net_frame_realizations(activity_ratios: np.ndarray, net_params: NETparams, bs_params: BSparams,
    simu_params: SIMUparams) -> np.ndarray:
    """Determine the number of frame realizations to simulate for each user activity ratio.

    The number of realizations is set to simulate about `NactiveSampleTarget` active
    (user, subframe) pairs per activity ratio, based on the expected number of users connected to
    the base station. Fewer realizations are thus needed at high activity ratios, where each
    realization activates more users. A single realization is simulated for the zero activity ratio.

    Parameters
    ----------
    activity_ratios : np.ndarray
        Sweep of user activity ratios (starting at 0, as produced by `ue_activity_ratios`), shape
        `(n_activity_ratio,)`.
    net_params : NETparams
        Network deployment parameters.
    bs_params : BSparams
        Base station parameters.
    simu_params : SIMUparams
        Simulation parameters.

    Returns
    -------
    np.ndarray
        Number of frame realizations per user activity ratio, shape `(n_activity_ratio,)`, in #.
    """

    n_ue_bs = net_params.UEdensity * bs_params.Area
    n_subframe = simu_params.Nsubframe
    n_sample_target = simu_params.NactiveSampleTarget
    n_frame_min, n_frame_max = int(simu_params.NframeRange[0]), int(simu_params.NframeRange[1])

    n_sample_per_frame = activity_ratios[1:] * n_ue_bs * n_subframe
    n_frame = np.ceil(n_sample_target / n_sample_per_frame).astype(int)

    return np.concatenate(([1], np.clip(n_frame, n_frame_min, n_frame_max)))


def net_traffic_model(activity_ratio: float, net_params: NETparams, bs_params: BSparams,
    simu_params: SIMUparams, rng: np.random.Generator | None = None) -> NETstate:
    """Randomly activate users over the network for one frame realization.

    Each user is independently and uniformly assigned to one sector of the network, then a subset of
    (user, subframe) pairs is drawn uniformly at random and marked as active, such that the overall
    ratio of active pairs matches `activity_ratio`.

    Parameters
    ----------
    activity_ratio : float
        Target ratio of (user, subframe) pairs to mark as active.
    net_params : NETparams
        Network deployment parameters.
    bs_params : BSparams
        Base station parameters.
    simu_params : SIMUparams
        Simulation parameters.
    rng : np.random.Generator, optional
        Random number generator used for user sector assignment and activity draws. If None, a
        fallback generator is created.

    Returns
    -------
    NETstate
        Network state for the frame realization.
    """

    # Random number generator fallback
    if rng is None:
        rng = np.random.default_rng()

    # Simulation size
    n_sect_net = net_params.Nbs * bs_params.Nsect
    n_ue_net = round(net_params.UEdensity * net_params.Nbs * bs_params.Area)
    n_subframe = simu_params.Nsubframe

    # Random user distribution
    ue_sect_idx = rng.integers(0, n_sect_net, size=n_ue_net)
    # Random user activation
    is_ue_active = np.full((n_ue_net, n_subframe), False)
    n_active = round(activity_ratio * is_ue_active.size)
    idx_active = rng.choice(is_ue_active.size, size=n_active, replace=False)
    is_ue_active.flat[idx_active] = True

    # Network state
    n_ue_connected_sect = np.zeros(n_sect_net, dtype=int)
    is_ue_active_sect_sf: list[np.ndarray] = []
    n_ue_active_sect_sf = np.zeros((n_sect_net, n_subframe), dtype=int)
    for i in range(n_sect_net):
        is_connected = ue_sect_idx == i
        n_ue_connected_sect[i] = np.sum(is_connected)
        is_ue_active_sect_sf.append(is_ue_active[is_connected, :])
        n_ue_active_sect_sf[i, :] = np.sum(is_ue_active_sect_sf[i], axis=0)
    is_loaded_sect_sf = n_ue_active_sect_sf > 0

    return NETstate(n_ue_connected_sect=n_ue_connected_sect, is_ue_active_sect_sf=is_ue_active_sect_sf,
                    n_ue_active_sect_sf=n_ue_active_sect_sf, is_loaded_sect_sf=is_loaded_sect_sf)


def bs_central_state(net: NETstate, bs_params: BSparams) -> BSstate:
    """Extract the state of the central base station from the network state.

    The central base station under study occupies the first sectors of `net`.

    Parameters
    ----------
    net : NETstate
        Network state for the frame realization.
    bs_params : BSparams
        Base station parameters.

    Returns
    -------
    BSstate
        State of the central base station for the frame realization.
    """

    # Detailed state
    n_sect = bs_params.Nsect
    is_ue_active_sf: list[np.ndarray] = []
    n_ue_active_sect = np.zeros(n_sect, dtype=int)
    for i in range(n_sect):
        is_active = np.any(net.is_ue_active_sect_sf[i], axis=1)
        is_ue_active_sf.append(net.is_ue_active_sect_sf[i][is_active, :])
        n_ue_active_sect[i] = np.sum(is_active)
    is_ue_active_sf = np.vstack(is_ue_active_sf)
    n_ue_active_sect_sf = net.n_ue_active_sect_sf[:n_sect, :]
    is_loaded_sect_sf = net.is_loaded_sect_sf[:n_sect, :]

    # Overall state
    n_ue_connected = int(np.sum(net.n_ue_connected_sect[:n_sect]))
    load_sf = np.mean(is_loaded_sect_sf, axis=0)

    return BSstate(n_ue_connected=n_ue_connected, n_ue_active_sect=n_ue_active_sect,
                   is_ue_active_sf=is_ue_active_sf, n_ue_active_sect_sf=n_ue_active_sect_sf,
                   is_loaded_sect_sf=is_loaded_sect_sf, load_sf=load_sf)
