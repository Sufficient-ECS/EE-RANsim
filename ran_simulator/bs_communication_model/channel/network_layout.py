"""Base station layout and user equipment samples."""

from dataclasses import dataclass

import numpy as np

from ...params import NETparams, BSparams, UEparams, SIMUparams

__all__ = ["BSlayout", "UEsample", "Positions", "create_bs_layout", "generate_ue_sample", "relative_positions"]


@dataclass(frozen=False, eq=False)
class BSlayout:
    """Base station layout.

    Attributes
    ----------
    coordinates : np.ndarray
        Base station coordinates, shape `(n_bs, 2)`, in km.
    boresights : np.ndarray
        Sector boresights shared by all base stations, shape `(n_sect,)`, in rad.
    """

    coordinates: np.ndarray
    boresights: np.ndarray


@dataclass(frozen=False, eq=False)
class UEsample:
    """User equipment sample.

    Attributes
    ----------
    coordinates : np.ndarray
        User equipment coordinates, shape `(n_ue, 2)`, in km.
    category : np.ndarray
        Category index per user equipment, shape `(n_ue,)`.
    """

    coordinates: np.ndarray
    category: np.ndarray


@dataclass(frozen=False, eq=False)
class Positions:
    """User equipment positions relative to the base stations.

    Attributes
    ----------
    distances : np.ndarray
        Horizontal distance between the user equipments and the base stations, shape `(n_ue, n_bs)`,
        in km.
    azimuths : np.ndarray
        Horizontal angle between the base station to user equipment directions and the sector
        boresights, shape `(n_ue, n_sect_net)`, in rad.
    elevations : np.ndarray
        Vertical angle of the user equipments below the horizon, shape `(n_ue, n_bs)`, in rad.
    """

    distances: np.ndarray
    azimuths: np.ndarray
    elevations: np.ndarray


def create_bs_layout(net_params: NETparams, bs_params: BSparams) -> BSlayout:
    """Create the base station layout over the simulated region.

    The base stations are placed ring by ring around the central base station at the origin, on a
    hexagonal grid for base stations with 1 or 3 sectors, and on a square grid for base stations
    with 4 sectors. The grid spacing is set such that each base station covers the area `Area`.

    Parameters
    ----------
    net_params : NETparams
        Network deployment parameters.
    bs_params : BSparams
        Base station parameters.

    Returns
    -------
    BSlayout
        Base station layout.
    """

    # System configuration
    n_bs = net_params.Nbs
    n_sect = bs_params.Nsect
    area = bs_params.Area

    # Side length of the base station cells
    if n_sect == 1:
        side = np.sqrt(2 / 3 / np.sqrt(3) * area)  # single hexagonal cell
    elif n_sect == 3:
        side = 1 / 3 * np.sqrt(2 / np.sqrt(3) * area)  # three hexagonal sectors
    elif n_sect == 4:
        side = 1 / 2 * np.sqrt(area)  # four square sectors

    # Base station coordinates
    rings = [np.zeros((1, 2))]
    n_placed = 1
    k = 1
    while n_placed < n_bs:
        if n_sect == 1:
            # Hexagonal layout of single-sector cells
            x = np.concatenate((k - 0.5 * np.arange(k + 1), k / 2 - 1 - np.arange(k - 1), -k / 2 - 0.5 * np.arange(k)))
            y = np.concatenate(([0.0], np.arange(1, k + 1), np.full(k - 1, k), np.arange(k, 0, -1)))
            half_ring = np.column_stack((np.sqrt(3) * side * x, np.sqrt(3) * side * np.sin(np.pi / 3) * y))
        elif n_sect == 3:
            # Hexagonal layout of three-sector cells
            x = np.concatenate((k - 0.5 * np.arange(k + 1), k / 2 - 1 - np.arange(k - 1), -k / 2 - 0.5 * np.arange(k)))
            y = np.concatenate(([0.0], np.arange(1, k + 1), np.full(k - 1, k), np.arange(k, 0, -1)))
            half_ring = np.column_stack((3 * side * x, 3 * side * np.sin(np.pi / 3) * y))
        elif n_sect == 4:
            # Square layout of four-sector cells
            x = k - 0.5 * np.arange(4 * k)
            y = np.concatenate((0.5 * np.arange(2 * k + 1), k - 0.5 - 0.5 * np.arange(2 * k - 1)))
            half_ring = 2 * np.sqrt(2) * side * np.column_stack((x, y))
        rings.append(np.vstack((half_ring, -half_ring)))
        n_placed += 2 * half_ring.shape[0]
        k += 1
    coordinates = np.vstack(rings)[:n_bs]

    # Sector boresights
    boresights = np.arange(n_sect) / n_sect * 2 * np.pi

    return BSlayout(coordinates=coordinates, boresights=boresights)


def generate_ue_sample(n_draw: int, bs_params: BSparams, ue_params: UEparams,
    simu_params: SIMUparams, rng: np.random.Generator) -> UEsample:
    """Generate a random sample of user equipments around the central base station.

    User equipment positions are drawn uniformly over a disk centered on the central base station,
    whose radius is `UEsamplingRange` times the radius of a disk of area `Area`. Each user equipment
    then independently belongs to category `k` with probability `CategoryDist[k]`.

    Parameters
    ----------
    n_draw : int
        Number of positions drawn, in #.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.
    simu_params : SIMUparams
        Simulation parameters.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    UEsample
        User equipment sample.
    """

    # System configuration
    area = bs_params.Area
    n_cat = ue_params.Ncat
    category_dist = ue_params.CategoryDist
    ue_sampling_range = simu_params.UEsamplingRange

    # Random coordinates
    radius = ue_sampling_range * np.sqrt(area / np.pi)
    r = radius * np.sqrt(rng.random(n_draw))
    theta = 2 * np.pi * rng.random(n_draw)
    coordinates = np.column_stack((r * np.cos(theta), r * np.sin(theta)))

    # Random categories
    category = rng.choice(n_cat, size=n_draw, p=category_dist)

    return UEsample(coordinates=coordinates, category=category)


def relative_positions(ue_sample: UEsample, bs_layout: BSlayout, bs_params: BSparams,
    ue_params: UEparams) -> Positions:
    """Relative position of each user equipment between each base station and sector in the network.

    The horizontal distance and the elevation below the horizon are shared by all the sectors of a
    base station, while the horizontal angle from the antenna direction is specific to each sector.

    Parameters
    ----------
    ue_sample : UEsample
        User equipment sample.
    bs_layout : BSlayout
        Base station layout.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.

    Returns
    -------
    Positions
        User equipment positions relative to the base stations.
    """

    # System configuration
    h_bs = bs_params.Height
    h_ue = ue_params.Height
    # Specific variables
    ue_coordinates = ue_sample.coordinates
    ue_category = ue_sample.category
    bs_coordinates = bs_layout.coordinates
    bs_boresights = bs_layout.boresights
    n_ue = ue_coordinates.shape[0]
    n_sect_net = bs_coordinates.shape[0] * bs_boresights.size

    # Distances from the base stations
    dx = ue_coordinates[:, [0]] - bs_coordinates[:, 0]
    dy = ue_coordinates[:, [1]] - bs_coordinates[:, 1]
    distances = np.hypot(dx, dy)

    # Azimuths from the sector boresights
    directions = np.arctan2(dy, dx)
    azimuths = np.mod(directions[:, :, None] - bs_boresights + np.pi, 2 * np.pi) - np.pi
    azimuths = azimuths.reshape(n_ue, n_sect_net)

    # Elevations below the horizon
    elevations = np.arctan2(h_bs - h_ue[ue_category, None], 1e3 * distances)

    return Positions(distances=distances, azimuths=azimuths, elevations=elevations)
