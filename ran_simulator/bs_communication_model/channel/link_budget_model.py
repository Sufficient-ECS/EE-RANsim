"""Link budgets between user equipments and base stations."""

from dataclasses import dataclass

import numpy as np

from ...params import CHANparams, BSparams, UEparams, REFsituation, LOSSparams
from ...utils import db_to_lin, lin_to_db
from .network_layout import UEsample, Positions
from .propagation_model import (los_probability, los_path_loss_db, nlos_path_loss_db,
                                los_sigma_shadowing_db, nlos_sigma_shadowing_db)

__all__ = ["Fading", "antenna_pattern_db", "feeder_loss_db", "tx_channel_db", "rx_channel_db",
           "generate_random_fading", "propagation_loss_db", "link_budget_db", "full_load_sir_db"]


@dataclass(frozen=False, eq=False)
class Fading:
    """Random large-scale fading per pair of user equipment and base station.

    Attributes
    ----------
    is_los : np.ndarray
        Boolean line-of-sight state per pair of user equipment and base station, shape
        `(n_ue, n_bs)`.
    shadowing_db : np.ndarray
        Shadowing per pair of user equipment and base station, shape `(n_ue, n_bs)`, in dB.
    indoor_loss_db : np.ndarray
        Outdoor-to-indoor loss at the reference frequency per pair of user equipment and base
        station, shape `(n_ue, n_bs)`, in dB.
    """

    is_los: np.ndarray
    shadowing_db: np.ndarray
    indoor_loss_db: np.ndarray


def antenna_pattern_db(azimuths: np.ndarray, elevations: np.ndarray, hpbw_horiz: float,
    hpbw_vert: float, tilt: float, loss_params: LOSSparams) -> np.ndarray:
    """Combined horizontal and vertical radiation pattern of a sector antenna, for one band.

    Parameters
    ----------
    azimuths : np.ndarray
        Horizontal angle between the base station to user equipment directions and the sector
        boresights, any shape, in rad.
    elevations : np.ndarray
        Vertical angle of the user equipments below the horizon, same shape as `azimuths`, in rad.
    hpbw_horiz : float
        Horizontal half-power beamwidth, in rad.
    hpbw_vert : float
        Vertical half-power beamwidth, in rad.
    tilt : float
        Downtilt of the antennas, in rad.
    loss_params : LOSSparams
        Loss parameters.

    Returns
    -------
    np.ndarray
        Relative antenna gain, same shape as `azimuths`, in dB.
    """

    # Specific technology parameters
    ant_att_max_horiz = loss_params.AntAttMaxHoriz
    ant_att_max_vert = loss_params.AntAttMaxVert

    # Horizontal and vertical patterns
    pattern_horiz = -np.minimum(12 * (azimuths / hpbw_horiz) ** 2, ant_att_max_horiz)
    pattern_vert = -np.minimum(12 * ((elevations - tilt) / hpbw_vert) ** 2, ant_att_max_vert)

    return -np.minimum(-(pattern_horiz + pattern_vert), ant_att_max_horiz)


def feeder_loss_db(h_bs: float, delta_cab: float, loss_params: LOSSparams) -> float:
    """Loss of the coaxial feeder cables between the radio unit and the antenna unit, for one band.

    Parameters
    ----------
    h_bs : float
        Base station antenna height, in m.
    delta_cab : float
        Relative position of the radio unit between the baseband unit and the antenna unit.
    loss_params : LOSSparams
        Loss parameters.

    Returns
    -------
    float
        Feeder loss, in dB.
    """

    # Specific technology parameter
    feeder_loss_density = loss_params.FeederLossDensity

    return h_bs * (1 - delta_cab) * feeder_loss_density


def tx_channel_db(azimuths: np.ndarray, elevations: np.ndarray, g_ant: float, hpbw_horiz: float,
    hpbw_vert: float, tilt: float, h_bs: float, delta_cab: float, loss_params: LOSSparams) -> np.ndarray:
    """Transmitter gain in the direction of user equipments, for one band.

    Parameters
    ----------
    azimuths : np.ndarray
        Horizontal angle between the base station to user equipment directions and the sector
        boresights, any shape, in rad.
    elevations : np.ndarray
        Vertical angle of the user equipments below the horizon, same shape as `azimuths`, in rad.
    g_ant : float
        Maximum total antenna gain, in dBi.
    hpbw_horiz : float
        Horizontal half-power beamwidth, in rad.
    hpbw_vert : float
        Vertical half-power beamwidth, in rad.
    tilt : float
        Downtilt of the antennas, in rad.
    h_bs : float
        Base station antenna height, in m.
    delta_cab : float
        Relative position of the radio unit between the baseband unit and the antenna unit.
    loss_params : LOSSparams
        Loss parameters.

    Returns
    -------
    np.ndarray
        Transmitter gain, same shape as `azimuths`, in dB.
    """

    antenna_pattern = antenna_pattern_db(azimuths, elevations, hpbw_horiz, hpbw_vert, tilt, loss_params)
    feeder_loss = feeder_loss_db(h_bs, delta_cab, loss_params)

    return g_ant + antenna_pattern - feeder_loss


def rx_channel_db(g_ant: np.ndarray) -> np.ndarray:
    """Receiver gain, for one band.

    Parameters
    ----------
    g_ant : np.ndarray
        Total antenna gain per user equipment, shape `(n_ue,)`, in dBi.

    Returns
    -------
    np.ndarray
        Receiver gain per user equipment, shape `(n_ue, 1)`, in dB.
    """

    return g_ant[:, None]


def generate_random_fading(ue_sample: UEsample, positions: Positions, chan_params: CHANparams,
    bs_params: BSparams, ue_params: UEparams, rng: np.random.Generator) -> Fading:
    """Generate the random large-scale fading per pair of user equipment and base station.

    Each pair is independently in line-of-sight with the probability set by the radio propagation
    model. For indoor user equipments, the line-of-sight state applies to the outdoor propagation
    path up to the building, whose walls are accounted for by the outdoor-to-indoor loss. The
    log-normal shadowing of each pair is drawn with the standard deviation of its line-of-sight
    state. The outdoor-to-indoor loss at the reference frequency for each pair with an indoor user
    equipment is drawn uniformly over the `IndoorLossRange`, and is zero for outdoor user
    equipments. All sectors of a base station share the random large-scale fading because the model
    only considers one direct propagation path from user equipments to the base station. The random
    fading is independent of the band, and shared by all bands.

    Parameters
    ----------
    ue_sample : UEsample
        User equipment sample.
    positions : Positions
        User equipment positions relative to the base stations.
    chan_params : CHANparams
        Channel parameters.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    Fading
        Random large-scale fading per pair of user equipment and base station.
    """

    # System configuration
    model = chan_params.Model
    environment = chan_params.Environment
    indoor_loss_range = chan_params.IndoorLossRange
    cell_type = bs_params.CellType
    is_indoor = ue_params.IsIndoor.astype(bool)
    # Specific variables
    ue_category = ue_sample.category
    distances = positions.distances
    n_ue, n_bs = distances.shape

    # Line-of-sight states
    p_los = los_probability(distances, model, environment, cell_type)
    is_los = rng.random((n_ue, n_bs)) < p_los

    # Shadowing
    sigma_los = los_sigma_shadowing_db(model, environment, cell_type)
    sigma_nlos = nlos_sigma_shadowing_db(model, environment, cell_type)
    sigma_shadowing = np.where(is_los, sigma_los, sigma_nlos)
    shadowing = rng.normal(0.0, sigma_shadowing)

    # Outdoor-to-indoor loss at the reference frequency, for indoor UEs only
    is_ue_indoor = is_indoor[ue_category]
    n_ue_indoor = np.count_nonzero(is_ue_indoor)
    indoor_loss = np.zeros((n_ue, n_bs))
    indoor_loss[is_ue_indoor] = rng.uniform(indoor_loss_range[0], indoor_loss_range[1], size=(n_ue_indoor, n_bs))

    return Fading(is_los=is_los, shadowing_db=shadowing, indoor_loss_db=indoor_loss)


def propagation_loss_db(ue_sample: UEsample, positions: Positions, fading: Fading, band: int,
    chan_params: CHANparams, bs_params: BSparams, ue_params: UEparams, ref_situation: REFsituation) -> np.ndarray:
    """Propagation loss per pair of user equipment and base station, for a given band.

    The propagation loss of the outdoor path depends on the distance and line-of-sight state of each
    pair of user equipment and base station. The additional pair-specific shadowing is independent
    of the band. For indoor user equipments, the propagation loss is increased by the
    outdoor-to-indoor loss, scaled from its value at the reference frequency to the carrier
    frequency of the band. The propagation loss is shared by all the sectors of the base station.

    Parameters
    ----------
    ue_sample : UEsample
        User equipment sample.
    positions : Positions
        User equipment positions relative to the base stations.
    fading : Fading
        Random large-scale fading per pair of user equipment and base station.
    band : int
        Band index.
    chan_params : CHANparams
        Channel parameters.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.
    ref_situation : REFsituation
        Reference situation.

    Returns
    -------
    np.ndarray
        Propagation loss per pair of user equipment and base station, shape `(n_ue, n_bs)`, in dB.
    """

    # System configuration
    model = chan_params.Model
    environment = chan_params.Environment
    indoor_loss_alpha = chan_params.IndoorLossAlpha
    cell_type = bs_params.CellType
    fc = bs_params.Fc[band]
    h_bs = bs_params.Height
    h_ue = ue_params.Height
    is_indoor = ue_params.IsIndoor.astype(bool)
    # Reference situation
    f_star = ref_situation.Fstar
    # Specific variables
    ue_category = ue_sample.category
    distances = positions.distances
    is_los = fading.is_los
    shadowing = fading.shadowing_db
    indoor_loss = fading.indoor_loss_db

    # Outdoor path loss
    ue_height = np.broadcast_to(h_ue[ue_category, None], distances.shape)
    propagation_loss = np.empty(distances.shape)
    propagation_loss[is_los] = los_path_loss_db(distances[is_los], fc, h_bs, ue_height[is_los],
                                                model, environment, cell_type)
    propagation_loss[~is_los] = nlos_path_loss_db(distances[~is_los], fc, h_bs, ue_height[~is_los],
                                                  model, environment, cell_type)

    # Outdoor shadowing
    propagation_loss += shadowing

    # Outdoor-to-indoor loss, scaled to the carrier frequency
    is_ue_indoor = is_indoor[ue_category]
    propagation_loss[is_ue_indoor] += indoor_loss[is_ue_indoor] * (fc / f_star) ** indoor_loss_alpha

    return propagation_loss


def link_budget_db(ue_sample: UEsample, positions: Positions, propagation_loss: np.ndarray,
    band: int, bs_params: BSparams, ue_params: UEparams, loss_params: LOSSparams) -> np.ndarray:
    """Link budget per radio channel (i.e., per pair of user equipment and network sector), for a
    given band.

    The link budget is the transmit antenna gain of the sector in the direction of the user
    equipment, minus the feeder loss and the propagation loss (including the outdoor path loss, the
    shadowing, and the potential outdoor-to-indoor loss), plus the receive antenna gain of the user
    equipment. The propagation loss of a pair of user equipment and base station applies to all the
    sectors of the base station.

    Parameters
    ----------
    ue_sample : UEsample
        User equipment sample.
    positions : Positions
        User equipment positions relative to the base stations.
    propagation_loss : np.ndarray
        Propagation loss per pair of user equipment and base station on the given band, shape
        `(n_ue, n_bs)`, in dB.
    band : int
        Band index.
    bs_params : BSparams
        Base station parameters.
    ue_params : UEparams
        User equipment parameters.
    loss_params : LOSSparams
        Loss parameters.

    Returns
    -------
    np.ndarray
        Link budget per radio channel, shape `(n_ue, n_sect_net)`, in dB.
    """

    # System configuration
    n_sect = bs_params.Nsect
    g_ant_bs = bs_params.Gant[band]
    hpbw_horiz = bs_params.HPBWhoriz[band]
    hpbw_vert = bs_params.HPBWvert[band]
    tilt = bs_params.Tilt[band]
    h_bs = bs_params.Height
    delta_cab = bs_params.DeltaCab[band]
    g_ant_ue = ue_params.Gant[:, band]
    # Specific variables
    ue_category = ue_sample.category
    azimuths = positions.azimuths
    elevations = np.repeat(positions.elevations, n_sect, axis=1)

    # Transmitter gain
    tx_gain = tx_channel_db(azimuths, elevations, g_ant_bs, hpbw_horiz, hpbw_vert, tilt, h_bs, delta_cab, loss_params)

    # Propagation loss
    propagation_loss_sect = np.repeat(propagation_loss, n_sect, axis=1)

    # Receiver gain
    rx_gain = rx_channel_db(g_ant_ue[ue_category])

    return tx_gain - propagation_loss_sect + rx_gain


def full_load_sir_db(channels: np.ndarray, best_sect: np.ndarray) -> np.ndarray:
    """Full-load signal-to-interference ratio of each user equipment on its best sector.

    Assume that all sectors in the network transmit at full power: the signal is received from the
    best sector of the user equipment, and the interference from all the other sectors. Without any
    other sector in the network, the signal-to-interference ratio is infinite.

    Parameters
    ----------
    channels : np.ndarray
        Gain per radio channel in the network, shape `(n_ue, n_sect_net, n_band)`, in dB.
    best_sect : np.ndarray
        Index of the best sector per user equipment, shape `(n_ue,)`.

    Returns
    -------
    np.ndarray
        Full-load signal-to-interference ratio per user equipment, shape `(n_ue, n_band)`, in dB.
    """

    idx_ue = np.arange(channels.shape[0])
    gains = db_to_lin(channels)
    signal = gains[idx_ue, best_sect]
    with np.errstate(divide="ignore"):
        return lin_to_db(signal / (gains.sum(axis=1) - signal))
