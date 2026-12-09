"""Radio propagation models."""

import numpy as np

__all__ = ["los_probability", "los_path_loss_db", "nlos_path_loss_db", "los_sigma_shadowing_db", "nlos_sigma_shadowing_db"]


def _verify_chan_config(model: str, environment: str, cell_type: str) -> None:
    """Verify that the combination of `model`, `environment`, and `cell_type` is supported."""
    if (model, environment, cell_type) in (("ITU", "Suburban", "macro"), ("COST231", "Rural", "macro")):
        raise ValueError(f"Unsupported radio channel configuration: radio propagation model '{model}' "
                         f"in a {environment.lower()} environment for {cell_type} cells")


def los_probability(distances: np.ndarray, model: str, environment: str, cell_type: str) -> np.ndarray:
    """Line-of-sight probability between the user equipments and the base stations.

    Parameters
    ----------
    distances : np.ndarray
        Horizontal distances between the user equipments and the base stations, any shape, in km.
    model : str
        Radio propagation model.
    environment : str
        Radio propagation environment.
    cell_type : str
        Cell type.

    Returns
    -------
    np.ndarray
        Line-of-sight probability, same shape as `distances`.
    """

    _verify_chan_config(model, environment, cell_type)
    d = distances * 1e3  # [m]

    if model == "Free-space":
        return np.ones_like(d)

    if model == "COST231":
        if cell_type == "micro":
            return (d <= 100).astype(float)
        if cell_type == "macro":
            return np.zeros_like(d)

    if model == "ITU":
        if cell_type == "micro":
            return np.where(d > 18, 18 / d + np.exp(-d / 36) * (1 - 18 / d), 1.0)
        if environment == "Urban":
            return np.where(d > 18, 18 / d + np.exp(-d / 63) * (1 - 18 / d), 1.0)
        if environment == "Rural":
            return np.where(d > 10, np.exp(-(d - 10) / 1000), 1.0)

    if model == "3GPP":
        if cell_type == "micro":
            return np.minimum(18 / d, 1) * (1 - np.exp(-d / 36)) + np.exp(-d / 36)
        if environment == "Urban":
            return np.minimum(18 / d, 1) * (1 - np.exp(-d / 63)) + np.exp(-d / 63)
        if environment == "Suburban":
            return np.where(d > 10, np.exp(-(d - 10) / 200), 1.0)
        if environment == "Rural":
            return np.where(d > 10, np.exp(-(d - 10) / 1000), 1.0)

    if model == "WINNERII":
        if cell_type == "micro":
            return np.minimum(18 / d, 1) * (1 - np.exp(-d / 36)) + np.exp(-d / 36)
        if environment == "Urban":
            return np.minimum(18 / d, 1) * (1 - np.exp(-d / 63)) + np.exp(-d / 63)
        if environment == "Suburban":
            return np.exp(-d / 200)
        if environment == "Rural":
            return np.exp(-d / 1000)


def los_path_loss_db(distances: np.ndarray, fc: float, h_bs: float, h_ue: float | np.ndarray,
    model: str, environment: str, cell_type: str) -> np.ndarray:
    """Line-of-sight path loss between the user equipments and the base stations.

    Parameters
    ----------
    distances : np.ndarray
        Horizontal distances between the user equipments and the base stations, any shape, in km.
    fc : float
        Carrier frequency, in GHz.
    h_bs : float
        Base station antenna height, in m.
    h_ue : float or np.ndarray
        User equipment antenna height, scalar or same shape as `distances`, in m.
    model : str
        Radio propagation model.
    environment : str
        Radio propagation environment.
    cell_type : str
        Cell type.

    Returns
    -------
    np.ndarray
        Line-of-sight path loss, same shape as `distances`, in dB.
    """

    _verify_chan_config(model, environment, cell_type)
    d = distances * 1e3  # [m]
    d_3d = np.hypot(d, h_bs - h_ue)  # [m]

    if model == "Free-space":
        return 20 * np.log10(d) + 20 * np.log10(fc * 1e9) + 20 * np.log10(4 * np.pi / 3e8)

    if model == "COST231":
        if cell_type == "micro":
            return 26 * np.log10(np.maximum(d, 20)) + 20 * np.log10(fc * 1e3) - 35.4
        if cell_type == "macro":
            return np.zeros_like(d)  # never used

    if model == "ITU":
        d_3d = np.maximum(d_3d, 10)
        if cell_type == "micro":
            h_bs_eff, h_ue_eff = h_bs - 1, h_ue - 1
            d_bp = 4 * h_bs_eff * h_ue_eff * fc * 1e9 / 3e8
            pl_1 = 22 * np.log10(d_3d) + 20 * np.log10(fc) + 28
            pl_2 = 40 * np.log10(d_3d) + 20 * np.log10(fc) + 28 - 9 * np.log10(d_bp**2 + (h_bs - h_ue) ** 2)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Urban":
            h_bs_eff, h_ue_eff = h_bs - 1, h_ue - 1
            d_bp = 4 * h_bs_eff * h_ue_eff * fc * 1e9 / 3e8
            pl_1 = 22 * np.log10(d_3d) + 20 * np.log10(fc) + 28
            pl_2 = 40 * np.log10(d_3d) + 20 * np.log10(fc) + 28 - 9 * np.log10(d_bp**2 + (h_bs - h_ue) ** 2)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Rural":
            d_bp = 2 * np.pi * h_bs * h_ue * fc * 1e9 / 3e8
            pl_1 = 20 * np.log10(40 * np.pi * d_3d * fc / 3) + 0.48 * np.log10(d_3d) + 0.0014 * d_3d - 0.7
            pl_2 = 20 * np.log10(40 * np.pi * d_bp * fc / 3) + 0.48 * np.log10(d_bp) + 0.0014 * d_bp - 0.7 + 40 * np.log10(d_3d / d_bp)
            return np.where(d_3d <= d_bp, pl_1, pl_2)

    if model == "3GPP":
        d_3d = np.maximum(d_3d, 10)
        if cell_type == "micro":
            h_bs_eff, h_ue_eff = h_bs - 1, h_ue - 1
            d_bp = 4 * h_bs_eff * h_ue_eff * fc * 1e9 / 3e8
            pl_1 = 22 * np.log10(d_3d) + 20 * np.log10(fc) + 28
            pl_2 = 40 * np.log10(d_3d) + 2 * np.log10(fc) + 7.8 - 18 * np.log10(h_bs_eff) - 18 * np.log10(h_ue_eff)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Urban":
            h_bs_eff, h_ue_eff = h_bs - 1, h_ue - 1
            d_bp = 4 * h_bs_eff * h_ue_eff * fc * 1e9 / 3e8
            pl_1 = 22 * np.log10(d_3d) + 20 * np.log10(fc) + 28
            pl_2 = 40 * np.log10(d_3d) + 2 * np.log10(fc) + 7.8 - 18 * np.log10(h_bs_eff) - 18 * np.log10(h_ue_eff)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Suburban":
            d_bp = 2 * np.pi * h_bs * h_ue * fc * 1e9 / 3e8
            pl_1 = 20 * np.log10(40 * np.pi * d_3d * fc / 3) + 1.57 * np.log10(d_3d) + 0.002 * d_3d - 2.31
            pl_2 = 20 * np.log10(40 * np.pi * d_bp * fc / 3) + 1.57 * np.log10(d_bp) + 0.002 * d_bp - 2.31 + 40 * np.log10(d_3d / d_bp)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Rural":
            d_bp = 2 * np.pi * h_bs * h_ue * fc * 1e9 / 3e8
            pl_1 = 20 * np.log10(40 * np.pi * d_3d * fc / 3) + 0.48 * np.log10(d_3d) + 0.0014 * d_3d - 0.7
            pl_2 = 20 * np.log10(40 * np.pi * d_bp * fc / 3) + 0.48 * np.log10(d_bp) + 0.0014 * d_bp - 0.7 + 40 * np.log10(d_3d / d_bp)
            return np.where(d_3d <= d_bp, pl_1, pl_2)

    if model == "WINNERII":
        if cell_type == "micro":
            d_3d = np.maximum(d_3d, 10)
            h_bs_eff, h_ue_eff = h_bs - 1, h_ue - 1
            d_bp = 4 * h_bs_eff * h_ue_eff * fc * 1e9 / 3e8
            pl_1 = 22.7 * np.log10(d_3d) + 20 * np.log10(fc / 5) + 41
            pl_2 = 40 * np.log10(d_3d) + 2.7 * np.log10(fc / 5) + 9.45 - 17.3 * np.log10(h_bs_eff) - 17.3 * np.log10(h_ue_eff)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Urban":
            d_3d = np.maximum(d_3d, 10)
            h_bs_eff, h_ue_eff = h_bs - 1, h_ue - 1
            d_bp = 4 * h_bs_eff * h_ue_eff * fc * 1e9 / 3e8
            pl_1 = 26 * np.log10(d_3d) + 20 * np.log10(fc / 5) + 39
            pl_2 = 40 * np.log10(d_3d) + 6 * np.log10(fc / 5) + 13.47 - 14 * np.log10(h_bs_eff) - 14 * np.log10(h_ue_eff)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Suburban":
            d_3d = np.maximum(d_3d, 30)
            d_bp = 4 * h_bs * h_ue * fc * 1e9 / 3e8
            pl_1 = 23.8 * np.log10(d_3d) + 20 * np.log10(fc / 5) + 41.2
            pl_2 = 40 * np.log10(d_3d) + 3.8 * np.log10(fc / 5) + 11.65 - 16.2 * np.log10(h_bs) - 16.2 * np.log10(h_ue)
            return np.where(d_3d <= d_bp, pl_1, pl_2)
        if environment == "Rural":
            d_3d = np.maximum(d_3d, 10)
            d_bp = 4 * h_bs * h_ue * fc * 1e9 / 3e8
            pl_1 = 21.5 * np.log10(d_3d) + 20 * np.log10(fc / 5) + 44.2
            pl_2 = 40 * np.log10(d_3d) + 1.5 * np.log10(fc / 5) + 10.5 - 18.5 * np.log10(h_bs) - 18.5 * np.log10(h_ue)
            return np.where(d_3d <= d_bp, pl_1, pl_2)


def nlos_path_loss_db(distances: np.ndarray, fc: float, h_bs: float, h_ue: float | np.ndarray,
    model: str, environment: str, cell_type: str) -> np.ndarray:
    """Non-line-of-sight path loss between the user equipments and the base stations.

    Parameters
    ----------
    distances : np.ndarray
        Horizontal distances between the user equipments and the base stations, any shape, in km.
    fc : float
        Carrier frequency, in GHz.
    h_bs : float
        Base station antenna height, in m.
    h_ue : float or np.ndarray
        User equipment antenna height, scalar or same shape as `distances`, in m.
    model : str
        Radio propagation model.
    environment : str
        Radio propagation environment.
    cell_type : str
        Cell type.

    Returns
    -------
    np.ndarray
        Non-line-of-sight path loss, same shape as `distances`, in dB.
    """

    _verify_chan_config(model, environment, cell_type)
    d = distances * 1e3  # [m]
    d_3d = np.hypot(d, h_bs - h_ue)  # [m]

    if model == "Free-space":
        return los_path_loss_db(distances, fc, h_bs, h_ue, model, environment, cell_type)  # no NLOS in free space

    if model == "COST231":
        fc_mhz = fc * 1e3
        if cell_type == "micro":
            return 38 * np.log10(np.maximum(d, 20)) + (24.5 + 1.5 * fc_mhz / 925) * np.log10(fc_mhz) - 55.9
        d_km = np.maximum(distances, 35e-3)
        if environment == "Urban":
            return (44.9 - 6.55 * np.log10(h_bs)) * np.log10(d_km) + (35.46 - 1.1 * h_ue) * np.log10(fc_mhz) + 45.5 - 13.82 * np.log10(h_bs) + 0.7 * h_ue + 3
        if environment == "Suburban":
            return (44.9 - 6.55 * np.log10(h_bs)) * np.log10(d_km) + (35.46 - 1.1 * h_ue) * np.log10(fc_mhz) + 45.5 - 13.82 * np.log10(h_bs) + 0.7 * h_ue

    if model == "ITU":
        d_3d = np.maximum(d_3d, 10)
        if cell_type == "micro":
            return 36.7 * np.log10(d_3d) + 26 * np.log10(fc) + 22.7 - 0.3 * (h_ue - 1.5)
        if environment == "Urban":
            return (43.42 - 3.1 * np.log10(h_bs)) * np.log10(d_3d) + 20 * np.log10(fc) + 31.3 - (15.07 - 3.7 * (20 / h_bs) ** 2) * np.log10(h_bs) - 0.6 * (h_ue - 1.5)
        if environment == "Rural":
            return (43.42 - 3.1 * np.log10(h_bs)) * np.log10(d_3d) + 20 * np.log10(fc) + 31.76 - (15.07 - 3.7 * (5 / h_bs) ** 2) * np.log10(h_bs) - 3.2 * np.log10(11.75 * h_ue) ** 2

    if model == "3GPP":
        d_3d = np.maximum(d_3d, 10)
        if cell_type == "micro":
            return 36.7 * np.log10(d_3d) + 26 * np.log10(fc) + 22.7
        if environment == "Urban":
            return (43.42 - 3.1 * np.log10(h_bs)) * np.log10(d_3d) + 20 * np.log10(fc) + 36.27 - (15.07 - 3.7 * (20 / h_bs) ** 2) * np.log10(h_bs) - 3.2 * np.log10(11.75 * h_ue) ** 2
        if environment == "Suburban":
            return (43.42 - 3.1 * np.log10(h_bs)) * np.log10(d_3d) + 20 * np.log10(fc) + 34.01 - (15.07 - 3.7 * (10 / h_bs) ** 2) * np.log10(h_bs) - 3.2 * np.log10(11.75 * h_ue) ** 2
        if environment == "Rural":
            return (43.42 - 3.1 * np.log10(h_bs)) * np.log10(d_3d) + 20 * np.log10(fc) + 31.76 - (15.07 - 3.7 * (5 / h_bs) ** 2) * np.log10(h_bs) - 3.2 * np.log10(11.75 * h_ue) ** 2

    if model == "WINNERII":
        if cell_type == "micro":
            # Manhattan-grid model with equal distances along both streets (d1 = d2)
            d_3d = np.maximum(d_3d, 10)
            d_street = d_3d / np.sqrt(2)
            h_bs_eff, h_ue_eff = h_bs - 1, h_ue - 1
            d_bp = 4 * h_bs_eff * h_ue_eff * fc * 1e9 / 3e8
            pl_1 = 22.7 * np.log10(d_street) + 20 * np.log10(fc / 5) + 41
            pl_2 = 40 * np.log10(d_street) + 2.7 * np.log10(fc / 5) + 9.45 - 17.3 * np.log10(h_bs_eff) - 17.3 * np.log10(h_ue_eff)
            pl_los = np.where(d_street <= d_bp, pl_1, pl_2)
            n_j = np.maximum(2.8 - 0.0024 * d_street, 1.84)
            return pl_los + 20 - 12.5 * n_j + 10 * n_j * np.log10(d_street) + 3 * np.log10(fc / 5)
        d_3d = np.maximum(d_3d, 50)
        if environment == "Urban":
            return (44.9 - 6.55 * np.log10(h_bs)) * np.log10(d_3d) + 23 * np.log10(fc / 5) + 34.46 + 5.83 * np.log10(h_bs)
        if environment == "Suburban":
            return (44.9 - 6.55 * np.log10(h_bs)) * np.log10(d_3d) + 23 * np.log10(fc / 5) + 31.46 + 5.83 * np.log10(h_bs)
        if environment == "Rural":
            return 25.1 * np.log10(d_3d) - 0.13 * (h_bs - 25) * np.log10(d_3d / 100) + 21.3 * np.log10(fc / 5) + 55.4 - 0.9 * (h_ue - 1.5)


def los_sigma_shadowing_db(model: str, environment: str, cell_type: str) -> float:
    """Standard deviation of the line-of-sight shadowing between the user equipments and the base
    stations.

    Parameters
    ----------
    model : str
        Radio propagation model.
    environment : str
        Radio propagation environment.
    cell_type : str
        Cell type.

    Returns
    -------
    float
        Shadowing standard deviation, in dB.
    """

    _verify_chan_config(model, environment, cell_type)

    if model == "Free-space":
        return 0.0

    if model == "COST231":
        if cell_type == "micro":
            return 4.0
        if cell_type == "macro":
            return 0.0  # never used

    if model == "ITU":
        if cell_type == "micro":
            return 3.0
        if environment == "Urban":
            return 4.0
        if environment == "Rural":
            return 5.0

    if model == "3GPP":
        if cell_type == "micro":
            return 3.0
        if environment == "Urban":
            return 4.0
        if environment in ("Suburban", "Rural"):
            return 5.0

    if model == "WINNERII":
        if cell_type == "micro":
            return 3.0
        if environment in ("Urban", "Suburban", "Rural"):
            return 5.0


def nlos_sigma_shadowing_db(model: str, environment: str, cell_type: str) -> float:
    """Standard deviation of the non-line-of-sight shadowing between the user equipments and the
    base stations.

    Parameters
    ----------
    model : str
        Radio propagation model.
    environment : str
        Radio propagation environment.
    cell_type : str
        Cell type.

    Returns
    -------
    float
        Shadowing standard deviation, in dB.
    """

    _verify_chan_config(model, environment, cell_type)

    if model == "Free-space":
        return 0.0

    if model == "COST231":
        if cell_type == "micro":
            return 10.0
        if environment in ("Urban", "Suburban"):
            return 8.0

    if model == "ITU":
        if cell_type == "micro":
            return 4.0
        if environment == "Urban":
            return 6.0
        if environment == "Rural":
            return 8.0

    if model == "3GPP":
        if cell_type == "micro":
            return 4.0
        if environment == "Urban":
            return 6.0
        if environment in ("Suburban", "Rural"):
            return 8.0

    if model == "WINNERII":
        if cell_type == "micro":
            return 4.0
        if environment in ("Urban", "Suburban", "Rural"):
            return 8.0
