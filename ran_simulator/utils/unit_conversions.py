"""Unit conversion utilities.

Provides element-wise conversions between decibels and linear scale, between dBm and watts, and
between degrees and radians. All functions accept either Python scalars or NumPy arrays.
"""

import numpy as np

__all__ = ["db_to_lin", "dbm_to_w", "deg_to_rad", "lin_to_db", "rad_to_deg", "w_to_dbm"]

_Numeric = float | np.typing.NDArray[np.floating]


def db_to_lin(db: _Numeric) -> _Numeric:
    """Convert a power ratio from decibels to linear scale.

    Parameters
    ----------
    db : float or ndarray
        Power ratio in decibels (dB).

    Returns
    -------
    float or ndarray
        Power ratio in linear scale.
    """

    return 10.0 ** (db / 10.0)


def lin_to_db(lin: _Numeric) -> _Numeric:
    """Convert a power ratio from linear scale to decibels.

    Parameters
    ----------
    lin : float or ndarray
        Power ratio in linear scale.

    Returns
    -------
    float or ndarray
        Power ratio in decibels (dB).
    """

    return 10.0 * np.log10(lin)


def dbm_to_w(dbm: _Numeric) -> _Numeric:
    """Convert a power level from dBm to watts.

    Parameters
    ----------
    dbm : float or ndarray
        Power level in dBm.

    Returns
    -------
    float or ndarray
        Power level in watts (W).
    """

    return 10.0 ** ((dbm - 30.0) / 10.0)


def w_to_dbm(w: _Numeric) -> _Numeric:
    """Convert a power level from watts to dBm.

    Parameters
    ----------
    w : float or ndarray
        Power level in watts (W).

    Returns
    -------
    float or ndarray
        Power level in dBm.
    """

    return 10.0 * np.log10(w) + 30.0


def deg_to_rad(deg: _Numeric) -> _Numeric:
    """Convert an angle from degrees to radians.

    Parameters
    ----------
    deg : float or ndarray
        Angle in degrees.

    Returns
    -------
    float or ndarray
        Angle in radians.
    """

    return deg * np.pi / 180.0


def rad_to_deg(rad: _Numeric) -> _Numeric:
    """Convert an angle from radians to degrees.

    Parameters
    ----------
    rad : float or ndarray
        Angle in radians.

    Returns
    -------
    float or ndarray
        Angle in degrees.
    """

    return rad * 180.0 / np.pi
