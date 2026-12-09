"""Construction with verification of a generic parameter dataclass, and a factory for the "group"
pattern used across the technology parameters (comm, power, fpi).

Each field of a parameter dataclass is declared using the following keys:
- "description": description of the field.
- "default": the default value. A `None` default makes the field optional and leaves it as `None`.
- "unit": the physical unit, or "#" (integer), or "/" (dimensionless quantity), or "n.a."
  (categorical/boolean field).
- "scope": one of
    - "system": a single value for the whole system;
    - "band": one value per band, shape `(n_band,)`, padded with the default/truncated to `n_band`;
    - "category": one value per user equipment category, shape `(n_cat,)`, padded with the
      default/truncated to `n_cat`;
    - "category_band": one value per user equipment category and per band, shape `(n_cat, n_band)`,
      both axes padded with the default/truncated to `(n_cat, n_band)`;
    - "free": an array of arbitrary length, unrelated to `n_band` and `n_cat`, never truncated.
- "range": (lo, hi) bounds for a continuous numeric field.
- "integer": bool modifier of "range", requiring every value to be integer-valued in addition to
  lying within the bounds.
- "set": tuple of allowed discrete values (for strings, bools, or numbers restricted to a given
  list). Mutually exclusive with "range".
- "derived": describe how the value is derived for a field without a default value. Such a field may
  hold `None` elements (values derived later), left unverified.
- "overridable": True if the derived value of the field can be overridden by a user-provided value.
"""

from dataclasses import fields, field, make_dataclass
from typing import Any, TypeVar

import numpy as np

__all__ = ["verify_keys", "build_params", "fill_custom_band", "attach_attributes", "get_default",
           "make_group_params", "resolve_group_params"]

Target = TypeVar("Target")


# ---------------- Generic parameter dataclass ----------------

def verify_keys(name: str, values: dict, allowed: list | tuple) -> None:
    """Verify that every key of user-provided `values` is an `allowed` key.

    Parameters
    ----------
    name : str
        Name of `values`.
    values : dict
        User-provided values, keyed by name.
    allowed : list or tuple
        Allowed keys.

    Raises
    ------
    ValueError
        If `values` has a key that is not in `allowed`.
    """
    unknown = [key for key in values if key not in allowed]
    if unknown:
        raise ValueError(f"Unknown key(s) in {name}: {', '.join(repr(k) for k in unknown)} "
                         f"(must be one of: {', '.join(allowed)})")


def _verify_range(name: str, value: Any, bounds: tuple, integer: bool = False) -> None:
    """Verify that every element of `value` lies in [lo, hi]. If `integer` is True, also verify that
    every element is integer-valued.
    """
    value = np.asarray(value)
    if not np.issubdtype(value.dtype, np.number):
        raise ValueError(f"Invalid value for '{name}': {value} (must be numeric)")
    if integer and np.any(value % 1 != 0):
        raise ValueError(f"Invalid value for '{name}': {value} (must be an integer)")
    lo, hi = bounds
    if np.any(value < lo) or np.any(value > hi):
        raise ValueError(f"Invalid value for '{name}': {value} (must be in range [{lo}, {hi}])")


def _verify_set(name: str, value: Any, allowed: tuple) -> None:
    """Verify that every element of `value` is in the `allowed` value set."""
    value = np.ravel(np.asarray(value))
    invalid = [v for v in value if v not in allowed]
    if invalid:
        raise ValueError(f"Invalid value for '{name}': {value} "
                         f"(must be one of: {', '.join(str(a) for a in allowed)})")


def _fit_axis(value: np.ndarray, n: int, default: Any, axis: int = -1) -> np.ndarray:
    """Pad one axis of `value` with `default`, or truncate it, to `n` values."""
    axis = axis % value.ndim
    n_provided = value.shape[axis]
    if n_provided < n:
        pad_shape = list(value.shape)
        pad_shape[axis] = n - n_provided
        return np.concatenate([value, np.full(pad_shape, default)], axis=axis)
    return value[(slice(None),) * axis + (slice(0, n),)]


def build_params(params_class: type[Target], params_values: dict, n_band: int = 1, n_cat: int = 1) -> Target:
    """Verify and build a parameter dataclass instance from user-provided values.

    For each field of `params_class`, verify and use the value provided in `params_values` if
    present, otherwise falls back to the default value.

    Parameters
    ----------
    params_class : type
        Target dataclass, whose fields carry verification metadata.
    params_values : dict
        User-provided values, keyed by field name.
    n_band : int, default=1
        Number of bands, used to size and truncate band-scoped fields.
    n_cat : int, default=1
        Number of user equipment categories, used to size and truncate category-scoped fields.

    Returns
    -------
    Target
        Verified instance of `params_class`.

    Raises
    ------
    ValueError
        If a provided value has an unknown key, or violates its range or allowed set.
    """

    verify_keys(params_class.__name__, params_values, [f.name for f in fields(params_class)])
    kwargs = {}

    # Iterate over the fields
    for f in fields(params_class):
        name = f.name
        meta = f.metadata
        scope = meta["scope"]

        if name not in params_values:
            if scope == "band":
                # Fall back to the default value repeated for each band
                kwargs[name] = np.full(n_band, meta["default"])
            elif scope == "category":
                # Fall back to the default value repeated for each category
                kwargs[name] = np.full(n_cat, meta["default"])
            elif scope == "category_band":
                # Fall back to the default value repeated for each category and band
                kwargs[name] = np.full((n_cat, n_band), meta["default"])
            elif scope == "free":
                # Fall back to the default value converted as a np.ndarray
                kwargs[name] = np.atleast_1d(meta["default"])
            else:
                # Fall back to the default value
                kwargs[name] = meta["default"]
        else:
            # Field provided by the user
            value = params_values[name]
            if scope == "band":
                # Truncate provided values or pad with the default value
                value = _fit_axis(np.ravel(value), n_band, meta.get("default"))
            elif scope == "category":
                # Truncate provided values or pad with the default value
                value = _fit_axis(np.ravel(value), n_cat, meta.get("default"))
            elif scope == "category_band":
                # Truncate provided values or pad with the default value along both axes
                value = _fit_axis(_fit_axis(np.atleast_2d(value), n_cat, meta.get("default"), axis=0),
                                  n_band, meta.get("default"))
            elif scope == "free":
                # Convert provided values as a np.ndarray
                value = np.atleast_1d(value)
            if value is None and "default" in meta and meta["default"] is None:
                # Optional field left unset: nothing to verify
                pass
            elif "range" in meta:
                # Verify continuous range of values, optionally requiring integer values
                if "default" not in meta and isinstance(value, np.ndarray) and value.dtype == object:
                    # Derived field: elements left to `None` are not verified
                    _verify_range(name, np.asarray([v for v in value.ravel() if v is not None]),
                                  meta["range"], integer=meta.get("integer", False))
                else:
                    _verify_range(name, value, meta["range"], integer=meta.get("integer", False))
            elif "set" in meta:
                # Verify discrete set of values
                _verify_set(name, value, meta["set"])
            kwargs[name] = value

    # Build the parameter dataclass
    return params_class(**kwargs)


def fill_custom_band(name: str, band_values: dict, i: int, custom_values: dict, n_custom: int,
    custom_idx: int, required: bool = True) -> None:
    """Fill one band of one custom parameter from user-provided custom values.

    The custom value of `name` may be a single value, shared by all the custom bands, or one value
    for each custom band.

    Parameters
    ----------
    name : str
        Name of the parameter to fill.
    band_values : dict
        Per-band values under construction, keyed by parameter name.
    i : int
        Index of the band to fill.
    custom_values : dict
        User-provided custom values, keyed by parameter name.
    n_custom : int
        Number of custom bands.
    custom_idx : int
        Index of band `i` among the custom bands.
    required : bool, default=True
        If True, `name` must be present in `custom_values`. Otherwise, the band is left unchanged
        when `name` is missing.

    Raises
    ------
    ValueError
        If `name` is required but missing from `custom_values`, or if its number of values is
        neither 1 nor `n_custom`.
    """

    if name not in custom_values:
        if required:
            raise ValueError(f"'{name}' missing from the custom values for a custom band "
                             f"(band index {i}).")
        return
    values = np.atleast_1d(custom_values[name])
    if len(values) == 1:
        band_values[name][i] = values[0]
    elif len(values) == n_custom:
        band_values[name][i] = values[custom_idx]
    else:
        raise ValueError(f"'{name}' must have 1 value for all custom bands "
                         f"or 1 value for each of the {n_custom} custom bands, got {len(values)}.")


def attach_attributes(params_class: type[Target]) -> type[Target]:
    """Attach an "Attributes" section to the docstring of a parameter dataclass if it has any field
    (own or inherited), otherwise `__doc__` is left untouched.

    Parameters
    ----------
    params_class : type
        The dataclass to document.

    Returns
    -------
    type
        Documented `params_class` with an "Attributes" section.
    """

    class_fields = fields(params_class)
    if not class_fields:
        return params_class
    lines = ["    Attributes", "    ----------"]
    for f in class_fields:
        typ = "np.ndarray" if f.type is np.ndarray else getattr(f.type, "__name__", str(f.type))
        lines.append(f"    {f.name} : {typ}")
        desc = f.metadata.get("description", "").strip().rstrip(".") or "(no description yet)"
        unit = f.metadata.get("unit")
        unit_str = f" [{unit}]" if unit and unit != "n.a." else ""
        derived_str = f" Derived from {f.metadata['derived']}." if "derived" in f.metadata else ""
        overridable_str = " Overridable." if f.metadata.get("overridable", False) else ""
        lines.append(f"        {desc}{unit_str}.{derived_str}{overridable_str}")
    summary = (params_class.__doc__ or "").strip().split("\n")[0]
    params_class.__doc__ = summary + "\n\n" + "\n".join(lines)
    return params_class


def get_default(params_class: type, field_name: str) -> Any:
    """Return the 'default' metadata declared for a field of a parameter dataclass.

    Parameters
    ----------
    params_class : type
        Dataclass whose fields carry the metadata.
    field_name : str
        Name of the field whose declared `default` metadata to retrieve.

    Returns
    -------
    Any
        The `default` value declared in the field's metadata.

    Raises
    ------
    StopIteration
        If `params_class` has no field named `field_name`.
    """
    return next(f.metadata["default"] for f in fields(params_class) if f.name == field_name)


# ---------------- Parameter group factory ----------------

def _field_specs(fields_meta: dict) -> list:
    """Turn a {field_name: metadata_dict} mapping into the list of (name, type, field(...)) tuples
    that `make_dataclass` expects as its fields argument."""
    return [(name, np.ndarray if meta.get("scope") in ("band", "category", "category_band", "free")
            else float, field(metadata=meta)) for name, meta in fields_meta.items()]


def _doc_attributes(fields_meta: dict) -> str:
    """Build a NumPy-style 'Attributes' docstring section from field metadata."""
    if not fields_meta:
        return ""
    lines = ["    Attributes", "    ----------"]
    for name, meta in fields_meta.items():
        typ = "np.ndarray" if meta.get("scope") in ("band", "category", "category_band", "free") else "float"
        lines.append(f"    {name} : {typ}")
        desc = meta.get("description", "").strip().rstrip(".") or "(no description yet)"
        unit = meta.get("unit")
        unit_str = f" [{unit}]" if unit and unit != "n.a." else ""
        derived_str = f" Derived from {meta['derived']}." if "derived" in meta else ""
        overridable_str = " Overridable." if meta.get("overridable", False) else ""
        lines.append(f"        {desc}{unit_str}.{derived_str}{overridable_str}")
    return "\n".join(lines)


def make_group_params(name: str, label: str, common_fields: dict, extra_fields: dict | None = None,
    module: str | None = None) -> tuple[type, type, type]:
    """Create the `_XXXparamsCommon` / `_XXXparamsDefault` / `XXXparams` triplet of a parameter
    group.

    Parameters
    ----------
    name : str
        Group name (e.g. "LOSSparams") used to name the 3 classes.
    label : str
        Short label used in the generated docstrings (e.g. "loss").
    common_fields : dict
        Common field metadata between the Default and Resolved classes, keyed by field name.
    extra_fields : dict, optional
        Extra field metadata of the Resolved class, for a group whose Resolved class has more fields
        than its Default.
    module : str, optional
        `__name__` of the calling module.

    Returns
    -------
    common_class : type
        Private dataclass declaring the common parameters between `default_class` and
        `resolved_class`.
    default_class : type
        Private dataclass declaring the default parameters of the group.
    resolved_class : type
        Public dataclass declaring the resolved parameters of the group.
    """

    # Initialize extra field metadata
    extra_fields = extra_fields or {}

    # _XXXparamsCommon
    common_class = make_dataclass(f"_{name}Common", _field_specs(common_fields), frozen=True, eq=False,
                                  namespace={"__doc__": f"Identical parameters between _{name}Default and {name}."})

    # _XXXparamsDefault
    default_name = f"_{name}Default"
    default_doc = f"Default {label} parameters."
    attrs = _doc_attributes(common_fields)
    if attrs:
        default_doc += f"\n\n{attrs}"
    default_class = make_dataclass(default_name, [], bases=(common_class,), frozen=True, eq=False,
                                   namespace={"__doc__": default_doc})

    # XXXparams
    resolved_doc = f"{label[:1].upper()}{label[1:]} parameters."
    attrs = _doc_attributes({**common_fields, **extra_fields})
    if attrs:
        resolved_doc += f"\n\n{attrs}"
    resolved_class = make_dataclass(name, _field_specs(extra_fields), bases=(common_class,), frozen=True,
                                    eq=False, namespace={"__doc__": resolved_doc})

    # Calling module
    if module is not None:
        common_class.__module__ = module
        default_class.__module__ = module
        resolved_class.__module__ = module

    return common_class, default_class, resolved_class


def resolve_group_params(default: Any, common_class: type, resolved_class: type[Target],
    overrides: dict | None = None) -> Target:
    """Resolve a parameter group whose `resolved_class` has no field beyond `common_class`.

    Parameters
    ----------
    default : object
        Instance holding the default values.
    common_class : type
        Dataclass declaring the group parameters.
    resolved_class : type
        Target dataclass to resolve.
    overrides : dict, optional
        User-provided values that override the default ones.

    Returns
    -------
    Target
        Resolved instance of `resolved_class`.
    """

    # Initialize user-provided overrides
    field_names = [f.name for f in fields(common_class)]
    overrides = {key: value for key, value in (overrides or {}).items() if key in field_names}

    # Passthrough parameters
    resolved_values = {f.name: getattr(default, f.name) for f in fields(common_class)}

    # Override default values with user-provided ones
    resolved_values.update(overrides)

    return build_params(resolved_class, resolved_values)
