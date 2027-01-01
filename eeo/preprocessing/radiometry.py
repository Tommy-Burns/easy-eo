"""Radiometric conversion from stored digital numbers to physical units.

Satellite products store scaled integers rather than physical surface
reflectance: Sentinel-2 Level-2A applies ``BOA_QUANTIFICATION_VALUE`` and, from
processing baseline 04.00 onward, a per-band ``BOA_ADD_OFFSET``; Landsat
Collection 2 Level-2 applies per-band ``REFLECTANCE_MULT`` /
``REFLECTANCE_ADD`` coefficients. :func:`to_reflectance` reads those
coefficients from ``attrs`` and streams the conversion block-wise into
``float32``.

References
----------
Sentinel-2 Level-2A processing baseline 04.00 radiometric offset:
https://sentiwiki.copernicus.eu/web/s2-processing

Landsat Collection 2 Level-2 Science Product Guides:
LSDS-1619 (Landsat 8-9) and LSDS-1618 (Landsat 4-7):
https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import rasterio as rio

from eeo.common import get_nodata
from eeo.core.adapters import RasterioAdapter
from eeo.core.blockwise import block_windows, resolve_block_shape
from eeo.core.core import EEORasterDataset
from eeo.core.decorators import eeo_raster_op
from eeo.core.exceptions import ValidationError
from eeo.io._bands import SENTINEL2, BandInfo, landsat_bands, resolve_band

_LANDSAT_MISSION = re.compile(r"^landsat\s+(\d+)$", re.IGNORECASE)

# Values recorded in attrs["radiometry"] after conversion, so a second call
# fails loudly instead of double-scaling physical values.
_CONVERTED_RADIOMETRY = frozenset({"reflectance", "temperature", "reflectance+temperature"})


@dataclass(frozen=True)
class _BandTransform:
    """Linear conversion ``raw * scale + offset`` for one band, or passthrough."""

    kind: str
    scale: float | None = None
    offset: float = 0.0
    unit: str | None = None

    @property
    def is_scaled(self) -> bool:
        return self.scale is not None


def _sensor_table(mission: object) -> tuple[str, dict[str, BandInfo]] | None:
    """Return ``(family, band_table)`` for a mission string, or None."""
    if not isinstance(mission, str):
        return None
    name = mission.strip()
    if name.casefold().startswith("sentinel-2"):
        return "sentinel2", SENTINEL2
    match = _LANDSAT_MISSION.match(name)
    if match is not None:
        return "landsat", landsat_bands(int(match.group(1)))
    return None


def _band_info(
    table: Mapping[str, BandInfo],
    band_index: int,
    band_ids: Any,
    band_names: list[str | None],
) -> BandInfo:
    """Resolve the :class:`BandInfo` for one 0-based band position."""
    candidates: list[str] = []
    if isinstance(band_ids, (list, tuple)) and band_index < len(band_ids):
        band_id = band_ids[band_index]
        if isinstance(band_id, str) and band_id.strip():
            candidates.append(band_id)
    if band_index < len(band_names):
        band_name = band_names[band_index]
        if isinstance(band_name, str) and band_name.strip():
            candidates.append(band_name)

    for candidate in candidates:
        try:
            return resolve_band(candidate, table)
        except ValidationError:
            continue

    label = candidates[0] if candidates else f"band {band_index + 1}"
    raise ValidationError(
        f"cannot determine radiometric scaling for {label!r}; it does not match any "
        f"known band in this mission's table"
    )


def _sentinel2_transform(info: BandInfo, attrs: Mapping[str, Any]) -> _BandTransform:
    """Build the conversion spec for one Sentinel-2 L2A band."""
    if info.kind in ("quality", "ancillary"):
        return _BandTransform(kind=info.kind)

    quantification = attrs.get("quantification_value")
    if quantification is None:
        raise ValidationError(
            "cannot convert Sentinel-2 dataset to reflectance: attrs['quantification_value'] "
            "is missing. Load the scene with load_sentinel2() so radiometric metadata is preserved."
        )
    try:
        q_value = float(quantification)
    except (TypeError, ValueError) as err:
        raise ValidationError(
            f"attrs['quantification_value'] must be a non-zero number; got {quantification!r}"
        ) from err
    if q_value == 0.0:
        raise ValidationError("attrs['quantification_value'] must be non-zero; got 0")

    offsets = attrs.get("band_offsets") or {}
    if isinstance(offsets, Mapping) and offsets:
        if info.band_id not in offsets:
            raise ValidationError(
                f"cannot convert Sentinel-2 band {info.common_name!r} ({info.band_id}) to "
                f"reflectance: attrs['band_offsets'] is present but missing an entry for "
                f"{info.band_id!r}"
            )
        raw_offset = offsets[info.band_id]
    else:
        raw_offset = 0.0
    try:
        offset = float(raw_offset)
    except (TypeError, ValueError) as err:
        raise ValidationError(
            f"BOA_ADD_OFFSET for band {info.band_id!r} must be a number; got {raw_offset!r}"
        ) from err

    # (DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE == DN * (1/Q) + (offset/Q)
    return _BandTransform(
        kind=info.kind, scale=1.0 / q_value, offset=offset / q_value, unit="reflectance"
    )


def _landsat_pair(
    attrs: Mapping[str, Any], attr_name: str, info: BandInfo, target: str
) -> tuple[float, float]:
    """Read a validated ``(mult, add)`` pair for one Landsat band."""
    scaling = attrs.get(attr_name)
    if not isinstance(scaling, Mapping) or info.band_id not in scaling:
        raise ValidationError(
            f"cannot convert Landsat band {info.common_name!r} ({info.band_id}) to {target}: "
            f"attrs[{attr_name!r}] is missing coefficients for {info.band_id!r}. "
            "Load the scene with load_landsat() so radiometric metadata is preserved."
        )
    pair = scaling[info.band_id]
    if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
        raise ValidationError(
            f"attrs[{attr_name!r}][{info.band_id!r}] must be a (mult, add) pair; got {pair!r}"
        )
    try:
        return float(pair[0]), float(pair[1])
    except (TypeError, ValueError) as err:
        raise ValidationError(
            f"scaling coefficients for band {info.band_id!r} must be numbers; got {pair!r}"
        ) from err


def _landsat_transform(info: BandInfo, attrs: Mapping[str, Any]) -> _BandTransform:
    """Build the conversion spec for one Landsat Collection 2 L2 band."""
    if info.kind in ("quality", "ancillary"):
        return _BandTransform(kind=info.kind)
    if info.kind == "temperature":
        mult, add = _landsat_pair(attrs, "temperature_scaling", info, "kelvin")
        return _BandTransform(kind=info.kind, scale=mult, offset=add, unit="K")

    mult, add = _landsat_pair(attrs, "reflectance_scaling", info, "reflectance")
    return _BandTransform(kind=info.kind, scale=mult, offset=add, unit="reflectance")


def _stac_scaling_for(
    attrs: Mapping[str, Any],
    band_index: int,
    band_names: list[str | None],
    info: BandInfo | None,
) -> _BandTransform | None:
    """Build a conversion spec from STAC ``raster:bands`` scaling, if present."""
    stac_scaling = attrs.get("stac_scaling")
    if not isinstance(stac_scaling, Mapping) or not stac_scaling:
        return None
    if info is not None and info.kind in ("quality", "ancillary"):
        return _BandTransform(kind=info.kind)

    candidates: list[str] = []
    stac_assets = attrs.get("stac_assets")
    if isinstance(stac_assets, (list, tuple)) and band_index < len(stac_assets):
        asset_key = stac_assets[band_index]
        if isinstance(asset_key, str):
            candidates.append(asset_key)
    if band_index < len(band_names):
        name = band_names[band_index]
        if isinstance(name, str):
            candidates.append(name)
    if info is not None:
        candidates.append(info.band_id)
        candidates.append(info.common_name)

    for candidate in candidates:
        if candidate in stac_scaling:
            pair = stac_scaling[candidate]
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                raise ValidationError(
                    f"attrs['stac_scaling'][{candidate!r}] must be a (scale, offset) pair; "
                    f"got {pair!r}"
                )
            try:
                scale, offset = float(pair[0]), float(pair[1])
            except (TypeError, ValueError) as err:
                raise ValidationError(
                    f"STAC scaling coefficients for {candidate!r} must be numbers; got {pair!r}"
                ) from err
            kind = info.kind if info is not None else "reflectance"
            unit = "K" if kind == "temperature" else "reflectance"
            return _BandTransform(kind=kind, scale=scale, offset=offset, unit=unit)

    # Asset declared no raster:bands scale/offset (e.g. an unscaled mask/visual asset).
    return _BandTransform(kind=info.kind if info is not None else "ancillary")


def _resolve_plan(ds: EEORasterDataset) -> list[_BandTransform]:
    """Build the per-band conversion plan from ``ds.attrs`` and band identity."""
    attrs = ds.attrs
    radiometry = attrs.get("radiometry")
    if isinstance(radiometry, str) and radiometry.casefold() in _CONVERTED_RADIOMETRY:
        raise ValidationError(
            f"dataset is already converted to {radiometry!r}; refusing to apply "
            "radiometric scaling a second time"
        )

    sensor = _sensor_table(attrs.get("mission"))
    has_stac_scaling = isinstance(attrs.get("stac_scaling"), Mapping) and bool(
        attrs["stac_scaling"]
    )
    if sensor is None and not has_stac_scaling:
        raise ValidationError(
            "cannot convert dataset to reflectance: radiometric coefficients are missing "
            "from attrs (no recognised 'mission' or scaling metadata). Plain GeoTIFFs and "
            "custom arrays have no product metadata; load products with load_sentinel2() "
            "or load_landsat()."
        )

    band_ids = attrs.get("band_ids")
    band_names = ds.band_names
    count = ds.get_count()

    plan: list[_BandTransform] = []
    for idx in range(count):
        info: BandInfo | None = None
        if sensor is not None:
            family, table = sensor
            try:
                info = _band_info(table, idx, band_ids, band_names)
            except ValidationError:
                if not has_stac_scaling:
                    raise
        if has_stac_scaling:
            step = _stac_scaling_for(attrs, idx, band_names, info)
            assert step is not None
            plan.append(step)
            continue
        assert sensor is not None and info is not None
        family, _table = sensor
        if family == "sentinel2":
            plan.append(_sentinel2_transform(info, attrs))
        else:
            plan.append(_landsat_transform(info, attrs))
    return plan


def _scale_band(
    block: np.ndarray, transform: _BandTransform, src_nodata: float | int | None
) -> np.ndarray:
    """Apply ``transform`` to one 2D block, preserving nodata before arithmetic."""
    if not transform.is_scaled:
        return block.astype(np.float32)

    assert transform.scale is not None
    # Compute in float64 so coefficients like 2.75e-5 and -0.2 round cleanly to float32.
    scaled = (block.astype(np.float64) * transform.scale + transform.offset).astype(np.float32)
    if src_nodata is not None:
        if isinstance(src_nodata, float) and np.isnan(src_nodata):
            invalid = np.isnan(block)
        else:
            invalid = block == src_nodata
        scaled = np.where(invalid, np.float32(np.nan), scaled)
    return scaled


@eeo_raster_op
def to_reflectance(ds: EEORasterDataset) -> EEORasterDataset:
    """Convert stored digital numbers to ``float32`` surface reflectance.

    Reads per-band radiometric coefficients from ``ds.attrs`` and converts
    reflectance bands using the mission's official formula:

    - **Sentinel-2 Level-2A:** ``(DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE``
      (pre-04.00 products carry no offset, so ``offset = 0``). Valid negative
      values from post-04.00 products (e.g. dark water where ``0 < DN < 1000``)
      are preserved as-is rather than clamped to zero.
    - **Landsat Collection 2 Level-2 reflectance:** ``DN * mult + add`` from
      ``attrs["reflectance_scaling"]``.
    - **Landsat Collection 2 Level-2 surface temperature** (``ST_B10`` on
      Landsat 8–9 and ``ST_B6`` on Landsat 4–7): ``DN * mult + add`` in Kelvin
      from ``attrs["temperature_scaling"]``.

    Quality and ancillary bands (``SCL``, ``QA_PIXEL``, ``QA_RADSAT``,
    ``SR_QA_AEROSOL``, ``SR_CLOUD_QA``, ``AOT``, ``WVP``, ``TCI``,
    ``SR_ATMOS_OPACITY``) are never scaled and never masked against the
    imagery nodata value — they pass through with their numeric values intact
    (every ``uint16`` value is represented losslessly in ``float32``).

    Parameters
    ----------
    ds : EEORasterDataset
        Dataset loaded from a Sentinel-2 Level-2A or Landsat Collection 2
        Level-2 product, carrying radiometric metadata in ``attrs``.

    Returns
    -------
    EEORasterDataset
        New rasterio-backed ``float32`` dataset with reflectance bands in
        physical reflectance units (typically near ``[0, 1]``, possibly slightly
        negative for dark surfaces on Sentinel-2 baseline 04.00+) and Landsat
        thermal bands in Kelvin. Nodata pixels in scaled bands are masked
        **before** arithmetic and written as ``NaN`` (``nodata=nan`` when the
        input declared nodata, otherwise ``None``). Per-band units are recorded
        in ``attrs["units"]``, and ``attrs["radiometry"]`` is set to
        ``"reflectance"``, ``"temperature"``, or ``"reflectance+temperature"``
        to prevent accidental double conversion.

    Raises
    ------
    ValidationError
        If radiometric coefficients are missing from ``attrs``, if a band
        cannot be identified in the mission's band table, or if the dataset
        has already been converted (``attrs["radiometry"]`` is already set).

    Notes
    -----
    Streams block-wise so peak memory follows the block size rather than the
    scene size.

    References
    ----------
    Sentinel-2 Level-2A processing baseline 04.00 radiometric offset:
    https://sentiwiki.copernicus.eu/web/s2-processing

    Landsat Collection 2 Level-2 Science Product Guides (LSDS-1619, LSDS-1618):
    https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products

    Examples
    --------
    >>> scene = eeo.load_sentinel2(path, bands=["red", "nir"])  # doctest: +SKIP
    >>> refl = scene.to_reflectance()  # doctest: +SKIP
    """
    plan = _resolve_plan(ds)
    source = ds.to_rasterio()
    src_nodata = get_nodata(source)
    any_scaled = any(step.is_scaled for step in plan)
    if not any_scaled:
        # Quality/ancillary-only dataset: keep original dtype, values, and nodata.
        return source
    out_nodata: float | int | None = (
        float("nan") if src_nodata is not None else None
    )

    shape = source.get_shape()
    windows = block_windows(shape, resolve_block_shape(shape))

    meta = source.get_metadata()
    meta.update(driver="GTiff", dtype=np.float32, nodata=out_nodata)

    memfile = rio.io.MemoryFile()
    dst: Any = None
    try:
        dst = memfile.open(**meta)
        for window in windows:
            block = source.read(window=window)
            out = np.empty(block.shape, dtype=np.float32)
            for idx, step in enumerate(plan):
                out[idx] = _scale_band(block[idx], step, src_nodata)
            dst.write(out, window=window)
    except Exception:
        if dst is not None:
            dst.close()
        memfile.close()
        raise

    dst.close()
    result = EEORasterDataset(adapter=RasterioAdapter.from_memory_file(memfile))
    result.timestamp = ds.timestamp
    result.band_names = ds.band_names
    result.attrs = dict(ds.attrs)
    if any_scaled:
        has_refl = any(step.kind == "reflectance" for step in plan)
        has_temp = any(step.kind == "temperature" for step in plan)
        if has_refl and has_temp:
            result.attrs["radiometry"] = "reflectance+temperature"
        elif has_temp:
            result.attrs["radiometry"] = "temperature"
        else:
            result.attrs["radiometry"] = "reflectance"
        units: dict[str, str] = {}
        for idx, step in enumerate(plan):
            if step.unit is not None:
                label = ds.band_names[idx] or f"band_{idx + 1}"
                units[label] = step.unit
        result.attrs["units"] = units
    return result
