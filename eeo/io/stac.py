"""Search SpatioTemporal Asset Catalogs (STAC) for imagery.

:func:`stac_search` queries a STAC API — Microsoft Planetary Computer by default —
and returns the matching scenes as a :class:`STACSearchResult`: an ordered,
timestamped sequence of :class:`STACItem` wrappers. Ordering is chronological
and every item carries its acquisition time, which is what lets a search
result stand in directly for a time series later on.

Searching is metadata-only. It performs HTTP requests against the catalog but
reads no pixel data, so a search over thousands of scenes stays cheap.

This module needs the optional ``stac`` extra::

    pip install "easy-eo[stac]"

Examples
--------
>>> import eeo
>>> results = eeo.stac_search(
...     "sentinel-2-l2a",
...     bbox=(11.0, 46.5, 11.2, 46.7),
...     datetime="2023-06-01/2023-08-31",
...     cloud_cover=20,
...     limit=5,
... )  # doctest: +SKIP
>>> [item.timestamp for item in results]  # doctest: +SKIP
[datetime.datetime(2023, 6, 5, 10, 6, 21, tzinfo=datetime.timezone.utc), ...]
"""

from __future__ import annotations

import datetime as dt
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, overload

import geopandas as gpd
import numpy as np
import shapely

from eeo._optional import import_optional
from eeo.common import normalize_resampling_method
from eeo.core.core import EEORasterDataset
from eeo.core.exceptions import ValidationError
from eeo.core.loader import load_array
from eeo.core.types import ResamplingMethod
from eeo.io._bands import SENTINEL2, landsat_bands, resolve_band
from eeo.io._dedupe import deduplicate_items, processed_at
from eeo.io._stacking import read_onto_common_grid

# Official Sentinel-2 L2A radiometric encoding used when a catalog supplies
# processing_baseline without per-asset raster:bands scale/offset.
# https://sentiwiki.copernicus.eu/web/s2-processing
_S2_DEFAULT_QUANTIFICATION = 10000.0
_S2_POST_0400_OFFSET = -1000.0
_LANDSAT_MISSION_RE = re.compile(r"^landsat\s+(\d+)$", re.IGNORECASE)

#: Microsoft Planetary Computer's STAC API — the default ``catalog`` for
#: :func:`stac_search`, and the only catalog contacted unless another is given.
PLANETARY_COMPUTER_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Catalogs whose asset URLs must be signed before they can be read. Signing is
# applied automatically for these hosts unless the caller overrides ``sign``.
_SIGNED_CATALOG_HOSTS = ("planetarycomputer.microsoft.com",)

# Accepted forms for the ``datetime`` argument: a single instant, an
# RFC 3339 / ISO 8601 interval string ("start/end", open-ended with ".."), or a
# (start, end) pair. Passed through to pystac-client unchanged.
DatetimeSpec = str | dt.datetime | tuple[str | dt.datetime | None, str | dt.datetime | None] | list

# Accepted forms for the ``intersects`` argument. Anything with a CRS is
# reprojected to WGS 84 lon/lat; anything without one is assumed to be in it.
IntersectsSpec = Any

_EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)

# STAC's spatial filters are lon/lat degrees, so a geometry whose coordinates
# fall outside these bounds is projected and would silently match nothing.
_LON_LIMIT, _LAT_LIMIT = 180.0, 90.0


def _geometry_from_mapping(value: Mapping[str, Any]) -> Any:
    """Build a shapely geometry from a GeoJSON geometry, Feature, or collection."""
    kind = value.get("type")
    try:
        if kind == "FeatureCollection":
            features = [feature["geometry"] for feature in value.get("features", [])]
            return shapely.union_all([shapely.geometry.shape(part) for part in features])
        if kind == "Feature":
            return shapely.geometry.shape(value["geometry"])
        return shapely.geometry.shape(value)
    # shapely.errors.ShapelyError covers an unknown geometry type; the built-ins
    # cover a mapping missing the keys shapely expects.
    except (shapely.errors.ShapelyError, AttributeError, KeyError, ValueError, TypeError) as err:
        raise ValidationError(
            f"intersects must be a GeoJSON geometry, Feature, or FeatureCollection; "
            f"got a mapping of type {kind!r}"
        ) from err


def _geometry_from_geopandas(value: gpd.GeoDataFrame | gpd.GeoSeries) -> Any:
    """Merge a GeoDataFrame/GeoSeries into one geometry in WGS 84 lon/lat."""
    if value.crs is not None and value.crs.to_epsg() != 4326:
        # The CRS travels with the data, so the reprojection needs no guesswork.
        value = value.to_crs(4326)
    return value.union_all()


def _normalize_intersects(value: IntersectsSpec) -> dict[str, Any]:
    """Normalize an area of interest to a GeoJSON mapping in WGS 84 lon/lat.

    Accepts a GeoDataFrame, GeoSeries, shapely geometry, GeoJSON mapping, or a
    path to any vector file GeoPandas can read.
    """
    if isinstance(value, (str, os.PathLike)):
        try:
            value = gpd.read_file(value)
        except Exception as err:
            raise ValidationError(
                f"intersects could not be read as a vector file; got {value!r}"
            ) from err

    # GeoDataFrame/GeoSeries first: they also expose __geo_interface__, but only
    # they carry the CRS that makes reprojection possible.
    if isinstance(value, (gpd.GeoDataFrame, gpd.GeoSeries)):
        geometry = _geometry_from_geopandas(value)
    elif isinstance(value, Mapping):
        geometry = _geometry_from_mapping(value)
    elif hasattr(value, "__geo_interface__"):
        geometry = _geometry_from_mapping(value.__geo_interface__)
    else:
        raise ValidationError(
            "intersects must be a GeoDataFrame, GeoSeries, shapely geometry, GeoJSON "
            f"mapping, or a path to a vector file; got {type(value).__name__}"
        )

    if geometry is None or geometry.is_empty:
        raise ValidationError("intersects must contain at least one geometry; got an empty one")

    minx, miny, maxx, maxy = geometry.bounds
    if minx < -_LON_LIMIT or maxx > _LON_LIMIT:
        raise ValidationError(
            "intersects must be in WGS 84 lon/lat degrees; got longitudes "
            f"{minx:.1f}..{maxx:.1f}. Pass a GeoDataFrame carrying its CRS, or "
            "reproject the geometry with .to_crs(4326) first."
        )
    if miny < -_LAT_LIMIT or maxy > _LAT_LIMIT:
        raise ValidationError(
            "intersects must be in WGS 84 lon/lat degrees; got latitudes "
            f"{miny:.1f}..{maxy:.1f}. Pass a GeoDataFrame carrying its CRS, or "
            "reproject the geometry with .to_crs(4326) first."
        )
    return dict(shapely.geometry.mapping(geometry))


#: A catalog's ``platform`` for a Landsat scene, e.g. ``"landsat-9"``. Matched
#: case-insensitively because the catalogs disagree on case: Planetary Computer
#: writes ``"Sentinel-2B"`` where Earth Search writes ``"sentinel-2b"``, and a
#: future one may capitalise Landsat.
_LANDSAT_PLATFORM = re.compile(r"^landsat[-_ ]?(\d+)$", re.IGNORECASE)

#: The same for Sentinel-2. The trailing unit letter is matched but dropped:
#: 2A and 2B are one mission as far as band numbering and quality layers go,
#: which is what a mission name is used for. ``platform`` is recorded verbatim
#: alongside for anyone who needs the unit.
_SENTINEL2_PLATFORM = re.compile(r"^sentinel[-_ ]?2[ab]?$", re.IGNORECASE)


def _mission(properties: Mapping[str, Any]) -> str | None:
    """Name the mission behind an item, as the local loaders name it.

    A quality layer cannot be decoded without knowing which satellite wrote
    it — Landsat's ``QA_PIXEL`` puts cirrus on bit 2 for Landsat 8 and 9 and
    leaves that bit Unused on 4, 5 and 7 — so a scene that does not say which
    mission it came from cannot be masked. ``load_landsat`` records this from
    the product's own metadata; this is the STAC route to the same string.

    Parameters
    ----------
    properties : Mapping
        The STAC item's properties.

    Returns
    -------
    str or None
        ``"Landsat 9"`` or ``"Sentinel-2"``, matching what the local loaders
        write, or None when the item names no platform this recognises.
        None rather than a guess: naming the wrong mission would decode the
        wrong bits and produce a plausible, wrong mask.

    Examples
    --------
    >>> _mission({"platform": "landsat-9"})
    'Landsat 9'
    >>> _mission({"platform": "Sentinel-2B"})
    'Sentinel-2'
    >>> _mission({"platform": "terra"}) is None
    True
    """
    platform = properties.get("platform")
    if not isinstance(platform, str):
        return None
    name = platform.strip()
    landsat = _LANDSAT_PLATFORM.match(name)
    if landsat is not None:
        return f"Landsat {int(landsat.group(1))}"
    if _SENTINEL2_PLATFORM.match(name) is not None:
        return "Sentinel-2"
    return None


def _processing_baseline(properties: Mapping[str, Any]) -> str | None:
    """Read a Sentinel-2 item's processing baseline from its properties.

    The baseline decides how stored values relate to reflectance: from 04.00, an
    L2A product shifts them by ``BOA_ADD_OFFSET``, so a series that mixes
    baselines mixes two radiometric conventions. ``load_sentinel2`` reads this
    from the product manifest; this is the catalog route to the same string, so
    a series built from a search can tell rather than guess from the date —
    which matters because the reprocessed archive carries 04.00 or later on
    acquisitions from long before the switch.

    The STAC Sentinel-2 extension deprecated ``s2:processing_baseline`` in
    favour of ``processing:version``, so the current field is read first and the
    old one accepted for catalogs that still publish it.

    Parameters
    ----------
    properties : Mapping
        The STAC item's properties.

    Returns
    -------
    str or None
        The baseline as the catalog states it (e.g. ``"05.11"``), or None when
        neither field is present.

    Examples
    --------
    >>> _processing_baseline({"processing:version": "05.11"})
    '05.11'
    >>> _processing_baseline({"s2:processing_baseline": "02.07"})
    '02.07'
    >>> _processing_baseline({}) is None
    True
    """
    for field in ("processing:version", "s2:processing_baseline"):
        value = properties.get(field)
        if isinstance(value, (str, int, float)) and str(value).strip():
            return str(value).strip()
    return None


def _band_table_for_mission(mission: str | None) -> dict[str, Any] | None:
    """Return the band table matching a normalised mission string, or None."""
    if not mission:
        return None
    if mission == "Sentinel-2":
        return SENTINEL2
    match = _LANDSAT_MISSION_RE.match(mission)
    if match is not None:
        try:
            return landsat_bands(int(match.group(1)))
        except ValidationError:
            return None
    return None


def _asset_raster_scaling(asset: Any) -> tuple[float, float] | None:
    """Extract ``(scale, offset)`` from a STAC asset's ``raster:bands`` metadata."""
    extra = getattr(asset, "extra_fields", None)
    if not isinstance(extra, Mapping):
        return None
    raster_bands = extra.get("raster:bands")
    if not isinstance(raster_bands, (list, tuple)) or not raster_bands:
        return None
    entry = raster_bands[0]
    if not isinstance(entry, Mapping) or "scale" not in entry:
        return None
    try:
        scale = float(entry["scale"])
        offset = float(entry.get("offset", 0.0))
    except (TypeError, ValueError):
        return None
    if scale == 1.0 and offset == 0.0:
        return None
    return (scale, offset)


def _radiometry_attrs(
    assets: Mapping[str, Any],
    keys: Sequence[str],
    sensor_attrs: Mapping[str, Any],
    properties: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Build ``band_ids`` and scaling attrs from STAC item/asset metadata.

    Returns ``(attrs, has_scaling)`` where ``has_scaling`` is True when the
    catalog supplied enough information to convert digital numbers to physical
    units (either ``raster:bands`` scale/offset or a Sentinel-2 processing
    baseline).

    When an Earth Search Sentinel-2 item sets
    ``earthsearch:boa_offset_applied: true``, the ``-1000`` BOA offset is
    already baked into the stored DN values even though ``raster:bands`` may
    still advertise ``offset: -0.1``; the offset is forced to ``0.0`` to avoid
    subtracting it twice.
    """
    mission = sensor_attrs.get("mission")
    table = _band_table_for_mission(mission if isinstance(mission, str) else None)
    boa_offset_applied = (
        mission == "Sentinel-2"
        and properties is not None
        and properties.get("earthsearch:boa_offset_applied") is True
    )

    band_ids: list[str] = []
    stac_scaling: dict[str, tuple[float, float]] = {}
    resolved_infos: list[Any] = []
    for key in keys:
        info = None
        if table is not None:
            try:
                info = resolve_band(key, table)
            except ValidationError:
                info = None
        resolved_infos.append(info)
        band_ids.append(info.band_id if info is not None else key)
        if info is not None and info.kind in ("quality", "ancillary"):
            continue
        pair = _asset_raster_scaling(assets[key])
        if pair is not None:
            scale, offset = pair
            if boa_offset_applied:
                offset = 0.0
            stac_scaling[key] = (scale, offset)

    attrs: dict[str, Any] = {}
    if table is not None:
        attrs["band_ids"] = band_ids

    if stac_scaling:
        attrs["stac_scaling"] = stac_scaling
        return attrs, True

    baseline = sensor_attrs.get("processing_baseline")
    if mission == "Sentinel-2" and baseline is not None:
        try:
            baseline_num = float(str(baseline).strip())
        except ValueError:
            baseline_num = float("nan")
        if baseline_num == baseline_num:  # not NaN
            attrs["quantification_value"] = _S2_DEFAULT_QUANTIFICATION
            if baseline_num >= 4.0 and not boa_offset_applied:
                attrs["band_offsets"] = {
                    info.band_id: _S2_POST_0400_OFFSET
                    for info in resolved_infos
                    if info is not None and info.kind == "reflectance"
                }
            else:
                attrs["band_offsets"] = {}
            return attrs, any(
                info is not None and info.kind == "reflectance" for info in resolved_infos
            )

    return attrs, False


def _sensor_attrs(properties: Mapping[str, Any]) -> dict[str, Any]:
    """Provenance describing the sensor, for the attrs of a loaded scene.

    Absent fields are omitted rather than recorded as None, so ``attrs`` says
    only what the catalog actually stated.
    """
    attrs: dict[str, Any] = {}
    mission = _mission(properties)
    if mission is not None:
        attrs["mission"] = mission
    platform = properties.get("platform")
    if isinstance(platform, str) and platform.strip():
        # Kept verbatim beside the normalised mission: it is the evidence the
        # mission was derived from, and it distinguishes 2A from 2B.
        attrs["platform"] = platform.strip()
    instruments = properties.get("instruments")
    if isinstance(instruments, (list, tuple)) and instruments:
        attrs["instruments"] = list(instruments)
    if mission == "Sentinel-2":
        # Recorded for Sentinel-2 only, under the name load_sentinel2 uses, so
        # whatever reads it does not have to know which route the scene came by.
        # Other missions have no baseline, and their processing version does not
        # mean the same thing.
        baseline = _processing_baseline(properties)
        if baseline is not None:
            attrs["processing_baseline"] = baseline
    # When this copy of the data was produced. Recorded for every mission,
    # because it is what tells two processings of one acquisition apart once the
    # items are gone — and it is the only such signal for a mission that
    # publishes no baseline.
    stamp = processed_at(properties)
    if stamp is not None:
        attrs["processed_at"] = stamp
    return attrs


def _parse_timestamp(value: Any) -> dt.datetime | None:
    """Coerce a STAC datetime value to a datetime, or None if unusable."""
    if isinstance(value, dt.datetime):
        return value
    if not isinstance(value, str):
        return None
    try:
        # STAC timestamps are RFC 3339; Python < 3.11 cannot parse the "Z".
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _item_timestamp(item: Any) -> dt.datetime | None:
    """Return an item's acquisition time, falling back to its range start."""
    timestamp = _parse_timestamp(getattr(item, "datetime", None))
    if timestamp is not None:
        return timestamp
    properties = getattr(item, "properties", None) or {}
    return _parse_timestamp(properties.get("start_datetime"))


def _sort_key(item: STACItem) -> tuple[bool, dt.datetime]:
    """Order items chronologically, placing undated ones last."""
    timestamp = item.timestamp
    if timestamp is None:
        return (True, _EPOCH)
    if timestamp.tzinfo is None:
        # A catalog that omits the offset is reporting UTC by STAC convention.
        timestamp = timestamp.replace(tzinfo=dt.timezone.utc)
    return (False, timestamp)


def _mask_fill(dataset: EEORasterDataset, nodata: float | None) -> float:
    """Choose the value masked-out pixels take, and that gets recorded as nodata.

    An asset's own nodata value is used when it declares one. Many STAC assets
    declare none, and masking must still write *something* outside the
    geometry — so it falls back to the library's representation for the dtype
    (NaN for floats, 0 for integers) and records it, rather than filling with a
    value that reads back as valid data.
    """
    if nodata is not None:
        return float(nodata)
    if np.issubdtype(np.dtype(dataset.get_metadata()["dtype"]), np.floating):
        return float("nan")
    return 0.0


class STACItem:
    """One scene from a STAC search, with its acquisition time.

    Wraps the underlying ``pystac.Item`` with a stable, documented surface;
    the raw item stays reachable through :attr:`item` for anything this
    wrapper does not expose.

    Parameters
    ----------
    item : pystac.Item
        The item returned by the STAC client.
    search_bbox : sequence of float or None, default None
        Area of interest of the search that produced the item, in WGS 84
        lon/lat. :meth:`load` crops to it by default.
    search_intersects : mapping or None, default None
        Area of interest as a GeoJSON geometry in WGS 84 lon/lat, when the
        search used ``intersects``. :meth:`load` crops to its bounds by
        default, and can mask to its outline.
    """

    def __init__(
        self,
        item: Any,
        *,
        search_bbox: Sequence[float] | None = None,
        search_intersects: Mapping[str, Any] | None = None,
    ) -> None:
        self._item = item
        self._timestamp = _item_timestamp(item)
        self._search_bbox = None if search_bbox is None else tuple(float(v) for v in search_bbox)
        self._search_intersects = None if search_intersects is None else dict(search_intersects)

    @property
    def item(self) -> Any:
        """Return the underlying ``pystac.Item``.

        Returns
        -------
        pystac.Item
            The unwrapped item, for access to the full STAC API.
        """
        return self._item

    @property
    def id(self) -> str:
        """Return the item's catalog identifier.

        Returns
        -------
        str
            The STAC item id (e.g. a Sentinel-2 product name).
        """
        return str(getattr(self._item, "id", ""))

    @property
    def collection(self) -> str | None:
        """Return the collection the item belongs to.

        Returns
        -------
        str or None
            The collection id, or None if the item declares none.
        """
        collection = getattr(self._item, "collection_id", None)
        return None if collection is None else str(collection)

    @property
    def timestamp(self) -> dt.datetime | None:
        """Return the acquisition time of the scene.

        Returns
        -------
        datetime.datetime or None
            The item's ``datetime``, falling back to ``start_datetime`` for
            items that describe a range. None when the catalog reports neither
            or reports an unparseable value.
        """
        return self._timestamp

    @property
    def properties(self) -> Mapping[str, Any]:
        """Return the item's STAC properties.

        Returns
        -------
        Mapping
            The raw properties mapping (cloud cover, platform, projection
            metadata, and so on).
        """
        return getattr(self._item, "properties", None) or {}

    @property
    def assets(self) -> Mapping[str, Any]:
        """Return the item's assets keyed by name.

        Returns
        -------
        Mapping
            Mapping of asset name (e.g. ``"B04"``, ``"visual"``) to the STAC
            asset object, whose ``href`` points at the data.
        """
        return getattr(self._item, "assets", None) or {}

    @property
    def asset_names(self) -> list[str]:
        """Return the names of the assets this item offers.

        Returns
        -------
        list of str
            Asset keys in catalog order.
        """
        return list(self.assets)

    @property
    def bbox(self) -> tuple[float, ...] | None:
        """Return the item's bounding box in WGS 84 lon/lat.

        Returns
        -------
        tuple of float or None
            ``(minx, miny, maxx, maxy)`` in degrees, or None if the item
            declares no bounding box.
        """
        bbox = getattr(self._item, "bbox", None)
        return None if bbox is None else tuple(float(value) for value in bbox)

    @property
    def cloud_cover(self) -> float | None:
        """Return the scene's cloud cover percentage.

        Returns
        -------
        float or None
            The ``eo:cloud_cover`` property (0-100), or None when the item
            does not report it.
        """
        value = self.properties.get("eo:cloud_cover")
        return None if value is None else float(value)

    @property
    def search_bbox(self) -> tuple[float, ...] | None:
        """Return the area of interest :meth:`load` crops to by default.

        Returns
        -------
        tuple of float or None
            ``(minx, miny, maxx, maxy)`` in WGS 84 lon/lat degrees, taken from
            the search that produced this item, or None if the search set no
            bounding box.
        """
        return self._search_bbox

    @property
    def search_intersects(self) -> dict[str, Any] | None:
        """Return the search geometry :meth:`load` crops to by default.

        Returns
        -------
        dict or None
            GeoJSON geometry mapping in WGS 84 lon/lat, taken from the search
            that produced this item, or None if the search used a bounding box
            or no spatial filter at all.
        """
        return None if self._search_intersects is None else dict(self._search_intersects)

    def load(
        self,
        assets: str | Sequence[str],
        *,
        bbox: Sequence[float] | None = None,
        crop: bool = True,
        mask: bool = False,
        resampling: ResamplingMethod | Any = "nearest",
        reflectance: bool = True,
    ) -> EEORasterDataset:
        """Read one or more of the item's assets into a raster dataset.

        Reads only the area of interest by default: the asset is opened
        remotely and only the pixels covering the AOI are fetched, as HTTP
        range requests against the cloud-optimized GeoTIFF, so a small AOI over
        a full Sentinel-2 tile transfers a fraction of the band. Several assets
        are stacked into one multi-band dataset, each band named after the
        asset it came from.

        Parameters
        ----------
        assets : str or sequence of str
            Asset key (e.g. ``"B04"``, ``"nir08"``) or several keys to stack,
            in the order they should become bands. See
            :attr:`STACItem.asset_names` for what this item offers.
        bbox : sequence of float or None, default None
            Area to read, as ``(minx, miny, maxx, maxy)`` in **WGS 84 lon/lat
            degrees**. None uses the AOI of the search that produced this item
            — :attr:`search_bbox`, or the bounds of :attr:`search_intersects`
            when the search used a geometry; if there is none, the whole scene
            is read.
        crop : bool, default True
            Whether to crop at all. False reads the entire scene and cannot be
            combined with ``bbox``.
        mask : bool, default False
            If True, set pixels outside :attr:`search_intersects` to nodata, so
            the result follows the geometry's outline rather than its bounding
            rectangle. Requires a search made with ``intersects``. Cropping
            decides what is transferred; masking is a separate analytical
            choice, which is why it is off by default. Masked pixels take the
            asset's nodata value, or — for the many assets that declare none —
            NaN for floating dtypes and 0 for integer ones, recorded as the
            result's ``nodata`` either way so they are not mistaken for data.
        resampling : str or rasterio.enums.Resampling, default "nearest"
            Method used when an asset has to be resampled onto the first
            asset's grid — a Sentinel-2 20 m band stacked with a 10 m one, for
            instance. Nearest neighbour by default so values are never blended.
        reflectance : bool, default True
            If True and the item carries scaling metadata (per-asset
            ``raster:bands`` ``scale`` / ``offset`` or a Sentinel-2 processing
            baseline), convert optical bands to ``float32`` surface reflectance
            and thermal bands to Kelvin (with nodata masked to ``NaN`` before
            arithmetic; quality and ancillary bands pass through unscaled).
            If False, or when the item publishes no scaling metadata, return
            the assets' stored values unchanged.

        Returns
        -------
        EEORasterDataset
            Rasterio-backed dataset holding the requested window, with the
            asset's CRS, a transform matching the cropped window, the first
            asset's nodata value, band names taken from the asset keys, the
            item's acquisition time as ``timestamp``, and the item id,
            collection, and asset list in ``attrs``. The dtype is the asset's
            own; stacking assets of different dtypes promotes to their common
            NumPy dtype.

        Raises
        ------
        ValidationError
            If ``assets`` is empty or names an asset the item does not have,
            if ``bbox`` is not four ordered lon/lat values, if ``bbox`` is
            combined with ``crop=False``, if ``mask=True`` without a search
            geometry, or if the AOI does not overlap the scene.

        Notes
        -----
        Holds the requested window in memory — the AOI crop is what keeps that
        small, so reading a full scene with ``crop=False`` costs a full band in
        RAM. Assets after the first are read onto the first asset's grid, by a
        plain windowed read when they already share it and a warp otherwise.

        Reading a signed Planetary Computer URL must happen while the signature
        is still valid; search, then load, rather than storing items for later.

        Examples
        --------
        >>> results = eeo.stac_search(
        ...     "sentinel-2-l2a", bbox=(11.0, 46.5, 11.2, 46.7), limit=1
        ... )  # doctest: +SKIP
        >>> scene = results[0].load(["B04", "B08"])  # doctest: +SKIP
        >>> ndvi = scene.ndvi(red="B04", nir="B08")  # doctest: +SKIP

        Follow an area's outline rather than its bounding box:

        >>> import geopandas as gpd
        >>> from eeo.datasets import load_sample_dataset
        >>> sd = load_sample_dataset()
        >>> boundary = gpd.read_file(sd.boundary)  # doctest: +SKIP
        >>> results = eeo.stac_search(
        ...     "sentinel-2-l2a", intersects=boundary, limit=1
        ... )  # doctest: +SKIP
        >>> scene = results[0].load("B04", mask=True)  # doctest: +SKIP
        """
        keys = self._resolve_assets(assets)

        if crop is False and bbox is not None:
            raise ValidationError(
                "crop=False reads the whole scene and cannot be combined with a bbox; "
                "pass one or the other"
            )
        if mask and self._search_intersects is None:
            raise ValidationError(
                "mask=True needs the geometry to mask with; this item came from a "
                "search without intersects. Search with intersects=<geometry>, or "
                "clip the result yourself with .clip_raster_with_vector(...)"
            )

        aoi: Sequence[float] | None = None
        if crop:
            if bbox is not None:
                aoi = _validate_bbox(bbox)
            elif self._search_bbox is not None:
                aoi = self._search_bbox
            elif self._search_intersects is not None:
                # Crop to the geometry's bounding window; `mask` decides whether
                # the pixels outside its outline are then blanked.
                aoi = shapely.geometry.shape(self._search_intersects).bounds

        resampling_enum = normalize_resampling_method(resampling)

        stacked, grid, nodata, band_names = read_onto_common_grid(
            [(self._href(key), key) for key in keys],
            bbox=aoi,
            resampling=resampling_enum,
        )

        sensor_attrs = _sensor_attrs(self.properties)
        rad_attrs, has_scaling = _radiometry_attrs(
            self.assets, keys, sensor_attrs, properties=self.properties
        )

        dataset = load_array(
            stacked,
            transform=grid.transform,
            crs=grid.crs,
            nodata=nodata,
            timestamp=self._timestamp,
            attrs={
                "stac_item": self.id,
                "stac_collection": self.collection,
                "stac_assets": list(keys),
                **sensor_attrs,
                **rad_attrs,
            },
            band_names=band_names,
        )
        dataset = dataset.to_rasterio()

        if reflectance and has_scaling:
            dataset = dataset.to_reflectance()
            nodata = dataset.get_metadata()["nodata"]

        if mask:
            # Reuse the vector clip, which reprojects the geometry onto the
            # raster's CRS and fills outside pixels with a nodata value.
            geometry = gpd.GeoDataFrame(
                geometry=[shapely.geometry.shape(self._search_intersects)], crs="EPSG:4326"
            )
            dataset = dataset.clip_raster_with_vector(geometry, nodata=_mask_fill(dataset, nodata))
        return dataset

    def _resolve_assets(self, assets: str | Sequence[str]) -> list[str]:
        """Normalize the asset argument to a list of keys this item has."""
        if isinstance(assets, str):
            keys = [assets]
        elif isinstance(assets, Sequence):
            keys = [str(key) for key in assets]
        else:
            raise ValidationError(
                f"assets must be an asset key or a sequence of keys; got {assets!r}"
            )
        if not keys:
            raise ValidationError("name at least one asset to load; got an empty sequence")

        available = self.asset_names
        missing = [key for key in keys if key not in available]
        if missing:
            raise ValidationError(
                f"item {self.id!r} has no asset {missing[0]!r}; "
                f"available assets are {', '.join(available) or 'none'}"
            )
        return keys

    def _href(self, asset: str) -> str:
        """Return the URL or path of one of the item's assets."""
        return str(self.assets[asset].href)

    def __repr__(self) -> str:
        """Return a one-line summary: id, acquisition time, and asset count."""
        when = "no date" if self._timestamp is None else self._timestamp.isoformat()
        return f"<STACItem {self.id} {when} ({len(self.assets)} assets)>"


class STACSearchResult(Sequence[STACItem]):
    """An ordered, timestamped sequence of :class:`STACItem` results.

    Behaves like a list of items sorted from oldest to newest (undated items
    last), so it can be indexed, sliced, iterated, and measured with ``len()``.
    The chronological ordering and per-item timestamps are what allow a search
    result to be handed straight to a time-series layer.

    Parameters
    ----------
    items : iterable of STACItem
        Items to hold; sorted chronologically on construction.
    collections : sequence of str
        Collection ids the search covered.
    catalog : str
        URL of the catalog that was searched.
    bbox : sequence of float or None, default None
        The area of interest the search was restricted to, in WGS 84 lon/lat.
        Retained so that loading an asset can crop to it.
    intersects : mapping or None, default None
        The search geometry, as a GeoJSON mapping in WGS 84 lon/lat, when the
        search used ``intersects`` instead of a bounding box.
    """

    def __init__(
        self,
        items: Sequence[STACItem],
        *,
        collections: Sequence[str],
        catalog: str,
        bbox: Sequence[float] | None = None,
        intersects: Mapping[str, Any] | None = None,
    ) -> None:
        self._items: list[STACItem] = sorted(items, key=_sort_key)
        self._collections = list(collections)
        self._catalog = catalog
        self._bbox = None if bbox is None else tuple(float(value) for value in bbox)
        self._intersects = None if intersects is None else dict(intersects)

    @property
    def bbox(self) -> tuple[float, ...] | None:
        """Return the area of interest the search was restricted to.

        Returns
        -------
        tuple of float or None
            ``(minx, miny, maxx, maxy)`` in WGS 84 lon/lat degrees, or None if
            the search used a geometry or set no spatial filter.
        """
        return self._bbox

    @property
    def intersects(self) -> dict[str, Any] | None:
        """Return the geometry the search was restricted to.

        Returns
        -------
        dict or None
            GeoJSON geometry mapping in WGS 84 lon/lat degrees, or None if the
            search used a bounding box or set no spatial filter.
        """
        return None if self._intersects is None else dict(self._intersects)

    @property
    def collections(self) -> list[str]:
        """Return the collections the search covered.

        Returns
        -------
        list of str
            Collection ids passed to :func:`stac_search`.
        """
        return list(self._collections)

    @property
    def catalog(self) -> str:
        """Return the catalog URL that was searched.

        Returns
        -------
        str
            The STAC API endpoint.
        """
        return self._catalog

    @property
    def timestamps(self) -> list[dt.datetime | None]:
        """Return the acquisition times of the results, in order.

        Returns
        -------
        list of (datetime.datetime or None)
            One timestamp per item, oldest first; None for an undated item.
        """
        return [item.timestamp for item in self._items]

    def deduplicate(self) -> STACSearchResult:
        """Keep one item per acquisition, dropping the catalog's reprocessings.

        A catalog publishes a scene more than once — the original processing,
        then whatever reprocessing campaigns have swept the archive since — and
        every copy matches a search. That is correct of the catalog and wrong for
        anything that treats the result as a time series: two copies of one
        morning weight that morning twice in a median composite, which biases it
        toward whichever dates happen to be duplicated.

        Two items are the same acquisition when they share a collection, an
        acquisition time to the second, and the ground they cover — read from
        ``grid:code`` (``"MGRS-33TUL"`` for Sentinel-2, ``"WRS2-192029"`` for
        Landsat), or from the footprint where the catalog declares no grid. Two
        tiles of one overpass are therefore *not* duplicates, and are both kept:
        for an area straddling a tile boundary they hold different halves of it.

        Of the copies of one acquisition, the winner is:

        1. the highest processing version — for Sentinel-2 the processing
           baseline, which is the one field that describes the pixels rather than
           the record;
        2. failing that, the most recently processed, from
           ``processing:datetime``, or ``updated`` or ``created`` where the
           catalog states no processing time;
        3. failing that, whichever the catalog listed first.

        Returns
        -------
        STACSearchResult
            A new result holding the surviving items and the same collection,
            catalog and area-of-interest metadata, so it loads and crops exactly
            as this one does. An item with no acquisition time is always kept: it
            cannot be shown to duplicate anything.

        Notes
        -----
        Reads nothing and fetches nothing — the decision is made on metadata the
        search already returned, which is the point of making it here rather
        than after the scenes have been read.

        Examples
        --------
        >>> import eeo
        >>> results = eeo.stac_search(
        ...     "sentinel-2-l2a",
        ...     bbox=(11.0, 46.5, 11.2, 46.7),
        ...     datetime="2023-04-01/2023-09-30",
        ... )  # doctest: +SKIP
        >>> len(results), len(results.deduplicate())  # doctest: +SKIP
        (41, 38)

        One line before a time series, which is where it matters:

        >>> ts = eeo.time_series(  # doctest: +SKIP
        ...     results.deduplicate(), assets=["B04", "B08", "SCL"]
        ... )
        """
        return STACSearchResult(
            deduplicate_items(self._items),
            collections=self._collections,
            catalog=self._catalog,
            bbox=self._bbox,
            intersects=self._intersects,
        )

    def __len__(self) -> int:
        """Return the number of items in the result.

        Returns
        -------
        int
            Count of matching items.
        """
        return len(self._items)

    @overload
    def __getitem__(self, index: int) -> STACItem: ...

    @overload
    def __getitem__(self, index: slice) -> STACSearchResult: ...

    def __getitem__(self, index: int | slice) -> STACItem | STACSearchResult:
        """Return the item at ``index``, or a sliced result for a slice.

        Parameters
        ----------
        index : int or slice
            Position of a single item, or a slice of positions.

        Returns
        -------
        STACItem or STACSearchResult
            The item at ``index``, or a new result holding the sliced items
            and the same collection/catalog metadata.
        """
        if isinstance(index, slice):
            return STACSearchResult(
                self._items[index],
                collections=self._collections,
                catalog=self._catalog,
                bbox=self._bbox,
                intersects=self._intersects,
            )
        return self._items[index]

    def __repr__(self) -> str:
        """Return a one-line summary: item count, time span, and collections."""
        collections = ", ".join(self._collections) or "no collection"
        if not self._items:
            return f"<STACSearchResult: 0 items ({collections})>"
        dated = [ts for ts in self.timestamps if ts is not None]
        span = ""
        if dated:
            span = f" from {dated[0].date()} to {dated[-1].date()}"
        return f"<STACSearchResult: {len(self._items)} items{span} ({collections})>"


def _validate_collection(collection: str | Sequence[str]) -> list[str]:
    """Normalize the collection argument to a non-empty list of ids."""
    if isinstance(collection, str):
        collections = [collection]
    elif isinstance(collection, Sequence):
        collections = [str(name) for name in collection]
    else:
        raise ValidationError(
            f"collection must be a collection id or a sequence of ids; got {collection!r}"
        )
    if not collections or any(not name for name in collections):
        raise ValidationError(
            f"collection must name at least one non-empty collection id; got {collection!r}"
        )
    return collections


def _validate_bbox(bbox: Sequence[float]) -> list[float]:
    """Validate a WGS 84 lon/lat bounding box and return it as a list."""
    if isinstance(bbox, str) or not isinstance(bbox, Sequence):
        raise ValidationError(
            f"bbox must be (minx, miny, maxx, maxy) in WGS 84 lon/lat degrees; got {bbox!r}"
        )
    if len(bbox) != 4:
        raise ValidationError(
            "bbox must be (minx, miny, maxx, maxy) in WGS 84 lon/lat degrees; "
            f"got {len(bbox)} values"
        )
    minx, miny, maxx, maxy = (float(value) for value in bbox)
    if minx >= maxx or miny >= maxy:
        raise ValidationError(
            "bbox must have minx < maxx and miny < maxy in WGS 84 lon/lat degrees; "
            f"got {tuple(bbox)!r}"
        )
    return [minx, miny, maxx, maxy]


def _search_parameters(
    collections: list[str],
    bbox: Sequence[float] | None,
    intersects: IntersectsSpec | None,
    datetime: DatetimeSpec | None,
    cloud_cover: float | None,
    limit: int | None,
) -> dict[str, Any]:
    """Validate the query arguments and build the pystac-client parameters."""
    params: dict[str, Any] = {"collections": collections}

    # STAC declares the two spatial filters mutually exclusive, and servers
    # differ on which one they honour when both arrive - so refuse both here.
    if bbox is not None and intersects is not None:
        raise ValidationError(
            "pass either bbox or intersects, not both; to search their overlap, "
            "intersect the two yourself and pass the result as intersects"
        )

    if bbox is not None:
        params["bbox"] = _validate_bbox(bbox)

    if intersects is not None:
        params["intersects"] = _normalize_intersects(intersects)

    if datetime is not None:
        params["datetime"] = datetime

    if cloud_cover is not None:
        if not 0 <= float(cloud_cover) <= 100:
            raise ValidationError(
                f"cloud_cover must be a percentage between 0 and 100; got {cloud_cover!r}"
            )
        # STAC's query extension; "lte" makes cloud_cover=20 mean "at most 20%".
        params["query"] = {"eo:cloud_cover": {"lte": float(cloud_cover)}}

    if limit is not None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValidationError(f"limit must be a positive integer; got {limit!r}")
        # pystac-client's `limit` is a page size; `max_items` caps the total.
        params["max_items"] = limit

    return params


def _open_catalog(catalog: str, sign: bool | None) -> Any:
    """Open a STAC client for ``catalog``, signing asset URLs when required."""
    pystac_client = import_optional("pystac_client", extra="stac", purpose="STAC search")

    if sign is None:
        sign = any(host in catalog for host in _SIGNED_CATALOG_HOSTS)

    modifier = None
    if sign:
        planetary_computer = import_optional(
            "planetary_computer",
            extra="stac",
            purpose="signing Planetary Computer asset URLs",
        )
        modifier = planetary_computer.sign_inplace

    return pystac_client.Client.open(catalog, modifier=modifier)


def stac_search(
    collection: str | Sequence[str],
    *,
    bbox: Sequence[float] | None = None,
    intersects: IntersectsSpec | None = None,
    datetime: DatetimeSpec | None = None,
    cloud_cover: float | None = None,
    limit: int | None = None,
    catalog: str = PLANETARY_COMPUTER_STAC_URL,
    sign: bool | None = None,
) -> STACSearchResult:
    """Search a STAC catalog for scenes matching a place, time, and cloudiness.

    Queries the catalog's search endpoint and returns the matching items in
    chronological order, each carrying its acquisition timestamp. Only
    metadata is fetched — no pixels are read and nothing is downloaded.

    Parameters
    ----------
    collection : str or sequence of str
        Collection id to search (e.g. ``"sentinel-2-l2a"``,
        ``"landsat-c2-l2"``), or several ids to search at once.
    bbox : sequence of float or None, default None
        Area of interest as ``(minx, miny, maxx, maxy)`` in **WGS 84 lon/lat
        degrees** (EPSG:4326), which is what the STAC API expects regardless of
        the imagery's own CRS. None searches the whole catalog extent. Cannot
        be combined with ``intersects``.
    intersects : geometry or None, default None
        Area of interest as a shape rather than a rectangle: a GeoDataFrame,
        GeoSeries, shapely geometry, GeoJSON mapping (geometry, Feature, or
        FeatureCollection), or a path to any vector file GeoPandas can read.
        Scenes whose footprint intersects it are returned. A GeoDataFrame or
        GeoSeries is reprojected to WGS 84 lon/lat automatically; anything
        without a CRS is assumed to be in it already. Cannot be combined with
        ``bbox``.
    datetime : str or datetime.datetime or tuple, default None
        Time filter, passed through to the catalog: a single instant, an
        interval string such as ``"2023-06-01/2023-08-31"`` (``".."`` leaves an
        end open), or a ``(start, end)`` pair. A bare date covers its whole
        day, so a closing date is inclusive. None searches all times.
    cloud_cover : float or None, default None
        Maximum scene cloud cover in percent (0-100), applied by the catalog
        against each scene's ``eo:cloud_cover``. None applies no cloud filter.
        How scenes that do not report cloud cover are treated is up to the
        catalog; see the note below on the filter's exactness.
    limit : int or None, default None
        Maximum number of items to return. None returns every match, which
        may be many pages of results.
    catalog : str, default :data:`PLANETARY_COMPUTER_STAC_URL`
        STAC API endpoint to search. Defaults to Microsoft Planetary Computer
        (``https://planetarycomputer.microsoft.com/api/stac/v1``), which is the
        only catalog contacted unless another endpoint is given here. Any STAC
        API works, e.g. Earth Search.
    sign : bool or None, default None
        Whether to sign asset URLs with ``planetary-computer``. None signs
        automatically when ``catalog`` is a Planetary Computer endpoint and
        leaves other catalogs untouched.

    Returns
    -------
    STACSearchResult
        Matching items, ordered oldest to newest (undated items last), each
        exposing its ``timestamp``, ``assets``, and STAC ``properties``. The
        result also retains the search's ``bbox`` or ``intersects`` as its
        area of interest. Empty when nothing matches — that is not an error.

    Raises
    ------
    MissingDependencyError
        If the ``stac`` extra is not installed.
    ValidationError
        If ``collection`` is empty, ``bbox`` is not four ordered lon/lat
        values, ``intersects`` is not a usable geometry or is not in lon/lat
        degrees, both ``bbox`` and ``intersects`` are given, ``cloud_cover`` is
        outside 0-100, or ``limit`` is not a positive integer.

    Notes
    -----
    Performs network requests against the catalog and holds only item metadata
    in memory; no pixel data is read (see :meth:`STACItem.assets` for the URLs
    a later read would use). Errors raised by the catalog itself — an
    unreachable endpoint, an unknown collection — propagate from pystac-client
    as ``pystac_client.exceptions.APIError``.

    Signed Planetary Computer asset URLs are time-limited, so a search result
    is best used soon after it is created rather than stored and reused.

    ``cloud_cover`` is evaluated by the catalog, not by Easy-EO, and some
    catalogs (Planetary Computer among them) match against their own indexed
    value rather than the item's reported ``eo:cloud_cover``. A returned scene
    can therefore sit a little above the threshold. Filter the result yourself
    when an exact cut-off matters::

        clear = [item for item in results if item.cloud_cover <= 20]

    Catalogs may also return several near-identical scenes for one acquisition
    (the same tile reprocessed under different baselines); they share a
    timestamp and are kept as separate items.

    A spatial filter matches every scene whose footprint *touches* the area, so
    results include tiles that merely graze it and would load as a sliver.
    Keep only the scenes that cover the area when that matters::

        area = shapely.geometry.shape(results.intersects)
        covering = [
            item
            for item in results
            if shapely.geometry.shape(item.item.geometry).contains(area)
        ]

    Examples
    --------
    >>> import eeo
    >>> results = eeo.stac_search(
    ...     "sentinel-2-l2a",
    ...     bbox=(11.0, 46.5, 11.2, 46.7),
    ...     datetime="2023-06-01/2023-08-31",
    ...     cloud_cover=20,
    ...     limit=5,
    ... )  # doctest: +SKIP
    >>> len(results), results[0].id  # doctest: +SKIP
    (5, 'S2A_MSIL2A_20230605T100031_R122_T32TPS_20230605T173940')

    Search by shape instead of by rectangle:

    >>> import geopandas as gpd
    >>> from eeo.datasets import load_sample_dataset
    >>> sd = load_sample_dataset()
    >>> boundary = gpd.read_file(sd.boundary)  # doctest: +SKIP
    >>> results = eeo.stac_search(
    ...     "sentinel-2-l2a", intersects=boundary, datetime="2023-06-01/.."
    ... )  # doctest: +SKIP
    """
    collections = _validate_collection(collection)
    params = _search_parameters(collections, bbox, intersects, datetime, cloud_cover, limit)

    client = _open_catalog(catalog, sign)
    found = client.search(**params)

    return STACSearchResult(
        [
            STACItem(
                item,
                search_bbox=params.get("bbox"),
                search_intersects=params.get("intersects"),
            )
            for item in found.items()
        ],
        collections=collections,
        catalog=catalog,
        bbox=params.get("bbox"),
        intersects=params.get("intersects"),
    )
