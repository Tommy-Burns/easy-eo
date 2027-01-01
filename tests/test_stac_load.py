"""Tests for STACItem.load (eeo/io/stac.py).

The STAC metadata is faked, but the raster reads are real: assets point at
GeoTIFFs written to a temporary directory, so the cropping, grid alignment, and
warping code runs exactly as it would against a remote COG — without touching
the network.
"""

import datetime as dt

import numpy as np
import pytest
import rasterio as rio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

import eeo
from eeo.core.exceptions import ValidationError

UTC = dt.timezone.utc

# A synthetic scene in UTM 33N: 200 x 200 pixels of 10 m, so 2 km on a side.
SCENE_CRS = "EPSG:32633"
SCENE_ORIGIN = (500000.0, 5000000.0)
SCENE_SIZE = 200
SCENE_RES = 10.0
TIMESTAMP = dt.datetime(2023, 6, 5, 10, 6, 21, tzinfo=UTC)


def write_asset(path, *, size=SCENE_SIZE, res=SCENE_RES, nodata=0, fill=None, count=1):
    """Write a synthetic single- or multi-band GeoTIFF and return its path."""
    transform = from_origin(SCENE_ORIGIN[0], SCENE_ORIGIN[1], res, res)
    if fill is None:
        band = np.arange(size * size, dtype="uint16").reshape(size, size)
        data = np.stack([band + offset for offset in range(count)])
    else:
        data = np.full((count, size, size), fill, dtype="uint16")

    profile = {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": count,
        "dtype": "uint16",
        "crs": SCENE_CRS,
        "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


def utm_to_wgs84(minx, miny, maxx, maxy):
    """Convert scene-CRS bounds to the WGS 84 lon/lat bbox the API expects."""
    return transform_bounds(SCENE_CRS, "EPSG:4326", minx, miny, maxx, maxy, densify_pts=21)


class FakeAsset:
    def __init__(self, href, extra_fields=None):
        self.href = str(href)
        self.extra_fields = {} if extra_fields is None else dict(extra_fields)


class FakeItem:
    """Minimal stand-in for a pystac Item."""

    def __init__(
        self,
        assets,
        *,
        timestamp=TIMESTAMP,
        properties=None,
        item_id="S2A_TEST",
        collection="sentinel-2-l2a",
    ):
        self.id = item_id
        self.datetime = timestamp
        self.collection_id = collection
        self.properties = {"eo:cloud_cover": 4.2}
        if properties is not None:
            self.properties.update(properties)
        self.assets = {name: FakeAsset(href) for name, href in assets.items()}
        self.bbox = list(utm_to_wgs84(*scene_bounds()))


def scene_bounds():
    """Full extent of the synthetic scene in its own CRS."""
    left, top = SCENE_ORIGIN
    span = SCENE_SIZE * SCENE_RES
    return (left, top - span, left + span, top)


@pytest.fixture
def scene(tmp_path):
    """A one-band 10 m asset, plus a second 10 m band and a 20 m band."""
    return {
        "B04": write_asset(tmp_path / "B04.tif"),
        "B08": write_asset(tmp_path / "B08.tif", fill=1000),
        "B11": write_asset(tmp_path / "B11.tif", size=100, res=20.0, fill=500),
    }


@pytest.fixture
def aoi():
    """A 400 m box (40 pixels at 10 m) inset from the scene's top-left corner."""
    left, top = SCENE_ORIGIN
    return utm_to_wgs84(left + 200.0, top - 600.0, left + 600.0, top - 200.0)


def make_item(scene, *, search_bbox=None, assets=None, timestamp=TIMESTAMP):
    hrefs = scene if assets is None else {name: scene[name] for name in assets}
    return eeo.io.STACItem(FakeItem(hrefs, timestamp=timestamp), search_bbox=search_bbox)


# --------------------------------------------------------------------------
# Cropping
# --------------------------------------------------------------------------
def test_load_crops_to_the_search_aoi_by_default(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load("B04")

    # The AOI is 40x40 pixels of the 200x200 scene; projecting a lon/lat box
    # into UTM can add a pixel of margin, never a whole tile.
    height, width = ds.get_shape()
    assert 40 <= height <= 43
    assert 40 <= width <= 43
    assert ds.get_count() == 1


def test_cropped_window_covers_the_requested_area(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load("B04")

    left, bottom, right, top = ds.to_rasterio().ds.bounds
    want = transform_bounds("EPSG:4326", SCENE_CRS, *aoi, densify_pts=21)
    assert left <= want[0] and bottom <= want[1]
    assert right >= want[2] and top >= want[3]
    assert ds.get_crs().to_epsg() == 32633


def test_explicit_bbox_overrides_the_search_aoi(scene, aoi):
    left, top = SCENE_ORIGIN
    smaller = utm_to_wgs84(left + 200.0, top - 400.0, left + 400.0, top - 200.0)

    ds = make_item(scene, search_bbox=aoi).load("B04", bbox=smaller)

    height, width = ds.get_shape()
    assert 20 <= height <= 23
    assert 20 <= width <= 23


def test_crop_false_reads_the_whole_scene(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load("B04", crop=False)

    assert ds.get_shape() == (SCENE_SIZE, SCENE_SIZE)


def test_no_aoi_anywhere_reads_the_whole_scene(scene):
    ds = make_item(scene).load("B04")

    assert ds.get_shape() == (SCENE_SIZE, SCENE_SIZE)


def test_cropped_values_match_the_source_window(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load("B04")

    with rio.open(scene["B04"]) as src:
        window = rio.windows.from_bounds(
            *transform_bounds("EPSG:4326", SCENE_CRS, *aoi, densify_pts=21),
            transform=src.transform,
        )
        expected_corner = src.read(1)[int(window.row_off) + 1, int(window.col_off) + 1]

    assert ds.to_array()[0, 1, 1] == expected_corner


def test_aoi_outside_the_scene_raises_validation_error(scene):
    far_away = (0.0, 0.0, 0.1, 0.1)  # Gulf of Guinea; the scene is in the Alps

    with pytest.raises(eeo.ValidationError, match="does not overlap"):
        make_item(scene).load("B04", bbox=far_away)


def test_aoi_partly_outside_the_scene_is_clipped(scene):
    left, top = SCENE_ORIGIN
    overhanging = utm_to_wgs84(left - 1000.0, top - 400.0, left + 400.0, top + 1000.0)

    ds = make_item(scene).load("B04", bbox=overhanging)

    height, width = ds.get_shape()
    assert height <= SCENE_SIZE and width <= SCENE_SIZE
    assert height > 0 and width > 0


# --------------------------------------------------------------------------
# Stacking several assets
# --------------------------------------------------------------------------
def test_several_assets_stack_into_one_dataset(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load(["B04", "B08"])

    assert ds.get_count() == 2
    assert ds.band_names == ["B04", "B08"]
    values = ds.to_array()
    assert np.all(values[1] == 1000)  # B08 was filled with a constant


def test_coarser_asset_is_resampled_onto_the_first_grid(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load(["B04", "B11"])

    # B11 is 20 m; it must come back on B04's 10 m grid, not its own.
    assert ds.get_count() == 2
    assert ds.get_shape() == make_item(scene, search_bbox=aoi).load("B04").get_shape()
    assert np.all(ds.to_array()[1] == 500)


def test_first_asset_defines_the_grid(scene, aoi):
    coarse_first = make_item(scene, search_bbox=aoi).load(["B11", "B04"])
    fine_first = make_item(scene, search_bbox=aoi).load(["B04", "B11"])

    assert coarse_first.get_shape() != fine_first.get_shape()
    assert coarse_first.band_names == ["B11", "B04"]


def test_multiband_asset_names_its_bands_after_the_asset(tmp_path, aoi):
    href = write_asset(tmp_path / "visual.tif", count=3)
    item = eeo.io.STACItem(FakeItem({"visual": href}), search_bbox=aoi)

    ds = item.load("visual")

    assert ds.get_count() == 3
    assert ds.band_names == ["visual_1", "visual_2", "visual_3"]


def test_asset_in_another_crs_is_reprojected_onto_the_first_grid(tmp_path, scene, aoi):
    # Same ground, UTM zone 32 instead of 33 - a real possibility for assets
    # from different collections.
    left, bottom, right, top = transform_bounds(SCENE_CRS, "EPSG:32632", *scene_bounds())
    other = tmp_path / "zone32.tif"
    with rio.open(
        other,
        "w",
        driver="GTiff",
        height=200,
        width=200,
        count=1,
        dtype="uint16",
        crs="EPSG:32632",
        transform=from_origin(left, top, (right - left) / 200, (top - bottom) / 200),
        nodata=0,
    ) as dst:
        dst.write(np.full((1, 200, 200), 777, dtype="uint16"))

    item = eeo.io.STACItem(FakeItem({"B04": scene["B04"], "other": other}), search_bbox=aoi)
    ds = item.load(["B04", "other"])

    assert ds.get_crs().to_epsg() == 32633
    assert ds.get_count() == 2
    # The reprojected band lands on the first asset's grid, values intact.
    assert np.all(ds.to_array()[1] == 777)


def test_asset_covering_less_ground_is_filled_with_nodata(tmp_path, scene, aoi):
    # 300 m asset against a 2 km scene: the AOI only partly overlaps it.
    partial = write_asset(tmp_path / "partial.tif", size=30, fill=42)

    item = eeo.io.STACItem(FakeItem({"B04": scene["B04"], "partial": partial}), search_bbox=aoi)
    ds = item.load(["B04", "partial"])

    band = ds.to_array()[1]
    assert ds.get_shape() == make_item(scene, search_bbox=aoi).load("B04").get_shape()
    assert (band == 42).any()  # the overlapping part
    assert (band == 0).any()  # the rest, filled with the asset's nodata


def test_cropping_an_unreferenced_asset_raises_validation_error(tmp_path, aoi):
    plain = tmp_path / "no_crs.tif"
    with rio.open(
        plain,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint16",
        transform=from_origin(0, 10, 1, 1),  # placed, but in no known CRS
    ) as dst:
        dst.write(np.ones((1, 10, 10), dtype="uint16"))

    item = eeo.io.STACItem(FakeItem({"plain": plain}), search_bbox=aoi)

    with pytest.raises(eeo.ValidationError, match="no CRS"):
        item.load("plain")

    # ...but it still reads whole.
    assert item.load("plain", crop=False).get_shape() == (10, 10)


# --------------------------------------------------------------------------
# Metadata carried onto the dataset
# --------------------------------------------------------------------------
def test_load_carries_timestamp_nodata_and_provenance(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load(["B04", "B08"])

    assert ds.timestamp == TIMESTAMP
    assert ds.get_metadata()["nodata"] == 0
    assert ds.attrs["stac_item"] == "S2A_TEST"
    assert ds.attrs["stac_collection"] == "sentinel-2-l2a"
    assert ds.attrs["stac_assets"] == ["B04", "B08"]


def test_loaded_dataset_is_rasterio_backed_and_chainable(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load(["B04", "B08"])

    ndvi = ds.ndvi(red="B04", nir="B08")

    assert ndvi.get_count() == 1
    assert ndvi.to_array().dtype == np.float32
    # Provenance survives the chain (the timestamp is what a time series needs).
    assert ndvi.timestamp == TIMESTAMP


def test_dtype_is_the_assets_own(scene, aoi):
    ds = make_item(scene, search_bbox=aoi).load("B04")

    assert ds.to_array().dtype == np.dtype("uint16")


def test_undated_item_loads_without_a_timestamp(scene, aoi):
    ds = make_item(scene, search_bbox=aoi, timestamp=None).load("B04")

    assert ds.timestamp is None


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def test_unknown_asset_raises_validation_error_listing_the_available_ones(scene):
    with pytest.raises(eeo.ValidationError, match="no asset 'B99'"):
        make_item(scene).load("B99")

    with pytest.raises(eeo.ValidationError, match="B04"):
        make_item(scene).load("B99")


@pytest.mark.parametrize("bad", [[], (), 7])
def test_invalid_assets_argument_raises_validation_error(scene, bad):
    with pytest.raises(eeo.ValidationError, match="asset"):
        make_item(scene).load(bad)


def test_bbox_with_crop_false_raises_validation_error(scene, aoi):
    with pytest.raises(eeo.ValidationError, match="crop=False"):
        make_item(scene).load("B04", bbox=aoi, crop=False)


def test_invalid_bbox_raises_validation_error(scene):
    with pytest.raises(eeo.ValidationError, match="bbox"):
        make_item(scene).load("B04", bbox=(1.0, 2.0, 3.0))


def test_invalid_resampling_method_raises_validation_error(scene, aoi):
    with pytest.raises(eeo.ValidationError, match="resampling"):
        make_item(scene, search_bbox=aoi).load(["B04", "B11"], resampling="teleport")


# --------------------------------------------------------------------------
# Search integration
# --------------------------------------------------------------------------
def test_search_result_items_inherit_the_search_aoi(scene, aoi, monkeypatch):
    import sys
    import types

    class FakeSearch:
        def items(self):
            return iter([FakeItem(scene)])

    class FakeClient:
        @classmethod
        def open(cls, url, modifier=None):
            return cls()

        def search(self, **params):
            return FakeSearch()

    module = types.ModuleType("pystac_client")
    module.Client = FakeClient
    monkeypatch.setitem(sys.modules, "pystac_client", module)

    results = eeo.stac_search("sentinel-2-l2a", bbox=aoi, sign=False)

    assert results[0].search_bbox == pytest.approx(aoi)
    # ...and loading from the search result crops to it without repeating it.
    assert results[0].load("B04").get_shape() < (SCENE_SIZE, SCENE_SIZE)


# --------------------------------------------------------------------------
# Sensor provenance: which satellite took the scene
# --------------------------------------------------------------------------
class TestSensorProvenance:
    """A STAC load must say which mission it came from.

    A quality layer cannot be decoded without it — Landsat's ``QA_PIXEL``
    puts cirrus on bit 2 for Landsat 8 and 9 and leaves that bit Unused on
    4, 5 and 7 — so before this the STAC route could load a `qa_pixel` band
    it could not mask, while the same scene loaded from a downloaded product
    masked fine.
    """

    @pytest.mark.parametrize(
        ("platform", "expected"),
        [
            ("landsat-9", "Landsat 9"),
            ("landsat-8", "Landsat 8"),
            ("landsat-7", "Landsat 7"),
            ("LANDSAT-5", "Landsat 5"),
            ("sentinel-2a", "Sentinel-2"),
            ("Sentinel-2B", "Sentinel-2"),
            ("sentinel-2", "Sentinel-2"),
        ],
    )
    def test_platform_becomes_a_mission_name(self, scene, platform, expected):
        # Both spellings are real: Planetary Computer writes "Sentinel-2B"
        # where Earth Search writes "sentinel-2b", so matching is
        # case-insensitive.
        item = eeo.io.STACItem(FakeItem(scene, properties={"platform": platform}))
        assert item.load(["B04"]).attrs["mission"] == expected

    def test_the_unit_letter_is_dropped_but_kept_in_platform(self, scene):
        # 2A and 2B are one mission for band numbering and quality layers,
        # which is what the name is used for; the unit stays available.
        attrs = (
            eeo.io.STACItem(FakeItem(scene, properties={"platform": "Sentinel-2B"}))
            .load(["B04"])
            .attrs
        )
        assert attrs["mission"] == "Sentinel-2"
        assert attrs["platform"] == "Sentinel-2B"

    def test_an_unrecognised_platform_records_no_mission(self, scene):
        # Naming the wrong mission would decode the wrong bits and produce a
        # plausible, wrong mask. Recording nothing leaves mask_clouds to ask.
        attrs = (
            eeo.io.STACItem(FakeItem(scene, properties={"platform": "terra"})).load(["B04"]).attrs
        )
        assert "mission" not in attrs
        assert attrs["platform"] == "terra"

    def test_a_sentinel2_item_records_its_processing_baseline(self, scene):
        # The baseline decides how stored values relate to reflectance: from
        # 04.00 an L2A product shifts them by BOA_ADD_OFFSET. Recorded under the
        # name load_sentinel2 uses, so a reader need not know the route.
        attrs = (
            eeo.io.STACItem(
                FakeItem(
                    scene,
                    properties={"platform": "Sentinel-2A", "processing:version": "05.11"},
                )
            )
            .load(["B04"])
            .attrs
        )
        assert attrs["processing_baseline"] == "05.11"

    def test_the_deprecated_baseline_field_is_still_read(self, scene):
        # The STAC Sentinel-2 extension deprecated s2:processing_baseline in
        # favour of processing:version; catalogs still publishing the old field
        # should not lose the value.
        attrs = (
            eeo.io.STACItem(
                FakeItem(
                    scene,
                    properties={
                        "platform": "Sentinel-2A",
                        "s2:processing_baseline": "02.07",
                    },
                )
            )
            .load(["B04"])
            .attrs
        )
        assert attrs["processing_baseline"] == "02.07"

    def test_the_current_baseline_field_wins_over_the_deprecated_one(self, scene):
        attrs = (
            eeo.io.STACItem(
                FakeItem(
                    scene,
                    properties={
                        "platform": "Sentinel-2A",
                        "processing:version": "05.11",
                        "s2:processing_baseline": "02.07",
                    },
                )
            )
            .load(["B04"])
            .attrs
        )
        assert attrs["processing_baseline"] == "05.11"

    def test_no_baseline_is_recorded_for_another_mission(self, scene):
        # Landsat has no processing baseline, and its processing version does
        # not mean the same thing, so recording it under this name would lie.
        attrs = (
            eeo.io.STACItem(
                FakeItem(
                    scene,
                    properties={"platform": "landsat-9", "processing:version": "LPGS_15.6.0"},
                )
            )
            .load(["B04"])
            .attrs
        )
        assert "processing_baseline" not in attrs

    def test_a_sentinel2_item_without_a_baseline_records_none(self, scene):
        attrs = (
            eeo.io.STACItem(FakeItem(scene, properties={"platform": "Sentinel-2A"}))
            .load(["B04"])
            .attrs
        )
        assert "processing_baseline" not in attrs

    def test_the_processing_time_is_recorded_for_every_mission(self, scene):
        # What tells two processings of one acquisition apart once the items are
        # gone, and the only such signal for a mission with no baseline.
        attrs = (
            eeo.io.STACItem(
                FakeItem(
                    scene,
                    properties={
                        "platform": "landsat-9",
                        "processing:datetime": "2024-09-11T00:00:00Z",
                    },
                )
            )
            .load(["B04"])
            .attrs
        )
        assert attrs["processed_at"] == dt.datetime(2024, 9, 11, tzinfo=dt.timezone.utc)

    def test_the_metadata_dates_stand_in_for_a_missing_processing_time(self, scene):
        attrs = (
            eeo.io.STACItem(
                FakeItem(scene, properties={"platform": "Sentinel-2A", "updated": "2026-01-02"})
            )
            .load(["B04"])
            .attrs
        )
        assert attrs["processed_at"].year == 2026

    def test_no_processing_time_is_recorded_when_the_item_states_none(self, scene):
        attrs = (
            eeo.io.STACItem(FakeItem(scene, properties={"platform": "Sentinel-2A"}))
            .load(["B04"])
            .attrs
        )
        assert "processed_at" not in attrs

    @pytest.mark.parametrize("value", [None, 42, "", "   ", ["landsat-9"]])
    def test_a_missing_or_unusable_platform_is_simply_absent(self, scene, value):
        item = eeo.io.STACItem(FakeItem(scene, properties={"platform": value}))
        attrs = item.load(["B04"]).attrs
        assert "mission" not in attrs
        assert "platform" not in attrs

    def test_instruments_are_recorded_when_given(self, scene):
        item = eeo.io.STACItem(
            FakeItem(scene, properties={"platform": "landsat-9", "instruments": ["oli", "tirs"]})
        )
        assert item.load(["B04"]).attrs["instruments"] == ["oli", "tirs"]

    def test_instruments_are_omitted_when_absent(self, scene):
        item = eeo.io.STACItem(FakeItem(scene, properties={"platform": "landsat-9"}))
        assert "instruments" not in item.load(["B04"]).attrs

    def test_the_existing_stac_provenance_still_rides_along(self, scene):
        attrs = (
            eeo.io.STACItem(FakeItem(scene, properties={"platform": "landsat-9"}))
            .load(["B04"])
            .attrs
        )
        assert attrs["stac_item"] == "S2A_TEST"
        assert attrs["stac_collection"] == "sentinel-2-l2a"
        assert attrs["stac_assets"] == ["B04"]

    def test_the_mission_string_matches_what_load_landsat_writes(self):
        # The parity assertion. load_landsat records f"Landsat {mission}";
        # anything else here and mask_clouds would parse one route and not
        # the other.
        from eeo.io.stac import _mission

        assert _mission({"platform": "landsat-9"}) == f"Landsat {9}"

    def test_a_landsat_scene_masks_without_being_told_the_mission(self, tmp_path):
        # The end this exists for. 22280 is USGS's own "High conf Cloud".
        assets = {
            "red": write_asset(tmp_path / "red.tif", fill=1000),
            "qa_pixel": write_asset(tmp_path / "qa.tif", fill=22280),
        }
        item = eeo.io.STACItem(
            FakeItem(
                assets,
                properties={"platform": "landsat-9", "instruments": ["oli", "tirs"]},
                item_id="LC09_TEST",
                collection="landsat-c2-l2",
            )
        )
        ds = item.load(["red", "qa_pixel"])
        assert ds.attrs["mission"] == "Landsat 9"
        out = ds.mask_clouds()
        assert (out.read()[0] == 0).all(), "a high-confidence cloud scene should mask entirely"

    def test_a_scene_without_a_platform_still_says_what_to_do(self, tmp_path):
        assets = {
            "red": write_asset(tmp_path / "red2.tif", fill=1000),
            "qa_pixel": write_asset(tmp_path / "qa2.tif", fill=22280),
        }
        item = eeo.io.STACItem(FakeItem(assets, item_id="LC09_TEST", collection="landsat-c2-l2"))
        with pytest.raises(ValidationError, match="which Landsat took the scene"):
            item.load(["red", "qa_pixel"]).mask_clouds()


# --------------------------------------------------------------------------
# Radiometric conversion from STAC metadata
# --------------------------------------------------------------------------
class TestSTACRadiometry:
    """Earth Search raster:bands and Planetary Computer baseline scaling."""

    def test_earth_search_raster_bands_scale_and_offset(self, tmp_path):
        item_raw = FakeItem(
            {
                "red": write_asset(tmp_path / "red.tif", fill=2500),
                "nir": write_asset(tmp_path / "nir.tif", fill=5000),
                "scl": write_asset(tmp_path / "scl.tif", fill=4),
            },
            properties={"platform": "sentinel-2b"},
        )
        item_raw.assets["red"].extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
        item_raw.assets["nir"].extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
        item = eeo.io.STACItem(item_raw)

        ds = item.load(["red", "nir", "scl"])
        data = ds.to_array()
        assert data.dtype == np.float32
        assert np.isnan(ds.get_metadata()["nodata"])
        assert ds.attrs["radiometry"] == "reflectance"
        assert ds.attrs["band_ids"] == ["B04", "B08", "SCL"]
        assert np.allclose(data[0], 0.15)
        assert np.allclose(data[1], 0.40)
        assert np.all(data[2] == 4.0)

        raw = item.load(["red", "nir", "scl"], reflectance=False)
        assert raw.to_array().dtype == np.uint16
        assert np.all(raw.to_array()[0] == 2500)

    def test_earth_search_boa_offset_applied_skips_double_offset(self, tmp_path):
        item_raw = FakeItem(
            {
                "red": write_asset(tmp_path / "red.tif", fill=264),
                "nir": write_asset(tmp_path / "nir.tif", fill=2822),
                "scl": write_asset(tmp_path / "scl.tif", fill=4),
            },
            properties={
                "platform": "sentinel-2b",
                "s2:processing_baseline": "05.11",
                "earthsearch:boa_offset_applied": True,
            },
        )
        item_raw.assets["red"].extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
        item_raw.assets["nir"].extra_fields = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
        ds = eeo.io.STACItem(item_raw).load(["red", "nir", "scl"])
        data = ds.to_array()
        assert data.dtype == np.float32
        assert ds.attrs["radiometry"] == "reflectance"
        assert ds.attrs["stac_scaling"] == {"red": (0.0001, 0.0), "nir": (0.0001, 0.0)}
        assert np.allclose(data[0], 0.0264)
        assert np.allclose(data[1], 0.2822)
        assert np.all(data[2] == 4.0)

    def test_earth_search_boa_offset_applied_skips_baseline_offset(self, tmp_path):
        item = eeo.io.STACItem(
            FakeItem(
                {"B04": write_asset(tmp_path / "B04.tif", fill=300)},
                properties={
                    "platform": "Sentinel-2B",
                    "s2:processing_baseline": "05.11",
                    "earthsearch:boa_offset_applied": True,
                },
            )
        )
        ds = item.load(["B04"])
        assert ds.attrs["band_offsets"] == {}
        assert np.allclose(ds.to_array()[0], 0.03)

    def test_planetary_computer_post_0400_baseline_scaling(self, tmp_path):
        item = eeo.io.STACItem(
            FakeItem(
                {
                    "B04": write_asset(tmp_path / "B04.tif", fill=3000),
                    "B08": write_asset(tmp_path / "B08.tif", fill=5500),
                    "SCL": write_asset(tmp_path / "SCL.tif", fill=9),
                },
                properties={"platform": "Sentinel-2A", "processing:version": "05.11"},
            )
        )

        ds = item.load(["B04", "B08", "SCL"])
        data = ds.to_array()
        assert data.dtype == np.float32
        assert ds.attrs["radiometry"] == "reflectance"
        assert np.allclose(data[0], 0.20)
        assert np.allclose(data[1], 0.45)
        assert np.all(data[2] == 9.0)

    def test_planetary_computer_pre_0400_baseline_has_no_offset(self, tmp_path):
        item = eeo.io.STACItem(
            FakeItem(
                {"B04": write_asset(tmp_path / "B04.tif", fill=3000)},
                properties={"platform": "Sentinel-2B", "s2:processing_baseline": "02.12"},
            )
        )

        ds = item.load(["B04"])
        assert np.allclose(ds.to_array()[0], 0.30)

    def test_landsat_stac_reflectance_and_thermal_raster_bands(self, tmp_path):
        item_raw = FakeItem(
            {
                "red": write_asset(tmp_path / "red.tif", fill=15000),
                "lwir11": write_asset(tmp_path / "st.tif", fill=44178),
                "qa_pixel": write_asset(tmp_path / "qa.tif", fill=21824),
            },
            properties={"platform": "landsat-9"},
            item_id="LC09_TEST",
            collection="landsat-c2-l2",
        )
        item_raw.assets["red"].extra_fields = {"raster:bands": [{"scale": 2.75e-5, "offset": -0.2}]}
        item_raw.assets["lwir11"].extra_fields = {
            "raster:bands": [{"scale": 0.00341802, "offset": 149.0}]
        }
        ds = eeo.io.STACItem(item_raw).load(["red", "lwir11", "qa_pixel"])
        data = ds.to_array()
        assert ds.attrs["radiometry"] == "reflectance+temperature"
        assert ds.attrs["units"] == {"red": "reflectance", "lwir11": "K"}
        assert ds.attrs["band_ids"] == ["SR_B4", "ST_B10", "QA_PIXEL"]
        assert np.allclose(data[0], 15000 * 2.75e-5 - 0.2)
        assert np.allclose(data[1], 44178 * 0.00341802 + 149.0, atol=1e-4)
        assert np.all(data[2] == 21824.0)

    def test_from_stac_forwards_reflectance_flag(self, tmp_path):
        pre = FakeItem(
            {"B04": write_asset(tmp_path / "pre.tif", fill=2000)},
            timestamp=dt.datetime(2021, 6, 1, tzinfo=UTC),
            properties={"platform": "Sentinel-2A", "processing:version": "03.00"},
            item_id="PRE",
        )
        post = FakeItem(
            {"B04": write_asset(tmp_path / "post.tif", fill=3000)},
            timestamp=dt.datetime(2022, 6, 1, tzinfo=UTC),
            properties={"platform": "Sentinel-2A", "processing:version": "04.00"},
            item_id="POST",
        )
        ts = eeo.EEOTimeSeries.from_stac([eeo.io.STACItem(pre), eeo.io.STACItem(post)], ["B04"])
        assert np.allclose(ts[0].to_array()[0], 0.20)
        assert np.allclose(ts[1].to_array()[0], 0.20)
        assert ts[0].attrs["radiometry"] == "reflectance"
        assert ts[1].attrs["radiometry"] == "reflectance"

        with pytest.warns(UserWarning, match="baseline 04.00"):
            raw_ts = eeo.EEOTimeSeries.from_stac(
                [eeo.io.STACItem(pre), eeo.io.STACItem(post)], ["B04"], reflectance=False
            )
        assert raw_ts[0].to_array().dtype == np.uint16
        assert np.all(raw_ts[0].to_array()[0] == 2000)
        assert np.all(raw_ts[1].to_array()[0] == 3000)

    def test_radiometry_helpers_handle_malformed_and_identity_metadata(self, tmp_path):
        from eeo.io.stac import _asset_raster_scaling, _band_table_for_mission

        assert _band_table_for_mission("Landsat 99") is None
        assert _band_table_for_mission("MODIS") is None

        class DummyAsset:
            def __init__(self, extra_fields):
                self.extra_fields = extra_fields

        assert _asset_raster_scaling(DummyAsset({"raster:bands": [{"offset": -0.1}]})) is None
        assert _asset_raster_scaling(DummyAsset({"raster:bands": [{"scale": "bad"}]})) is None
        assert (
            _asset_raster_scaling(DummyAsset({"raster:bands": [{"scale": 1.0, "offset": 0.0}]}))
            is None
        )

        item = eeo.io.STACItem(
            FakeItem(
                {"B04": write_asset(tmp_path / "B04.tif", fill=3000)},
                properties={"platform": "Sentinel-2B", "s2:processing_baseline": "invalid"},
            )
        )
        ds = item.load(["B04"])
        assert ds.to_array().dtype == np.uint16
        assert "radiometry" not in ds.attrs
