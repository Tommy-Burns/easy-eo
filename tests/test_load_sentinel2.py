"""Tests for load_sentinel2 (eeo/io/products.py).

The fixture, from :mod:`product_fixtures`, is a real ``.SAFE`` tree: genuine
JPEG 2000 images written through GDAL, laid out in the resolution
subdirectories a product uses, under manifests of the real shape — the same
manifests the metadata tests parse. So the loader is exercised over actual
image reads, actual warping between resolutions, and actual georeferencing;
nothing about the read path is stubbed. Nothing is downloaded.
"""

import shutil

import numpy as np
import pytest
import rasterio as rio
from rasterio.warp import transform_bounds

import eeo
from eeo.core.exceptions import ValidationError
from product_fixtures import (
    S2_FILL as FILL,
)
from product_fixtures import (
    S2_GRANULE as GRANULE,
)
from product_fixtures import (
    S2_LAYOUT as LAYOUT,
)
from product_fixtures import (
    S2_SENSING_TIME,
    build_safe,
)
from product_fixtures import (
    S2_SIZE_10M as SIZE_10M,
)
from product_fixtures import (
    S2_STEM as STEM,
)
from product_fixtures import (
    S2_ULX as ULX,
)
from product_fixtures import (
    S2_ULY as ULY,
)


@pytest.fixture
def safe(tmp_path):
    """A whole Level-2A product, images included."""
    return build_safe(tmp_path)


class TestValuesAndNaming:
    """A load returns the product's own numbers under common band names."""

    def test_bands_come_back_as_reflectance_by_default(self, safe):
        scene = eeo.load_sentinel2(safe, ["red", "nir"])
        array = scene.to_array()
        assert array.dtype == np.float32
        assert np.isnan(scene.get_metadata()["nodata"])
        assert scene.attrs["radiometry"] == "reflectance"
        assert array[0][0, 0] == pytest.approx((FILL["B04"] - 1000.0) / 10000.0)
        assert array[1][0, 0] == pytest.approx((FILL["B08"] - 1000.0) / 10000.0)

    def test_bands_come_back_as_stored_digital_numbers_when_requested(self, safe):
        scene = eeo.load_sentinel2(safe, ["red", "nir"], reflectance=False)
        array = scene.to_array()
        assert array.dtype == np.uint16
        assert array[0][0, 0] == FILL["B04"]
        assert array[1][0, 0] == FILL["B08"]

    def test_values_match_reading_the_image_directly_with_reflectance_false(self, safe):
        direct = safe / "GRANULE" / GRANULE / "IMG_DATA" / "R10m" / f"{STEM}_B04_10m.jp2"
        with rio.open(direct) as src:
            expected = src.read(1)
        got = eeo.load_sentinel2(safe, ["red"], reflectance=False).to_array()[0]
        assert np.array_equal(got, expected)

    def test_band_names_are_common_names(self, safe):
        assert eeo.load_sentinel2(safe, ["red", "nir"]).band_names == ["red", "nir"]

    def test_native_ids_resolve_to_common_names(self, safe):
        assert eeo.load_sentinel2(safe, ["B04", "B08"]).band_names == ["red", "nir"]

    def test_order_follows_the_request(self, safe):
        scene = eeo.load_sentinel2(safe, ["nir", "red"], reflectance=False)
        assert scene.band_names == ["nir", "red"]
        assert scene.to_array()[0][0, 0] == FILL["B08"]

    def test_georeferencing_and_timestamp(self, safe):
        scene = eeo.load_sentinel2(safe, ["red"])
        assert scene.get_crs().to_string() == "EPSG:32632"
        assert scene.get_transform()[0] == 10.0
        assert scene.timestamp.isoformat() == S2_SENSING_TIME

    def test_provenance_is_recorded(self, safe):
        attrs = eeo.load_sentinel2(safe, ["red"]).attrs
        assert attrs["mission"] == "Sentinel-2"
        assert attrs["level"] == "L2A"
        assert attrs["tile"] == "T32TPS"
        assert attrs["processing_baseline"] == "05.11"
        assert attrs["bands"] == ["red"] and attrs["band_ids"] == ["B04"]
        # The coefficients a reader needs to convert to reflectance by hand.
        assert attrs["quantification_value"] == 10000.0
        assert attrs["band_offsets"]["B04"] == -1000.0


class TestResolution:
    """The output grid keeps the finest detail requested, and no more."""

    def test_default_is_the_finest_native_resolution(self, safe):
        scene = eeo.load_sentinel2(safe, ["red", "swir16"])
        assert scene.get_transform()[0] == 10.0
        assert scene.to_array().shape == (2, SIZE_10M, SIZE_10M)

    def test_all_coarse_bands_stay_coarse(self, safe):
        # Nothing requested was sensed at 10 m, so upsampling would invent detail.
        scene = eeo.load_sentinel2(safe, ["swir16", "swir22"])
        assert scene.get_transform()[0] == 20.0

    def test_explicit_resolution(self, safe):
        scene = eeo.load_sentinel2(safe, ["red", "swir16"], resolution=20)
        assert scene.get_transform()[0] == 20.0
        assert scene.to_array().shape == (2, SIZE_10M // 2, SIZE_10M // 2)

    def test_coarse_band_is_warped_onto_the_fine_grid(self, safe):
        scene = eeo.load_sentinel2(safe, ["red", "swir16"], resolution=10, reflectance=False)
        array = scene.to_array()
        assert array.shape == (2, SIZE_10M, SIZE_10M)
        assert array[1][0, 0] == FILL["B11"]

    def test_order_is_restored_when_a_coarse_band_leads(self, safe):
        # swir16 cannot define a 10 m grid, so red leads internally; the
        # caller's order must survive that.
        scene = eeo.load_sentinel2(safe, ["swir16", "red"], resolution=10, reflectance=False)
        assert scene.band_names == ["swir16", "red"]
        array = scene.to_array()
        assert array[0][0, 0] == FILL["B11"]
        assert array[1][0, 0] == FILL["B04"]

    def test_invalid_resolution_rejected(self, safe):
        with pytest.raises(ValidationError, match="resolution must be one of"):
            eeo.load_sentinel2(safe, ["red"], resolution=15)

    def test_no_band_at_the_requested_resolution(self, safe):
        # B08 exists only at 10 m, so a 20 m request has no grid to read onto.
        with pytest.raises(ValidationError) as excinfo:
            eeo.load_sentinel2(safe, ["nir"], resolution=20)
        message = str(excinfo.value)
        assert "none of the requested bands is written at 20 m" in message
        assert "nir at 10 m" in message


class TestQualityBands:
    """Class numbers are never blended, whatever resampling is asked for."""

    def test_scl_keeps_its_classes_when_warped(self, safe):
        # SCL is written at 20 m and must land on the 10 m grid by nearest
        # neighbour even though bilinear was requested for the rest.
        scene = eeo.load_sentinel2(safe, ["red", "scl"], resolution=10, resampling="bilinear")
        classes = set(np.unique(scene.to_array()[1]))
        assert classes <= {4, 9}, f"blending invented classes: {sorted(classes)}"

    def test_scl_can_be_loaded_alone(self, safe):
        scene = eeo.load_sentinel2(safe, ["scl"])
        assert scene.band_names == ["scl"]
        assert scene.get_transform()[0] == 20.0


class TestCropping:
    """A bbox bounds what is read."""

    def test_bbox_reads_a_window(self, safe):
        bounds = transform_bounds(
            "EPSG:32632", "EPSG:4326", ULX, ULY - 200, ULX + 200, ULY, densify_pts=21
        )
        scene = eeo.load_sentinel2(safe, ["red"], bbox=bounds)
        height, width = scene.to_array().shape[-2:]
        assert height < SIZE_10M and width < SIZE_10M

    def test_bbox_outside_the_tile_rejected(self, safe):
        with pytest.raises(ValidationError, match="does not overlap"):
            eeo.load_sentinel2(safe, ["red"], bbox=(-50.0, -30.0, -49.9, -29.9))


class TestRefusals:
    """Unsupported or malformed requests fail with an actionable message."""

    def test_level1c_is_refused(self, tmp_path):
        safe = build_safe(tmp_path, level="1C", product_type="S2MSI1C")
        with pytest.raises(ValidationError, match="Level-1C is not supported"):
            eeo.load_sentinel2(safe, ["red"])

    def test_unknown_band_rejected(self, safe):
        with pytest.raises(ValidationError, match="no band 'purple'"):
            eeo.load_sentinel2(safe, ["purple"])

    def test_duplicate_band_rejected(self, safe):
        with pytest.raises(ValidationError, match="named twice"):
            eeo.load_sentinel2(safe, ["red", "B04"])

    def test_empty_band_list_rejected(self, safe):
        with pytest.raises(ValidationError, match="at least one band"):
            eeo.load_sentinel2(safe, [])

    def test_a_bare_string_is_not_a_band_list(self, safe):
        with pytest.raises(ValidationError, match="expected a sequence of band names"):
            eeo.load_sentinel2(safe, "red")

    def test_band_absent_from_the_product(self, tmp_path):
        layout = {k: v for k, v in LAYOUT.items() if k != "B12"}
        safe = build_safe(tmp_path, layout=layout)
        with pytest.raises(ValidationError, match="no 'swir22' \\(B12\\) band at all"):
            eeo.load_sentinel2(safe, ["swir22"])

    def test_manifest_listing_a_file_that_is_missing(self, tmp_path):
        safe = build_safe(tmp_path, omit_file=("B04", 10))
        with pytest.raises(ValidationError, match="lists an image the product does not hold"):
            eeo.load_sentinel2(safe, ["red"], resolution=10)


class TestChaining:
    """The result is an ordinary dataset and behaves like one."""

    def test_ndvi_by_band_name(self, safe):
        scene = eeo.load_sentinel2(safe, ["red", "nir"])
        ndvi = scene.ndvi(red="red", nir="nir")
        red = (FILL["B04"] - 1000.0) / 10000.0
        nir = (FILL["B08"] - 1000.0) / 10000.0
        expected = (nir - red) / (nir + red)
        assert ndvi.to_array()[0][0, 0] == pytest.approx(expected, abs=1e-6)

    def test_names_survive_a_save_and_reload(self, safe, tmp_path):
        out = tmp_path / "stack.tif"
        eeo.load_sentinel2(safe, ["red", "nir"]).save_raster(out)
        assert eeo.load_raster(out).band_names == ["red", "nir"]


class TestFindingTheProduct:
    """What the loader accepts as a path to a product."""

    def test_the_folder_the_safe_was_unpacked_into(self, tmp_path, safe):
        # Unzipping leaves a folder holding the .SAFE. Pointing at that folder
        # must load the same scene as pointing at the .SAFE itself.
        from_parent = eeo.load_sentinel2(tmp_path, ["red"])
        from_safe = eeo.load_sentinel2(safe, ["red"])
        np.testing.assert_array_equal(from_parent.to_array(), from_safe.to_array())
        assert from_parent.attrs["product"] == from_safe.attrs["product"]

    def test_a_folder_holding_two_products_is_refused(self, tmp_path, safe):
        twin = tmp_path / "S2A_MSIL2A_20200101T100000_N0212_R022_T32TPS_20200101T120000.SAFE"
        shutil.copytree(safe, twin)
        with pytest.raises(ValidationError, match="holds 2 Sentinel-2 products"):
            eeo.load_sentinel2(tmp_path, ["red"])


class TestPartialOverlap:
    """A bbox reaching past the tile returns the overlap, not padding."""

    def test_a_bbox_straddling_the_edge_is_clipped(self, safe):
        extent = SIZE_10M * 10
        # Half the requested window lies west and south of the tile.
        straddling = transform_bounds(
            "EPSG:32632",
            "EPSG:4326",
            ULX - extent / 2,
            ULY - extent / 2,
            ULX + extent / 2,
            ULY,
            densify_pts=21,
        )
        scene = eeo.load_sentinel2(safe, ["red"], bbox=straddling, reflectance=False)
        height, width = scene.to_array().shape[-2:]
        assert 0 < height < SIZE_10M and 0 < width < SIZE_10M
        # The window starts at the tile's own corner, not at the requested one.
        assert scene.get_transform()[2] == ULX
        assert scene.get_transform()[5] == ULY
        # Every pixel returned is real data, not fill.
        assert np.all(scene.to_array()[0] == FILL["B04"])


class TestNodata:
    """A load must carry the fill value ESA declares.

    The JP2s themselves declare none — the fixture's images are written
    without a nodata tag for that reason — so this is entirely a question of
    whether the loader reads the manifest. Before 25.12 it did not, and a
    Sentinel-2 load reported ``nodata=None``: by the nodata contract's rule 5
    every fill pixel then counts as a measurement, and `mask_clouds` cannot
    run at all because there is no value a masked pixel could take.
    """

    def test_the_images_themselves_declare_no_nodata(self, safe):
        # The premise. If this ever fails, the fixture has drifted away from
        # what a real product looks like and the rest of this class is
        # testing nothing.
        path = safe / "GRANULE" / GRANULE / "IMG_DATA" / "R10m" / f"{STEM}_B04_10m.jp2"
        with rio.open(path) as src:
            assert src.nodata is None

    def test_a_load_reports_nan_nodata_for_reflectance_and_raw_sentinel_otherwise(self, safe):
        refl = eeo.load_sentinel2(safe, bands=["red", "nir"])
        raw = eeo.load_sentinel2(safe, bands=["red", "nir"], reflectance=False)
        assert np.isnan(refl.get_metadata()["nodata"])
        assert raw.get_metadata()["nodata"] == 0

    @pytest.mark.parametrize("bands", [["red"], ["red", "scl"], ["scl", "red"], ["scl"]])
    def test_the_value_does_not_depend_on_band_order(self, safe, bands):
        # The first source read supplies nodata, so a value that came from an
        # image tag would vary with which band led.
        assert (
            eeo.load_sentinel2(safe, bands=bands, reflectance=False).get_metadata()["nodata"] == 0
        )

    def test_a_product_declaring_nothing_still_loads(self, tmp_path):
        # No nodata anywhere is a legitimate product, not an error, and must
        # not be silently assigned a sentinel.
        safe = build_safe(tmp_path, special_values="")
        assert eeo.load_sentinel2(safe, bands=["red"]).get_metadata()["nodata"] is None

    def test_a_nodata_the_images_declare_wins_over_the_manifest(self, safe, monkeypatch):
        """The raster's own header is the more specific statement.

        Tested at the seam rather than by writing a nodata tag into the
        fixture's JP2s, because JPEG 2000 has no nodata of its own: GDAL keeps
        it in a ``.aux.xml`` sidecar, and whether that survives a write-read
        round trip varies by GDAL build. Asserting it would test the driver.
        What belongs to this loader is only what it does with the value the
        reader hands back, so that is what is substituted here.
        """
        from eeo.io import products

        real = products.read_onto_common_grid

        def declares_nodata(*args, **kwargs):
            stacked, grid, _, names = real(*args, **kwargs)
            return stacked, grid, 65535, names

        monkeypatch.setattr(products, "read_onto_common_grid", declares_nodata)
        assert (
            eeo.load_sentinel2(safe, bands=["red"], reflectance=False).get_metadata()["nodata"]
            == 65535
        )

    def test_the_scene_can_be_masked_without_being_told_the_fill_value(self, safe):
        # Default reflectance load masks clouds to NaN; raw load masks to 0.
        refl_out = eeo.load_sentinel2(safe, bands=["red", "scl"]).mask_clouds()
        assert np.isnan(refl_out.get_metadata()["nodata"])
        assert np.isnan(refl_out.read()[0]).any(), "the fixture's cloudy half was not masked"
        raw_out = eeo.load_sentinel2(safe, bands=["red", "scl"], reflectance=False).mask_clouds()
        assert raw_out.get_metadata()["nodata"] == 0
        assert (raw_out.read()[0] == 0).any(), "the fixture's cloudy half was not masked"
