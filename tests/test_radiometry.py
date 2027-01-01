"""Tests for radiometric conversion (eeo/preprocessing/radiometry.py)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from affine import Affine

import eeo
from eeo.core.exceptions import ValidationError
from eeo.preprocessing import radiometry
from eeo.preprocessing.quality import qa_pixel_mask, scl_mask

# Official mission scaling constants pinned against:
# - Sentinel-2 L2A (SentiWiki): https://sentiwiki.copernicus.eu/web/s2-processing
# - Landsat C2 L2 (LSDS-1619 L8-9, LSDS-1618 L4-7):
#   https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products
S2_QUANTIFICATION = 10000.0
S2_BOA_OFFSET = -1000.0
LANDSAT_SR_MULT = 2.75e-5
LANDSAT_SR_ADD = -0.2
LANDSAT_ST_MULT = 0.00341802
LANDSAT_ST_ADD = 149.0

TRANSFORM = Affine(10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0)
TIMESTAMP = dt.datetime(2024, 9, 29, 10, 7, 19, tzinfo=dt.timezone.utc)


def _s2_dataset(
    array: np.ndarray,
    *,
    band_names: list[str],
    band_ids: list[str],
    offsets: dict[str, float] | None = None,
    quantification: float | None = S2_QUANTIFICATION,
    nodata: int | float | None = 0,
):
    attrs: dict = {
        "mission": "Sentinel-2",
        "level": "L2A",
        "bands": band_names,
        "band_ids": band_ids,
    }
    if quantification is not None:
        attrs["quantification_value"] = quantification
    if offsets is not None:
        attrs["band_offsets"] = offsets
    return eeo.load_array(
        array,
        transform=TRANSFORM,
        crs="EPSG:32632",
        nodata=nodata,
        timestamp=TIMESTAMP,
        attrs=attrs,
        band_names=band_names,
    )


def _landsat_dataset(
    array: np.ndarray,
    *,
    mission: int = 9,
    band_names: list[str],
    band_ids: list[str],
    reflectance_scaling: dict[str, tuple[float, float]] | None = None,
    temperature_scaling: dict[str, tuple[float, float]] | None = None,
    nodata: int | float | None = 0,
):
    attrs: dict = {
        "mission": f"Landsat {mission}",
        "level": "L2SP",
        "bands": band_names,
        "band_ids": band_ids,
    }
    if reflectance_scaling is not None:
        attrs["reflectance_scaling"] = reflectance_scaling
    if temperature_scaling is not None:
        attrs["temperature_scaling"] = temperature_scaling
    return eeo.load_array(
        array,
        transform=Affine(30.0, 0.0, 500000.0, 0.0, -30.0, 5000000.0),
        crs="EPSG:32632",
        nodata=nodata,
        timestamp=TIMESTAMP,
        attrs=attrs,
        band_names=band_names,
    )


class TestSentinel2Reflectance:
    """Sentinel-2 Level-2A DN to surface reflectance conversion."""

    def test_post_0400_applies_offset_and_masks_nodata_first(self):
        red = np.array([[0, 500, 1000, 3500]], dtype=np.uint16)
        nir = np.array([[0, 1500, 5000, 6000]], dtype=np.uint16)
        ds = _s2_dataset(
            np.stack([red, nir]),
            band_names=["red", "nir"],
            band_ids=["B04", "B08"],
            offsets={"B04": S2_BOA_OFFSET, "B08": S2_BOA_OFFSET},
        )

        out = ds.to_reflectance()
        data = out.to_array()

        assert data.dtype == np.float32
        assert np.isnan(out.get_metadata()["nodata"])
        assert np.isnan(data[0, 0, 0]) and np.isnan(data[1, 0, 0])
        # Valid negative reflectance (0 < DN < 1000) is preserved, not clamped.
        assert data[0, 0, 1] == pytest.approx(-0.05)
        assert data[0, 0, 2] == pytest.approx(0.0)
        assert data[0, 0, 3] == pytest.approx(0.25)
        assert data[1, 0, 1:] == pytest.approx([0.05, 0.4, 0.5])
        assert out.attrs["radiometry"] == "reflectance"
        assert out.timestamp == TIMESTAMP
        assert out.band_names == ["red", "nir"]
        assert out.get_crs() == ds.to_rasterio().get_crs()
        assert out.get_transform() == TRANSFORM

    def test_pre_0400_has_no_offset(self):
        red = np.array([[0, 1000, 2500]], dtype=np.uint16)
        ds = _s2_dataset(
            red,
            band_names=["red"],
            band_ids=["B04"],
            offsets={},
        )

        data = ds.to_reflectance().to_array()[0]
        assert np.isnan(data[0, 0])
        assert data[0, 1:] == pytest.approx([0.1, 0.25])

    def test_no_declared_nodata_keeps_all_pixels_and_nodata_none(self):
        red = np.array([[500, 2000]], dtype=np.uint16)
        ds = _s2_dataset(
            red,
            band_names=["red"],
            band_ids=["B04"],
            offsets={"B04": S2_BOA_OFFSET},
            nodata=None,
        )

        out = ds.to_reflectance()
        assert out.get_metadata()["nodata"] is None
        assert out.to_array()[0, 0] == pytest.approx([-0.05, 0.1])

    def test_quality_and_ancillary_bands_pass_through_unchanged(self):
        red = np.array([[0, 3000]], dtype=np.uint16)
        scl = np.array([[0, 9]], dtype=np.uint16)
        aot = np.array([[0, 123]], dtype=np.uint16)
        wvp = np.array([[0, 1500]], dtype=np.uint16)
        tci = np.array([[0, 255]], dtype=np.uint16)
        ds = _s2_dataset(
            np.stack([red, scl, aot, wvp, tci]),
            band_names=["red", "scl", "aot", "wvp", "tci"],
            band_ids=["B04", "SCL", "AOT", "WVP", "TCI"],
            offsets={"B04": S2_BOA_OFFSET},
        )

        data = ds.to_reflectance().to_array()
        assert np.isnan(data[0, 0, 0])
        assert data[0, 0, 1] == pytest.approx(0.2)
        # Class 0 in SCL is NOT replaced with NaN.
        np.testing.assert_array_equal(data[1], [[0.0, 9.0]])
        np.testing.assert_array_equal(scl_mask(data[1]), scl_mask(scl))
        np.testing.assert_array_equal(data[2], [[0.0, 123.0]])
        np.testing.assert_array_equal(data[3], [[0.0, 1500.0]])
        np.testing.assert_array_equal(data[4], [[0.0, 255.0]])

    def test_quality_only_dataset_is_not_scaled_or_flagged_converted(self):
        scl = np.array([[0, 4, 9]], dtype=np.uint16)
        ds = _s2_dataset(scl, band_names=["scl"], band_ids=["SCL"], quantification=None)

        out = ds.to_reflectance()
        np.testing.assert_array_equal(out.to_array()[0], [[0.0, 4.0, 9.0]])
        assert out.get_metadata()["nodata"] == 0
        assert "radiometry" not in out.attrs


class TestLandsatReflectance:
    """Landsat Collection 2 Level-2 SR conversion."""

    def test_landsat9_reflectance_scaling_and_nodata(self):
        sr_b4 = np.array([[0, 7273, 18182]], dtype=np.uint16)
        sr_b5 = np.array([[0, 10000, 25455]], dtype=np.uint16)
        ds = _landsat_dataset(
            np.stack([sr_b4, sr_b5]),
            mission=9,
            band_names=["red", "nir08"],
            band_ids=["SR_B4", "SR_B5"],
            reflectance_scaling={
                "SR_B4": (LANDSAT_SR_MULT, LANDSAT_SR_ADD),
                "SR_B5": (LANDSAT_SR_MULT, LANDSAT_SR_ADD),
            },
        )

        out = ds.to_reflectance()
        data = out.to_array()

        assert data.dtype == np.float32
        assert np.isnan(out.get_metadata()["nodata"])
        assert np.isnan(data[0, 0, 0]) and np.isnan(data[1, 0, 0])
        np.testing.assert_allclose(
            data[0, 0, 1:],
            sr_b4[0, 1:] * LANDSAT_SR_MULT + LANDSAT_SR_ADD,
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            data[1, 0, 1:],
            sr_b5[0, 1:] * LANDSAT_SR_MULT + LANDSAT_SR_ADD,
            rtol=1e-6,
            atol=1e-6,
        )
        assert out.attrs["radiometry"] == "reflectance"

    def test_landsat_quality_and_ancillary_bands_pass_through(self):
        red = np.array([[0, 15000]], dtype=np.uint16)
        qa = np.array([[1, 21824]], dtype=np.uint16)
        radsat = np.array([[0, 4]], dtype=np.uint16)
        aerosol = np.array([[1, 130]], dtype=np.uint16)
        ds = _landsat_dataset(
            np.stack([red, qa, radsat, aerosol]),
            mission=9,
            band_names=["red", "qa_pixel", "qa_radsat", "qa_aerosol"],
            band_ids=["SR_B4", "QA_PIXEL", "QA_RADSAT", "SR_QA_AEROSOL"],
            reflectance_scaling={"SR_B4": (LANDSAT_SR_MULT, LANDSAT_SR_ADD)},
        )

        data = ds.to_reflectance().to_array()
        assert np.isnan(data[0, 0, 0])
        np.testing.assert_array_equal(data[1], [[1.0, 21824.0]])
        np.testing.assert_array_equal(
            qa_pixel_mask(data[1], mission=9), qa_pixel_mask(qa, mission=9)
        )
        np.testing.assert_array_equal(data[2], [[0.0, 4.0]])
        np.testing.assert_array_equal(data[3], [[1.0, 130.0]])

    def test_landsat7_uses_tm_band_table(self):
        red = np.array([[0, 12000]], dtype=np.uint16)
        cloud_qa = np.array([[0, 2]], dtype=np.uint16)
        opacity = np.array([[0, 50]], dtype=np.uint16)
        ds = _landsat_dataset(
            np.stack([red, cloud_qa, opacity]),
            mission=7,
            band_names=["red", "cloud_qa", "atmos_opacity"],
            band_ids=["SR_B3", "SR_CLOUD_QA", "SR_ATMOS_OPACITY"],
            reflectance_scaling={"SR_B3": (LANDSAT_SR_MULT, LANDSAT_SR_ADD)},
        )

        data = ds.to_reflectance().to_array()
        assert np.isnan(data[0, 0, 0])
        assert data[0, 0, 1] == pytest.approx(12000 * LANDSAT_SR_MULT + LANDSAT_SR_ADD)
        np.testing.assert_array_equal(data[1], [[0.0, 2.0]])
        np.testing.assert_array_equal(data[2], [[0.0, 50.0]])

    def test_landsat9_thermal_band_converts_to_kelvin(self):
        st_b10 = np.array([[0, 44178, 50000]], dtype=np.uint16)
        ds = _landsat_dataset(
            st_b10,
            mission=9,
            band_names=["lwir11"],
            band_ids=["ST_B10"],
            temperature_scaling={"ST_B10": (LANDSAT_ST_MULT, LANDSAT_ST_ADD)},
        )

        out = ds.to_reflectance()
        data = out.to_array()[0]
        assert data.dtype == np.float32
        assert np.isnan(data[0, 0])
        np.testing.assert_allclose(
            data[0, 1:],
            st_b10[0, 1:] * LANDSAT_ST_MULT + LANDSAT_ST_ADD,
            rtol=1e-6,
            atol=1e-4,
        )
        assert out.attrs["radiometry"] == "temperature"
        assert out.attrs["units"] == {"lwir11": "K"}

    def test_landsat7_thermal_band_st_b6_converts_to_kelvin(self):
        st_b6 = np.array([[0, 40000]], dtype=np.uint16)
        ds = _landsat_dataset(
            st_b6,
            mission=7,
            band_names=["lwir"],
            band_ids=["ST_B6"],
            temperature_scaling={"ST_B6": (LANDSAT_ST_MULT, LANDSAT_ST_ADD)},
        )

        out = ds.to_reflectance()
        data = out.to_array()[0]
        assert np.isnan(data[0, 0])
        assert data[0, 1] == pytest.approx(40000 * LANDSAT_ST_MULT + LANDSAT_ST_ADD, abs=1e-4)
        assert out.attrs["radiometry"] == "temperature"
        assert out.attrs["units"] == {"lwir": "K"}

    def test_landsat_mixed_reflectance_thermal_and_quality(self):
        red = np.array([[0, 15000]], dtype=np.uint16)
        st = np.array([[0, 44178]], dtype=np.uint16)
        qa = np.array([[1, 21824]], dtype=np.uint16)
        ds = _landsat_dataset(
            np.stack([red, st, qa]),
            mission=9,
            band_names=["red", "lwir11", "qa_pixel"],
            band_ids=["SR_B4", "ST_B10", "QA_PIXEL"],
            reflectance_scaling={"SR_B4": (LANDSAT_SR_MULT, LANDSAT_SR_ADD)},
            temperature_scaling={"ST_B10": (LANDSAT_ST_MULT, LANDSAT_ST_ADD)},
        )

        out = ds.to_reflectance()
        data = out.to_array()
        assert out.attrs["radiometry"] == "reflectance+temperature"
        assert out.attrs["units"] == {"red": "reflectance", "lwir11": "K"}
        assert np.isnan(data[0, 0, 0]) and np.isnan(data[1, 0, 0])
        assert data[0, 0, 1] == pytest.approx(15000 * LANDSAT_SR_MULT + LANDSAT_SR_ADD)
        assert data[1, 0, 1] == pytest.approx(44178 * LANDSAT_ST_MULT + LANDSAT_ST_ADD, abs=1e-4)
        np.testing.assert_array_equal(data[2], [[1.0, 21824.0]])

    def test_missing_temperature_scaling_raises(self):
        ds = _landsat_dataset(
            np.array([[44178]], dtype=np.uint16),
            mission=9,
            band_names=["lwir11"],
            band_ids=["ST_B10"],
            temperature_scaling={},
        )
        with pytest.raises(ValidationError, match="ST_B10"):
            ds.to_reflectance()

    def test_double_application_refused_for_temperature(self):
        ds = _landsat_dataset(
            np.array([[44178]], dtype=np.uint16),
            mission=9,
            band_names=["lwir11"],
            band_ids=["ST_B10"],
            temperature_scaling={"ST_B10": (LANDSAT_ST_MULT, LANDSAT_ST_ADD)},
        )
        kelvin = ds.to_reflectance()
        with pytest.raises(ValidationError, match="already converted"):
            kelvin.to_reflectance()


class TestValidationAndStreaming:
    """Error handling, idempotency guard, and block-wise invariance."""

    def test_plain_dataset_without_coefficients_raises(self):
        ds = eeo.load_array(
            np.full((4, 4), 1000, dtype=np.uint16), transform=TRANSFORM, crs="EPSG:32632"
        )
        with pytest.raises(ValidationError, match="radiometric coefficients are missing"):
            ds.to_reflectance()

    def test_sentinel2_missing_quantification_raises(self):
        ds = _s2_dataset(
            np.full((2, 2), 2000, dtype=np.uint16),
            band_names=["red"],
            band_ids=["B04"],
            quantification=None,
        )
        with pytest.raises(ValidationError, match="quantification_value"):
            ds.to_reflectance()

    def test_sentinel2_partial_band_offsets_raises(self):
        ds = _s2_dataset(
            np.full((2, 2, 2), 2000, dtype=np.uint16),
            band_names=["red", "nir"],
            band_ids=["B04", "B08"],
            offsets={"B04": S2_BOA_OFFSET},
        )
        with pytest.raises(ValidationError, match="B08"):
            ds.to_reflectance()

    def test_landsat_missing_band_coefficients_raises(self):
        ds = _landsat_dataset(
            np.full((2, 2), 10000, dtype=np.uint16),
            band_names=["red"],
            band_ids=["SR_B4"],
            reflectance_scaling={},
        )
        with pytest.raises(ValidationError, match="SR_B4"):
            ds.to_reflectance()

    def test_double_application_is_refused(self):
        ds = _s2_dataset(
            np.array([[2000, 3000]], dtype=np.uint16),
            band_names=["red"],
            band_ids=["B04"],
            offsets={"B04": S2_BOA_OFFSET},
        )
        refl = ds.to_reflectance()
        with pytest.raises(ValidationError, match="already converted"):
            refl.to_reflectance()

    def test_unknown_band_on_known_mission_raises(self):
        ds = _s2_dataset(
            np.array([[2000]], dtype=np.uint16),
            band_names=["custom"],
            band_ids=["CUSTOM"],
            offsets={},
        )
        with pytest.raises(ValidationError, match="does not match any known band"):
            ds.to_reflectance()

    def test_blockwise_matches_single_block(self, monkeypatch):
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 8000, size=(2, 17, 19), dtype=np.uint16)
        arr[0, 0, :] = 0
        ds = _s2_dataset(
            arr,
            band_names=["red", "nir"],
            band_ids=["B04", "B08"],
            offsets={"B04": S2_BOA_OFFSET, "B08": S2_BOA_OFFSET},
        )

        whole = ds.to_reflectance().to_array()
        monkeypatch.setattr(radiometry, "resolve_block_shape", lambda shape: (5, 7))
        chunked = ds.to_reflectance().to_array()
        np.testing.assert_array_equal(chunked, whole)

    def test_works_on_plain_sentinel2_scene_and_fixes_ndvi(self, tmp_path):
        from product_fixtures import build_safe

        safe = build_safe(tmp_path)
        raw = eeo.load_sentinel2(safe, ["red", "nir"], reflectance=False)
        refl = raw.to_reflectance()
        assert refl.to_array().dtype == np.float32
        assert refl.attrs["radiometry"] == "reflectance"
        expected_red = (raw.to_array()[0].astype(np.float64) - 1000.0) / 10000.0
        np.testing.assert_allclose(refl.to_array()[0], expected_red, rtol=1e-6, atol=1e-6)
