Loading Downloaded Scenes
=========================

:doc:`loading_satellite_data` reads scenes from a catalog over the network.
This page covers the other case: a product you have already downloaded, sitting
on disk as a folder or as the archive it arrived in.

:func:`~eeo.load_sentinel2` reads a Copernicus ``.SAFE`` product.
:func:`~eeo.load_landsat` reads a USGS Collection 2 Level-2 product — one
function for Landsat 4, 5, 7, 8, and 9. Both return the same
:class:`~eeo.core.EEORasterDataset` as a catalog load, on the same grid, with
the same band names, so a workflow does not care which route the data took.

Neither needs an optional extra.

.. seealso::

   :doc:`loading_satellite_data` for reading the same scenes from a catalog,
   :doc:`band_names` for addressing bands by name, and :doc:`spectral_indices`
   for the indices computed here.

-----

Quickstart
----------

.. code-block:: python

   import eeo

   scene = eeo.load_sentinel2(
       path="S2B_MSIL2A_20240830T100559_N0511_R022_T32TPS_20240830T134009.SAFE",
       bands=["red", "nir"],
       bbox=(11.0, 46.5, 11.2, 46.7),
   )
   ndvi = scene.ndvi(red="red", nir="nir")

Landsat is the same call:

.. code-block:: python

   scene = eeo.load_landsat(
       path="LC09_L2SP_193028_20260822_20260823_02_T1",
       bands=["red", "nir08"],
       bbox=(11.0, 46.5, 11.2, 46.7),
   )
   ndvi = scene.ndvi(red="red", nir="nir08")

.. important::

   Both return **physical units by default** (``reflectance=True``): ``float32``
   surface reflectance with nodata as ``NaN``, and Kelvin for Landsat thermal
   bands. Pass ``reflectance=False`` to read the product's stored ``uint16``
   digital numbers instead. See `What the values mean`_.

-----

Where the products come from
----------------------------

Sentinel-2
   The `Copernicus Data Space Ecosystem <https://dataspace.copernicus.eu/>`_.
   Download the **Level-2A** product; it arrives as a ``.zip`` containing one
   ``.SAFE`` directory.

Landsat
   `USGS EarthExplorer <https://earthexplorer.usgs.gov/>`_. Order the
   **Collection 2 Level-2** product; it arrives as a ``.tar``.

Both are free and both require an account.

-----

What a path can be
------------------

Either loader accepts the product as it arrived, unpacked or not:

.. code-block:: python

   # the product itself
   eeo.load_sentinel2(path="S2B_MSIL2A_….SAFE", bands=["red"])
   # still zipped, as downloaded
   eeo.load_sentinel2(path="S2B_MSIL2A_….SAFE.zip", bands=["red"])
   # the folder it was unpacked into, or downloaded into still zipped
   eeo.load_sentinel2(path="downloads/", bands=["red"])
   # the manifest itself
   eeo.load_sentinel2(path="S2B_MSIL2A_….SAFE/MTD_MSIL2A.xml", bands=["red"])

   # still tarred, as downloaded
   eeo.load_landsat(path="LC09_L2SP_….tar", bands=["red"])

Reading straight from the archive means you don't have to unpack the
archive yourself, which is worth it for a scene you will read once.
A **compressed** archive is refused rather than read slowly:

.. code-block:: text

   ValidationError: 'LC09_….tar.gz' is a compressed archive, which cannot be
   read in place: it holds no index, so reading one band would decompress every
   byte before it, once per band. Extract it first — `tar -xf LC09_….tar.gz` —
   and pass the 'LC09_….tar' directory.

A folder counts as holding the product whether it was unpacked there or is
still the ``.zip`` or ``.tar`` you downloaded into it — so pointing at the
folder works either way, and an unpacked product beside its own archive wins,
being the cheaper of the two to read.

Pointing at a folder is only unambiguous while it holds **one** product,
though. A folder with several is refused by name rather than loading whichever
sorts first, which would silently analyse the wrong date.

-----

Bands are named, not numbered
-------------------------------

``["red", "nir08"]`` means the same thing on every sensor. Band *numbers* do
not: red is band 4 on Landsat 8 and 9, and band 3 on Landsat 7. Naming a band
is what lets one script run over both.

.. code-block:: python

   # Landsat 9: red is SR_B4, nir08 is SR_B5
   eeo.load_landsat(path="LC09_L2SP_….tar", bands=["red", "nir08"])
   # Landsat 7: red is SR_B3, nir08 is SR_B4
   eeo.load_landsat(path="LE07_L2SP_….tar", bands=["red", "nir08"])

Anything in the first column can be passed to ``bands=``, and so can any native
id on the same row. A dash means the sensor has no such band, and asking for it
fails with a message listing what the product does hold.

.. list-table::
   :header-rows: 1
   :widths: 22 18 30 30

   * - Pass this
     - Sentinel-2
     - Landsat 4, 5, 7
     - Landsat 8, 9
   * - ``coastal``
     - ``B01``
     - —
     - ``SR_B1``
   * - ``blue``
     - ``B02``
     - ``SR_B1``
     - ``SR_B2``
   * - ``green``
     - ``B03``
     - ``SR_B2``
     - ``SR_B3``
   * - ``red``
     - ``B04``
     - ``SR_B3``
     - ``SR_B4``
   * - ``rededge1``
     - ``B05``
     - —
     - —
   * - ``rededge2``
     - ``B06``
     - —
     - —
   * - ``rededge3``
     - ``B07``
     - —
     - —
   * - ``nir``
     - ``B08``
     - —
     - —
   * - ``nir08``
     - ``B8A``
     - ``SR_B4``
     - ``SR_B5``
   * - ``nir09``
     - ``B09``
     - —
     - —
   * - ``swir16``
     - ``B11``
     - ``SR_B5``
     - ``SR_B6``
   * - ``swir22``
     - ``B12``
     - ``SR_B7``
     - ``SR_B7``
   * - ``lwir11``
     - —
     - —
     - ``ST_B10``
   * - ``lwir``
     - —
     - ``ST_B6``
     - —

The quality and ancillary layers are requested the same way:

.. list-table::
   :header-rows: 1
   :widths: 22 18 30 30

   * - Pass this
     - Sentinel-2
     - Landsat 4, 5, 7
     - Landsat 8, 9
   * - ``scl``
     - ``SCL``
     - —
     - —
   * - ``aot``
     - ``AOT``
     - —
     - —
   * - ``wvp``
     - ``WVP``
     - —
     - —
   * - ``tci``
     - ``TCI``
     - —
     - —
   * - ``qa_pixel``
     - —
     - ``QA_PIXEL``
     - ``QA_PIXEL``
   * - ``qa_radsat``
     - —
     - ``QA_RADSAT``
     - ``QA_RADSAT``
   * - ``qa_aerosol``
     - —
     - —
     - ``SR_QA_AEROSOL``
   * - ``atmos_opacity``
     - —
     - ``SR_ATMOS_OPACITY``
     - —
   * - ``cloud_qa``
     - —
     - ``SR_CLOUD_QA``
     - —

Note ``nir`` and ``nir08``: Sentinel-2 carries both, a wide band and a narrow
one, while Landsat's near-infrared is the narrow kind. So ``"nir08"`` is the
name that works on every mission, and ``"nir"`` is Sentinel-2 only.

The native ids work with or without their prefix, so ``"SR_B4"`` and ``"B4"``
both reach the same band — useful when following a formula written in those
terms. See :doc:`band_names` for the full vocabulary.

**There is no default band list.** A full Sentinel-2 Level-2A product holds
several gigabytes of imagery: one 10 m band alone is 10,980 × 10,980 pixels at
two bytes each, about 241 MB, and a Landsat scene is roughly 7,700 × 7,900,
about 120 MB per band. A default of "everything" would turn a two-band NDVI
into a load that contains many unneeded items in memory , so the set to read is always an
explicit choice — and ``bbox`` is what keeps it bounded.

-----

Resolution
----------

Sentinel-2 writes its bands at 10, 20, and 60 m. ``load_sentinel2`` defaults to
the finest resolution among the bands you actually asked for, so a load never
upsamples everything to a resolution only one band was sensed at:

.. code-block:: python

   # both 10 m, so 10 m
   eeo.load_sentinel2(path="S2B_MSIL2A_….SAFE", bands=["red", "nir"])
   # both 20 m, so 20 m
   eeo.load_sentinel2(path="S2B_MSIL2A_….SAFE", bands=["swir16", "swir22"])
   # mixed, so the finest of them: 10 m
   eeo.load_sentinel2(path="S2B_MSIL2A_….SAFE", bands=["red", "swir16"])
   # or say which you want
   eeo.load_sentinel2(
       path="S2B_MSIL2A_….SAFE", bands=["red", "swir16"], resolution=20
   )
   # nearest is used for "scl" whatever this says, since it holds classes
   eeo.load_sentinel2(
       path="S2B_MSIL2A_….SAFE",
       bands=["red", "scl"],
       resolution=10,
       resampling="bilinear",
   )

A band the product does not hold at the chosen resolution is read at the finest
it does hold and warped onto the grid.

``load_landsat`` has **no** ``resolution`` or ``resampling`` argument, because
nothing is ever resampled: every Collection 2 Level-2 band, thermal and quality
included, is delivered on one 30 m grid.

-----

Which levels are read
---------------------

Surface reflectance only:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Mission
     - Read
     - Refused
   * - Sentinel-2
     - Level-2A
     - Level-1C
   * - Landsat
     - ``L2SP``, ``L2SR``
     - ``L1TP``, ``L1GT``, ``L1GS``

The level is read from the metadata, not from
the filename, so renaming a product cannot talk the loader into the wrong one.

-----

.. _what-the-values-mean:

What the values mean
--------------------

**By default (``reflectance=True``), loaders convert digital numbers to physical
units** via :func:`~eeo.to_reflectance`: ``float32`` surface reflectance for
optical bands (with nodata masked to ``NaN`` before arithmetic) and Kelvin for
Landsat thermal bands (``ST_B10`` / ``ST_B6``). Valid negative values from
Sentinel-2 baseline 04.00+ (e.g. dark water where ``0 < DN < 1000``) are kept
as-is rather than clamped to zero. Quality and ancillary bands (``SCL``,
``QA_PIXEL``, ``AOT``, ``WVP``, ``TCI``, etc.) pass through unscaled.

Pass ``reflectance=False`` to read the product's raw stored integers instead
(the values QGIS shows when you open the file):

.. code-block:: python

   scene = eeo.load_sentinel2(path="S2B_MSIL2A_….SAFE", bands=["red", "nir"])
   raw = eeo.load_sentinel2(
       path="S2B_MSIL2A_….SAFE", bands=["red", "nir"], reflectance=False
   )
   refl = raw.to_reflectance()

The underlying per-mission encodings are:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Product
     - Conversion
   * - Sentinel-2 L2A, baseline 04.00 and later
     - ``reflectance = (DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE`` (typically ``DN * 1e-4 - 0.1``)
   * - Sentinel-2 L2A, before baseline 04.00
     - ``reflectance = DN / BOA_QUANTIFICATION_VALUE`` (typically ``DN * 1e-4``)
   * - Landsat C2 L2 surface reflectance
     - ``reflectance = DN * 2.75e-5 - 0.2``
   * - Landsat C2 L2 surface temperature
     - ``kelvin = DN * 0.00341802 + 149.0``

The coefficients for the product in hand travel on ``attrs``, and converted
datasets record ``attrs["radiometry"]`` and per-band ``attrs["units"]``:

.. code-block:: python

   scene.attrs["radiometry"]               # 'reflectance'
   scene.attrs["processing_baseline"]      # '05.XX'
   scene.attrs["band_offsets"]             # {'B04': -1000.0, ...}

.. note::

   Because ``reflectance=True`` produces ``float32`` arrays, exact percentile
   operations (``normalize_percentile``, ``get_percentile_pixel``) read the
   band into memory instead of using the integer streaming histogram in
   :func:`~eeo.core.streaming.valid_percentiles`.

.. warning::

   **An index computed over digital numbers is biased.** A *multiplicative*
   scale cancels in a normalised difference — the same factor appears in the
   numerator and the denominator — so it is easy to assume the offset cancels
   too. It does not: an additive offset survives, and pulls the result toward
   zero.

   Measured on Sentinel-2 farmland in the Po valley, the same NDVI came out at
   **0.438** over raw digital numbers and **0.668** over reflectance — a median
   error of +0.231, and up to 0.593 on individual pixels. That is the
   difference between "sparse vegetation" and "dense canopy".

   Convert before computing an index if the absolute value matters.

Sentinel-2's offset applies to products processed with baseline 04.00 (January
2022) or later; earlier products have none. A time series spanning that date
mixes two encodings 1,000 DN apart, and ``attrs["processing_baseline"]`` is
what tells them apart.

-----

What the result carries
-----------------------

Beyond the pixels, a load records where they came from:

.. code-block:: python

   scene = eeo.load_landsat(path="LC09_L2SP_….tar", bands=["red", "nir08"])

   scene.band_names            # ['red', 'nir08']
   scene.timestamp             # acquisition time, UTC
   scene.attrs["product"]      # 'LC09_L2SP_193028_20260822_20260823_02_T1'
   scene.attrs["mission"]      # 'Landsat 9'
   scene.attrs["level"]        # 'L2SP'

Sentinel-2 additionally records ``tile`` and ``processing_baseline``; Landsat
records ``wrs_path``, ``wrs_row``, and the scaling coefficients above.

.. note::

   **Landsat 7 after 31 May 2003 is missing about 22% of each scene.** The scan
   line corrector failed, leaving wedge-shaped gaps that widen toward the scene
   edges. Those pixels carry the fill value, not a measurement, so they are
   nodata and must be excluded from statistics rather than read as zero
   reflectance. See :doc:`nodata_and_dtype`.

Where the fill value comes from
-------------------------------

Both missions use ``0`` for a pixel holding no measurement, and a load records
it as the dataset's ``nodata`` so every statistic and index excludes it. The
two products state it in different places, which is worth knowing if you ever
read the files directly:

* **Landsat** writes the value into each GeoTIFF's own header, so any reader
  sees it.
* **Sentinel-2** does not. Its JP2s carry no nodata tag at all; ESA states the
  value once in the product manifest, as ``Special_Values / NODATA``. Easy-EO
  reads it from there, so ``load_sentinel2`` reports ``nodata=0`` even though
  the images themselves declare nothing.

That difference is invisible through Easy-EO and very visible outside it: open
a ``.jp2`` in a tool that trusts the file header alone and its fill pixels read
back as reflectance ``-0.1``.

A product that declares no fill value keeps ``nodata=None``, which means every
pixel counts as valid. That is a legitimate state, not an error — but
:func:`~eeo.mask_clouds` cannot run on an integer raster in it, because there
is no value a masked pixel could be set to. Pass ``nodata=`` explicitly there.

How much of the scene is left
-----------------------------

:func:`~eeo.clear_fraction` reports the share of a raster that still holds a
measurement — after masking, the proportion that is neither cloud nor fill:

.. code-block:: python

   scene = eeo.load_landsat(path=path, bands=["red", "nir08", "qa_pixel"])
   scene.mask_clouds().clear_fraction()      # 0.6036

.. warning::

   That number is not cloudiness. It counts **every** absent pixel, and a
   satellite scene on a north-up grid is largely fill in its corners before
   any cloud is masked at all. The scene above is only 63.1% data to begin
   with, so of the 39.6 points it "loses", just 2.7 are cloud.

   Clip to the area you actually care about first, and the number answers the
   question you meant:

   .. code-block:: python

      inside = scene.clip_raster_with_bbox(bbox=aoi)
      inside.clear_fraction()                   # 1.0000 -- no fill here
      inside.mask_clouds().clear_fraction()     # 0.9677 -- cloud only
