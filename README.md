# GOES noon reflectance composites

`goes_brf.py` makes 8-day composites of GOES ABI surface reflectance near local solar noon,
on the same 8-day periods as the VIIRS LAI, as predictors for a machine-learning LAI model.
It needs no login (NOAA's public archive on AWS), and does not depend on the VIIRS LAI code.

## Setup

The existing `viirs_lai` conda environment has everything needed. To make one from scratch:

```powershell
conda create -n viirs_lai -c conda-forge python=3.12 rasterio h5py numpy pytest pytest-xdist matplotlib-base rio-cogeo
```

## Run

```powershell
conda run --no-capture-output -n viirs_lai python goes_brf.py --bbox -125 24 -66 50 --date 2024-07-04
```

| Option | Default | Meaning |
|---|---|---|
| `--res` | 0.02 | output pixel in degrees, 4 x 4 VIIRS pixels of 0.005 |
| `--satellites` | `goes16 goes18` | one or more of `goes16`, `goes18`, `goes19` |
| `--window` | 60 | most minutes from local solar noon |
| `--step` | 15 | minutes between scans; 5 uses every scan and triples the download |
| `--max-aod` | 0.5 | drop hazier pixels; negative skips the aerosol files |
| `--no-daily` | off | write only the 8-day composite |
| `--workers` | 4 | days processed at once |

## Method

For each day, every pixel keeps the clear observation nearest its own solar noon. The composite
then takes the day whose five-band spectrum is closest to the other clear days (the medoid), so
each pixel is one real observation with its own angles. With two clear days, the one with less
blue wins; with one, that day is used, so check `clear_days`.

Only direct clear-sky retrievals are used (`DQF & 31 == 16`). The product also fills cloudy
pixels with values modelled from earlier days (`DQF & 24 == 8`), which are dropped.

### Two satellites

Each satellite gets its own 8-day composite. Each pixel then comes from the satellite with the
smaller view angle, or from the other one if that has no clear observation. The daily images use
the same rule day by day. Values are never averaged between satellites, and the `satellite` layer
records which one was used. GOES-West's CONUS sector ends near 104 W at 40 N and further west in
the south, so there the changeover follows the sector edge rather than the line of equal angles.

The satellites do not agree exactly. Where both see a pixel (test period below), GOES-18 minus
GOES-16 was:

| | Blue (1) | Red (2) | NIR (3) | SWIR (5) | SWIR (6) | NDVI |
|---|---|---|---|---|---|---|
| Whole overlap | -3% | +12% | +1% | +6% | +5% | -0.04 |
| View angles within 3 degrees | -11% | +6% | -3% | 0% | -2% | -0.03 |

No correction is applied. When training, give the model `satellite` and the angles, or fit one
model per satellite.

## Outputs

| File | Bands |
|---|---|
| `*_brf.tif` | reflectance in ABI bands 1, 2, 3, 5, 6 (0.47, 0.64, 0.865, 1.61, 2.25 um) |
| `*_index.tif` | NDVI and NDWI (bands 3 and 5) |
| `*_aux.tif` | solar zenith, view zenith, relative azimuth (0 = sun behind satellite), minutes from noon, satellite, day of year, clear days (of the satellite used) |
| `*_daily_YYYYMMDD.tif` | the five reflectances, solar and view zenith, relative azimuth, minutes from noon, satellite |

## Limits

- CONUS sectors only. The product stops at a 70 degree view angle.
- GOES-16 reflectance runs from August 2021 to April 2025; after that use `--satellites goes19 goes18`.
  GOES-18 starts in May 2022.
- Mountains appear shifted away from the satellite, because the images are not terrain corrected
  here. In the test, the western third matched VIIRS best one pixel (0.02 degrees) to the north.
- There is no snow screening, so check winter composites.

CONUS test, 3-10 July 2024, both satellites: 5.0 GB to download, then about 95 s to process.

## Checks

```powershell
conda run -n viirs_lai python -m pytest -n 4 tests
```

`check_goes.py` compares a composite with its source scans and a VIIRS LAI map on the same grid:

```powershell
conda run --no-capture-output -n viirs_lai python check_goes.py output/goes16-goes18_brf_20240703_brf.tif --lai ../viirs_lai/output/viirs_lai_20240703_snpp_conus002_lai.tif
```
