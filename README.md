# Snow Depth from Sentinel-1, Terrain, and Machine Learning

GPHY 471R Final Project, William Cook (Fall 2026)

Random forest predicting SNOTEL snow depth from Sentinel-1 radar, terrain, canopy, and Daymet climate (Weber, Provo, Jordan basins, Utah; Dec–Mar, WY2018–2025), validated on unseen stations and used to map 30 m depth over Little and Big Cottonwood Canyons (WY2023).

## Results

| Test (random forest) | RMSE (cm) | R² |
|---|---|---|
| Leave-one-station-out (28 stations, 3,449 obs) | 24.0 | 0.84 |
| Leave-one-year-out | 22.9 | 0.86 |
| Cottonwood stations held out | 34.7 | 0.82 |

- Radar helped at 21/28 stations (median +0.89 cm, Wilcoxon p = 0.005).
- Cumulative precipitation dominates (+49 cm RMSE when shuffled); radar ≈ terrain (~1.4 cm each).
- Linear regression performs similarly (23.4 cm).
- Depth classes (≤ 74 / 74–122 / > 122 cm): accuracy 78%, kappa 0.67.

## Setup

```bash
conda env create -f environment.yml
conda activate final-project-directory
cd scripts      # run all scripts from here
```

Tested on macOS, Python 3.13, GDAL 3.13.3, scikit-learn 1.9.1. Other platforms/versions may shift RF metrics in the 3rd decimal and canopy values by a few %.

**Earthdata login** (01e, 04b): make an account at https://urs.earthdata.nasa.gov, then approve **"Alaska Satellite Facility Data Access"** under Applications → Authorized Apps. Without it, reads fail with 403 or "not recognized as being in a supported file format". First run saves credentials to `~/.netrc` (not in repo).

## Scripts (run in order)

Helpers (imported, not run): `config.py` (paths, dates, predictors), `model_utils.py` (model settings, scoring), `plot_style.py` (figure style).

| Script | Does | Output |
|---|---|---|
| 01a_study_area | Watershed boundaries (USGS WBD) | study_area.gpkg |
| 01b_snotel | SNOTEL depth, SWE, temp | snotel/ |
| 01c_dem | Copernicus GLO-30 DEM | dem.tif * |
| 01d_canopy | NLCD tree canopy 2023 | canopy_2023.tif |
| 01e_sentinel1 | OPERA RTC-S1 chips at stations | chips_wy*.parquet * |
| 01f_daymet | Daymet at stations | daymet_stations.csv |
| 02a_snotel_clean | QC, keep stations w/ ≥ 3 usable winters | snotel_clean.csv |
| 02b_sentinel1 | Mask, 3×3 mean, dB, change from snow-free ref | s1_station.csv |
| 02c_daymet | Cum. precip, 7-day precip, degree-days | daymet_features.csv |
| 02d_terrain | Slope, aspect, TPI, canopy | terrain_stations.csv, terrain_cw.tif |
| 02e_merge | Join, wet-snow filter | model_table.csv |
| 03a_regression | LOSO CV, 4 models; final RF + MLR | cv_*.csv, rf_depth / mlr_depth.joblib |
| 03b_validation | Radar test, leave-one-year-out, Cottonwood hold-out | radar_*, loyo_, cw_holdout_*.csv |
| 03c_importance | Permutation importance | importance_*.csv |
| 03d_classifier | Depth-class classifier | class_*.csv, rf_class.joblib |
| 04a_map_dates | Pick dry map dates | printed |
| 04b_map_scenes | S1 scenes for maps | sentinel1/maps/ * |
| 04c_map_daymet | Daymet grid over Cottonwoods | daymet_grid_wy2023.csv |
| 04d_map_predict | 30 m depth, class, flags | maps/map_*.tif |
| 05a–05i | Figures 1–11 | figures/ |

\* Git-ignored (large). Regenerate: dem.tif ← 01c; canopy zip ← 01d (3.7 GB, ~2 h); chips ← 01e (~2 h); map scenes ← 04b.

All processed data, models, and maps are committed: 03 and most 05 scripts run without downloads. Re-running 04d needs 04b first.

## Methods notes

- Wet snow removed if Tmin > 0 °C (morning pass) / Tmax > 0 °C (evening pass), or VV drop > 2 dB (Lievens et al., 2022).
- WY2017 dropped: too few fall passes for a snow-free reference.
- Climate predictors from Daymet everywhere (train = map source); map grid linearly interpolated between 1 km cells.
- Daymet via single-pixel API (THREDDS server shut down Aug 2025).

## Data

SNOTEL (USDA NRCS, via metloom) · OPERA RTC-S1 (NASA JPL / ASF DAAC, doi:10.5067/SNWG/OPERA_L2_RTC-S1_V1) · Copernicus GLO-30 DEM (ESA, via Planetary Computer) · Daymet V4 R1 (ORNL DAAC, doi:10.3334/ORNLDAAC/2129) · NLCD Tree Canopy 2023 (USFS) · USGS WBD (via pygeohydro)

## AI use

Claude (Anthropic, 2026) assisted in suggesting, testing, and cleaning up code. I typed, ran, and checked all code.