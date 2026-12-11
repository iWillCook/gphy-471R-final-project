"""
04d_map_predict.py
Build the 15 predictors for every 30 m px in the Cottonwood map area on each map date; predict depth
(rf_depth + mlr_depth) + depth class (rf_class).
Radar: same steps as 02b (mask, 3x3 linear mean w/ >= 5 valid px, dB, VH/VV, change from mean of fall passes).
Terrain: terrain_cw.tif (02d). Climate: Daymet cells (04c) -> add_features() (02c) -> each px takes nearest cell.
Flagged (not predicted): layover/shadow, wet snow (02e rule but Daymet temp, no SNOTEL off-station), no radar.
Outside cw_area = no data.
Out: data/processed/maps/map_{date}.tif (bands: depth_cm (RF), depth_class, flag, mlr_depth_cm)
     data/processed/maps/map_summary.csv
Flags: 0 predicted, 1 layover/shadow, 2 wet snow, 3 no radar
"""

import importlib
import warnings

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
import config as c

# File names start w/ a number -> importlib
add_features = importlib.import_module("02c_daymet").add_features
daymet_crs = importlib.import_module("04c_map_daymet").daymet_crs

min_pix = 5      # as 02b
min_ref = 2      # as 02b
wet_dvv = -2.0   # radar wet threshold, as 02e (dB)
orbit = "desc"   # track 100 = descending (~06:30 local) -> wet rule uses Tmin
s1_maps = c.s1_dir / "maps"
flag_names = {0: "predicted", 1: "layover_shadow", 2: "wet", 3: "no_radar"}


def load_scene(date):
    """1 mosaicked scene, bad px -> NaN (02b rule). in: date str. out: vv, vh (linear), mask"""
    with rasterio.open(s1_maps / f"s1_{date}.tif") as src:
        vv, vh, mask = src.read().astype("float64")
    bad = (mask != 0) | ~(vv > 0) | ~(vh > 0)   # ~(x > 0) also catches NaN
    vv[bad] = vh[bad] = np.nan
    return vv, vh, mask


def window_mean(a):
    """3x3 NaN-ignoring mean (linear); NaN if < min_pix valid. in: 2-D array. out: same shape"""
    valid = np.isfinite(a)
    total = uniform_filter(np.where(valid, a, 0.0), size=3, mode="constant") * 9
    count = np.rint(uniform_filter(valid.astype(float), size=3, mode="constant") * 9)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    out[count < min_pix] = np.nan
    return out


def db(a):
    """Linear -> dB (NaN stays NaN). in/out: array"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 10 * np.log10(a)


def snow_free_ref(dates):
    """Mean of fall passes (linear, 3x3 first), NaN if < min_ref. in: fall dates. out: ref_vv, ref_vh"""
    scenes = [load_scene(d) for d in dates]
    vvs = np.stack([window_mean(vv) for vv, _, _ in scenes])
    vhs = np.stack([window_mean(vh) for _, vh, _ in scenes])
    few = np.isfinite(vvs).sum(axis=0) < min_ref
    with warnings.catch_warnings():   # all-NaN px warn; they stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        ref_vv, ref_vh = np.nanmean(vvs, axis=0), np.nanmean(vhs, axis=0)
    ref_vv[few] = ref_vh[few] = np.nan
    return ref_vv, ref_vh


def nearest_cell(grid, cells):
    """Nearest Daymet cell centre for every 30 m px. in: grid profile, cells df (x, y in LCC).
    out: 2-D array of row positions in cells (-1 if > 1 km away)"""
    t = grid["transform"]
    cols, rows = np.meshgrid(np.arange(grid["width"]), np.arange(grid["height"]))
    px, py = t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e   # px centres
    lx, ly = Transformer.from_crs(grid["crs"], daymet_crs, always_xy=True).transform(px.ravel(), py.ravel())
    dist, idx = cKDTree(cells[["x", "y"]].values).query(np.column_stack([lx, ly]))
    idx[dist > 1000] = -1
    return idx.reshape(rows.shape)


def on_grid(values, idx):
    """1 value per Daymet cell -> 30 m grid. in: values (cells order), idx. out: 2-D array"""
    out = np.asarray(values, dtype="float64")[np.clip(idx, 0, None)]
    out[idx < 0] = np.nan
    return out


def main():
    c.make_dirs()

    # ---------------- Grid, terrain, area ----------------
    with rasterio.open(c.processed / "terrain_cw.tif") as src:
        grid = src.profile
        terrain = dict(zip(src.descriptions, src.read().astype("float64")))
    shape = (grid["height"], grid["width"])
    area = gpd.read_file(c.study_gpkg, layer="cw_area").to_crs(grid["crs"])
    inside = ~geometry_mask(area.geometry, out_shape=shape, transform=grid["transform"])
    n_in = inside.sum()

    # ---------------- Models ----------------
    reg = joblib.load(c.models_dir / "rf_depth.joblib")
    mlr = joblib.load(c.models_dir / "mlr_depth.joblib")
    cls = joblib.load(c.models_dir / "rf_class.joblib")

    # ---------------- Climate on Daymet cells ----------------
    dm = pd.read_csv(c.daymet_dir / f"daymet_grid_wy{c.map_wy}.csv", parse_dates=["date"])
    cells = dm.drop_duplicates("cell")[["cell", "x", "y"]].reset_index(drop=True)
    clim = add_features(dm.rename(columns={"cell": "id"})[["id", "date", "prcp", "tmax", "tmin"]])
    idx = nearest_cell(grid, cells)

    # ---------------- Snow-free ref ----------------
    scenes = pd.read_csv(s1_maps / "scenes.csv")
    fall = scenes.loc[scenes["period"] == "snow_free", "date"].tolist()
    ref_vv_db, ref_vh_db = (db(r) for r in snow_free_ref(fall))
    print(f"Reference from {len(fall)} fall passes")

    summary = []
    for date in c.map_dates:
        # Radar (02b steps)
        vv, vh, mask = load_scene(date)
        f = {"vv_db": db(window_mean(vv)), "vh_db": db(window_mean(vh))}
        f["ratio_db"] = f["vh_db"] - f["vv_db"]
        f["dvv"] = f["vv_db"] - ref_vv_db
        f["dvh"] = f["vh_db"] - ref_vh_db
        f["dratio"] = f["ratio_db"] - (ref_vh_db - ref_vv_db)
        f |= {k: terrain[k] for k in c.terrain_feats}

        # Climate on this date, in cells order
        day = clim[clim["date"] == pd.Timestamp(date)].set_index("id").reindex(cells["cell"])
        f |= {k: on_grid(day[k], idx) for k in c.climate_feats}
        temp = on_grid(day["tmin" if orbit == "desc" else "tmax"], idx)

        # Flags (later overwrite earlier: layover/shadow wins)
        x = np.column_stack([f[k].ravel() for k in reg["features"]])
        complete = np.isfinite(x).all(axis=1).reshape(shape)
        flag = np.where(complete, 0, 3).astype("float32")                     # 3 no radar
        flag[complete & ((temp > 0) | (f["dvv"] < wet_dvv))] = 2              # 2 wet (NaN temp -> not wet)
        flag[(mask != 0) & np.isfinite(mask)] = 1                             # 1 layover/shadow
        flag[~inside] = np.nan

        # Predict where flag == 0
        ok = (flag == 0).ravel()
        x_ok = pd.DataFrame(x[ok], columns=reg["features"])
        bands = np.full((4, x.shape[0]), np.nan)
        bands[0, ok] = reg["model"].predict(x_ok)
        bands[1, ok] = pd.Categorical(cls["model"].predict(x_ok[cls["features"]]),
                                      categories=cls["labels"]).codes                 # 0/1/2 in label order
        bands[2] = flag.ravel()
        bands[3, ok] = np.clip(mlr["model"].predict(x_ok[mlr["features"]]), 0, None)   # linear can go < 0

        with rasterio.open(c.maps_dir / f"map_{date}.tif", "w",
                           **(grid | {"count": 4, "dtype": "float32", "nodata": np.nan,
                                      "compress": "deflate"})) as dst:
            dst.write(bands.reshape(4, *shape).astype("float32"))
            dst.descriptions = ("depth_cm", "depth_class", "flag", "mlr_depth_cm")

        row = {"date": date, "pixels": int(n_in)}
        row |= {f"pct_{name}": 100 * (flag == code).sum() / n_in for code, name in flag_names.items()}
        row |= {"mean_depth_cm": np.nanmean(bands[0]), "max_depth_cm": np.nanmax(bands[0]),
                "mlr_mean_cm": np.nanmean(bands[3]), "mlr_max_cm": np.nanmax(bands[3])}
        summary.append(row)
        print(f"{date}: {row['pct_predicted']:.0f}% predicted, RF mean {row['mean_depth_cm']:.0f} cm, "
              f"MLR mean {row['mlr_mean_cm']:.0f} cm")

    summary = pd.DataFrame(summary).round(1)
    summary.to_csv(c.maps_dir / "map_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()