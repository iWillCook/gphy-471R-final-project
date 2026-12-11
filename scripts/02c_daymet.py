"""
02c_daymet.py
Daymet climate predictors at each SNOTEL station: fill leap-yr gap, then cum WY prcp, 7-day prcp, PDD.
add_features() also used by 04d on the gridded Cottonwood data (imported, so keep the __main__ guard).
Out: data/processed/daymet_features.csvd
"""

import pandas as pd
import config as c


def fill_leap_days(df):
    """Add missing days (Daymet drops Dec 31 in leap yrs): temps interpolated, prcp = 0.
    in: df id, date, prcp, tmax, tmin. out: df w/ 1 row per station per day"""
    start, end = c.date_span()
    full = pd.MultiIndex.from_product([df["id"].unique(), pd.date_range(start, end, freq="D")],
                                      names=["id", "date"])
    df = df.set_index(["id", "date"]).reindex(full).reset_index()
    df["prcp"] = df["prcp"].fillna(0)
    df[["tmax", "tmin"]] = df.groupby("id")[["tmax", "tmin"]].transform(lambda s: s.interpolate())
    return df


def add_features(df):
    """Climate predictors. in: daily df id, date, prcp (mm), tmax, tmin (°C), no gaps.
    out: df + wy, cum_prcp, prcp_7d, pdd"""
    df = df.sort_values(["id", "date"], ignore_index=True)
    df["wy"] = df["date"].dt.year + (df["date"].dt.month >= 10)   # Oct-Dec -> next WY

    df["cum_prcp"] = df.groupby(["id", "wy"])["prcp"].cumsum()   # mm since Oct 1
    df["prcp_7d"] = (df.groupby("id")["prcp"].rolling(7, min_periods=7).sum()
                     .reset_index(level=0, drop=True))           # mm, last 7 days incl. today

    # PDD from Dec 1 (°C·days); Oct 1 start = dominated by warm fall days before snowpack
    tmean = (df["tmax"] + df["tmin"]) / 2
    warm = tmean.clip(lower=0).where(df["date"].dt.month.isin([12, 1, 2, 3]), 0)
    df["pdd"] = warm.groupby([df["id"], df["wy"]]).cumsum()
    return df


if __name__ == "__main__":
    c.make_dirs()
    daymet = pd.read_csv(c.daymet_dir / "daymet_stations.csv", parse_dates=["date"])
    n0 = len(daymet)
    elev = daymet.groupby("id")["elev_m"].first()   # Daymet cell elev, for the elev-mismatch check

    daymet = fill_leap_days(daymet[["id", "date", "prcp", "tmax", "tmin"]])
    print(f"Filled {len(daymet) - n0} missing days (leap-yr gap)")
    daymet = add_features(daymet)
    daymet["daymet_elev_m"] = daymet["id"].map(elev)

    num = daymet.select_dtypes("number").columns   # round numbers only (dates can't round)
    daymet[num] = daymet[num].round(2)
    out = c.processed / "daymet_features.csv"
    daymet.to_csv(out, index=False)
    print(f"Saved {len(daymet):,} station-days to {out.name}")
    print(daymet[["cum_prcp", "prcp_7d", "pdd"]].describe().round(1))