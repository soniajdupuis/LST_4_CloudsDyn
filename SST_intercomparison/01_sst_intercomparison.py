"""
SST intercomparison: AVHRR CDR (ESA CCI L3C) vs EUSTACE Arctic LST product.
Both datasets are on the SAME 0.05deg lat/lon grid and share identical lon
values (7200 columns). AVHRR is global (3600 rows), EUSTACE is cropped to
the Arctic (800 rows, lat >= 50N). So no spatial regridding/collocation is
needed - the AVHRR array is simply sliced down to the same latitude band as
EUSTACE (using the lat coordinate values, so the slice is computed once from
the coordinates and cached, not hardcoded), then pixels are compared
directly, index-to-index.

For each year (2013-2020) and each time-of-day (DAY, NIGHT), this script:
  1. Finds the matching pair of files for every date where both exist.
  2. Loads both grids, masks invalid/cloud/land pixels using QC flags.
  3. Computes diff = AVHRR_sst - EUSTACE_lst for pixels valid in BOTH.
  4. Accumulates sum(diff), sum(diff^2), n across ALL valid pixels of ALL
     days in that year/time-of-day (running sums, memory-safe for 8 years).
  5. At the end computes, per year and per day/night:
        Bias  = mean(diff)
        SD    = std(diff)          (population std, ddof=0)
        RMSD  = sqrt(mean(diff^2))

*** CHECK BEFORE RUNNING (see 00_inspect_files.py output) ***
    - EUSTACE_QC_VAR / EUSTACE_QC_GOOD_VALUES  (currently: no QC filter applied,
      only NaN/fill-value pixels are dropped - confirm if EUSTACE has a
      cloud/land quality flag you want applied on top of that)
    - EUSTACE file naming: how DAY vs NIGHT and the date are encoded
    - EUSTACE_UNITS_KELVIN: confirm the LST variable's units
"""

import glob
import os
from datetime import date, timedelta

import numpy as np
import xarray as xr

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------

YEARS = range(2008, 2021)  # 2013..2020 inclusive

AVHRR_ROOT = (
    "/mnt/data7/nfs4/avh_ndvi/sdupuis/dap.ceda.ac.uk/neodc/eocis/data/"
    "global_and_regional/sea_surface_temperature/CDR_v3/AVHRR/L3C/v3.0/AVHRRMTA"
)
EUSTACE_ROOT = "/mnt/data7/nfs4/avh_lst/sdupuis/EUSTACE/All_Arctic"

# --- AVHRR CDR (GHRSST L3C standard names) ---
AVHRR_VAR = "sea_surface_temperature"      # Kelvin
AVHRR_QUALITY_VAR = "quality_level"        # 0=no data .. 5=best
AVHRR_QUALITY_MIN = 4                      # keep quality_level >= 4
AVHRR_LAT = "lat"
AVHRR_LON = "lon"
EUSTACE_LAT = "lat"
# Filename tag distinguishing day vs night acquisitions - CONFIRM the night tag.
AVHRR_DAY_TAG = "_day-"
AVHRR_NIGHT_TAG = "_night-"

# --- EUSTACE Arctic LST product ---
EUSTACE_VAR = "LST"
EUSTACE_FILL_VALUE = 110          # pixels equal to this are missing/invalid
EUSTACE_QC_VAR = None            # <-- set to the flag var name if one exists
EUSTACE_QC_GOOD_VALUES = None    # e.g. {0} if 0 = good; None = no QC filter beyond fill value
EUSTACE_UNITS_KELVIN = True      # set False if LST is in Celsius

OUT_DIR = "/mnt/data7/nfs4/avh_ndvi/sdupuis/SST_intercomparison/results"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# File discovery helpers
# ----------------------------------------------------------------------

def avhrr_file_for_date(d: date, tag: str):
    day_dir = os.path.join(AVHRR_ROOT, f"{d.year}", f"{d.month:02d}", f"{d.day:02d}")
    matches = sorted(glob.glob(os.path.join(day_dir, f"*{tag}*.nc")))
    return matches[0] if matches else None


def eustace_files_for_year(year: int):
    pattern = os.path.join(EUSTACE_ROOT, f"{year}", "AVMEA",
                            "LST_AVMEA_All_Arctic__v.11.0__*.nc")
    return sorted(glob.glob(pattern))


def eustace_file_for_date(year_files, d: date, daynight: str):
    """
    daynight: 'DAY' or 'NIGHT'
    CONFIRM the date encoding in the filename - this assumes YYYYMMDD appears
    somewhere in the name. Adjust if the real convention differs.
    """
    ymd = d.strftime("%Y%m%d")
    for f in year_files:
        base = os.path.basename(f).upper()
        if ymd in base and daynight in base:
            if daynight == "DAY" and "NIGHT" in base:
                continue
            return f
    return None


# ----------------------------------------------------------------------
# Load + mask
# ----------------------------------------------------------------------

_lat_slice_cache = {"slice": None}


def get_avhrr_lat_slice(avhrr_lat, eustace_lat):
    """
    Compute (once, cached) the row-slice into the AVHRR lat axis that matches
    the EUSTACE lat coverage, by matching coordinate values (not fixed
    indices, in case the crop start ever shifts).
    """
    if _lat_slice_cache["slice"] is not None:
        return _lat_slice_cache["slice"]

    idx0 = int(np.argmin(np.abs(avhrr_lat - eustace_lat[0])))
    idx1 = int(np.argmin(np.abs(avhrr_lat - eustace_lat[-1])))
    lo, hi = min(idx0, idx1), max(idx0, idx1)
    sl = slice(lo, hi + 1)

    n = hi - lo + 1
    if n != eustace_lat.shape[0]:
        raise ValueError(
            f"Computed AVHRR lat slice has {n} rows but EUSTACE has "
            f"{eustace_lat.shape[0]} rows - lat coordinates may not line up "
            f"exactly as assumed."
        )
    # sanity check the matched lat values are actually close
    if not np.allclose(avhrr_lat[sl], eustace_lat, atol=1e-3):
        raise ValueError(
            "AVHRR lat slice does not closely match EUSTACE lat values - "
            "check grid alignment before trusting the results."
        )

    _lat_slice_cache["slice"] = sl
    return sl


def load_avhrr(path, lat_slice=None):
    ds = xr.open_dataset(path)
    sst = ds[AVHRR_VAR]
    if "time" in sst.dims:
        sst = sst.isel(time=0)
    q = ds[AVHRR_QUALITY_VAR]
    if "time" in q.dims:
        q = q.isel(time=0)
    valid = (q >= AVHRR_QUALITY_MIN) & np.isfinite(sst)
    out = xr.where(valid, sst, np.nan).values  # already Kelvin
    ds.close()
    if lat_slice is not None:
        out = out[lat_slice, :]
    return out


def load_avhrr_lat(path):
    ds = xr.open_dataset(path)
    lat = ds[AVHRR_LAT].values
    ds.close()
    return lat


def load_eustace_lat(path):
    ds = xr.open_dataset(path)
    lat = ds[EUSTACE_LAT].values if EUSTACE_LAT in ds else ds["lat"].values
    ds.close()
    return lat


def load_eustace(path):
    ds = xr.open_dataset(path)
    var = ds[EUSTACE_VAR]
    if "time" in var.dims:
        var = var.isel(time=0)
    valid = np.isfinite(var) & (var.values != EUSTACE_FILL_VALUE)
    if EUSTACE_QC_VAR is not None and EUSTACE_QC_VAR in ds and EUSTACE_QC_GOOD_VALUES is not None:
        qc = ds[EUSTACE_QC_VAR]
        if "time" in qc.dims:
            qc = qc.isel(time=0)
        good = np.isin(qc.values, list(EUSTACE_QC_GOOD_VALUES))
        valid = valid & good
    data = xr.where(valid, var, np.nan).values
    if not EUSTACE_UNITS_KELVIN:
        data = data + 273.15
    ds.close()
    return data


# ----------------------------------------------------------------------
# Main accumulation loop
# ----------------------------------------------------------------------

def daterange(year):
    d = date(year, 1, 1)
    end = date(year, 12, 31)
    while d <= end:
        yield d
        d += timedelta(days=1)


def run():
    results = []
    lat_slice = None  # computed once from the first matched pair, then reused

    for year in YEARS:
        eustace_files = eustace_files_for_year(year)
        if not eustace_files:
            print(f"[{year}] no EUSTACE files found, skipping year")
            continue

        for daynight, avhrr_tag in [("DAY", AVHRR_DAY_TAG), ("NIGHT", AVHRR_NIGHT_TAG)]:
            n_total = 0
            sum_diff = 0.0
            sum_diff2 = 0.0
            n_days_used = 0

            for d in daterange(year):
                a_path = avhrr_file_for_date(d, avhrr_tag)
                if a_path is None:
                    continue
                e_path = eustace_file_for_date(eustace_files, d, daynight)
                if e_path is None:
                    continue

                try:
                    if lat_slice is None:
                        avhrr_lat = load_avhrr_lat(a_path)
                        eustace_lat = load_eustace_lat(e_path)
                        lat_slice = get_avhrr_lat_slice(avhrr_lat, eustace_lat)
                        print(f"Computed AVHRR lat slice: {lat_slice} "
                              f"(AVHRR rows {avhrr_lat.shape[0]} -> "
                              f"EUSTACE rows {eustace_lat.shape[0]})")

                    a_sst = load_avhrr(a_path, lat_slice=lat_slice)
                    e_lst = load_eustace(e_path)
                except Exception as exc:
                    print(f"  ! failed on {d}: {exc}")
                    continue

                if a_sst.shape != e_lst.shape:
                    print(f"  ! shape mismatch on {d}: AVHRR(sliced) "
                          f"{a_sst.shape} vs EUSTACE {e_lst.shape}, skipping day")
                    continue

                diff = a_sst - e_lst
                valid = np.isfinite(diff)
                nvalid = int(valid.sum())
                if nvalid == 0:
                    continue

                dvals = diff[valid]
                sum_diff += dvals.sum()
                sum_diff2 += np.square(dvals).sum()
                n_total += nvalid
                n_days_used += 1

            if n_total == 0:
                print(f"[{year} {daynight}] no valid collocated pixels found")
                continue

            mean_diff = sum_diff / n_total
            rmsd = np.sqrt(sum_diff2 / n_total)
            variance = sum_diff2 / n_total - mean_diff ** 2
            sd = np.sqrt(max(variance, 0.0))

            print(f"[{year} {daynight}] days_used={n_days_used} n_pixels={n_total} "
                  f"Bias={mean_diff:.4f} K  SD={sd:.4f} K  RMSD={rmsd:.4f} K")

            results.append({
                "year": year, "daynight": daynight,
                "n_days_used": n_days_used, "n_pixels": n_total,
                "bias": mean_diff, "sd": sd, "rmsd": rmsd,
            })

    import csv
    out_csv = os.path.join(OUT_DIR, "sst_intercomparison_summary_metopa.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["year", "daynight", "n_days_used",
                                                "n_pixels", "bias", "sd", "rmsd"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSummary written to {out_csv}")


if __name__ == "__main__":
    run()