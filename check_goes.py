"""Check a GOES composite against its source scans and a VIIRS LAI map; draw maps.

    python check_goes.py output/goes16-goes18_brf_20240703_brf.tif --lai ../viirs_lai/output/viirs_lai_..._lai.tif

The LAI map must be on the same grid as the composite.
"""
import argparse
import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import transform as warp_points
from rio_cogeo.cogeo import cog_validate

BANDS = (1, 2, 3, 5, 6)


def load(path):
    with rasterio.open(path) as src:
        data = src.read().astype("float32")
        data[data == src.nodata] = np.nan
        return data, src.tags(), src.transform, src.descriptions


def rebuild(files, satellite, cache, tags, day, lon, lat):
    """One satellite's noon values at sample points, straight from the raw files.

    Returns reflectance (band, point), view zenith, and whether the answer is unambiguous.
    """
    n = 2 * np.pi * (day.timetuple().tm_yday - 81) / 364
    eot = 9.87 * np.sin(2 * n) - 7.53 * np.cos(n) - 1.5 * np.sin(n)  # a different, coarser formula
    noon = 720 - 4 * lon - eot
    limit = float(tags["WINDOW_MINUTES"])
    best, second = np.full(len(lon), 1e6), np.full(len(lon), 2e6)
    want = np.full((len(BANDS), len(lon)), np.nan)
    inside = None
    for name in files:
        with h5py.File(cache / name) as f:
            if inside is None:
                p = f["goes_imager_projection"].attrs
                h, a, b, lon0 = (float(p[k][0]) for k in (
                    "perspective_point_height", "semi_major_axis", "semi_minor_axis",
                    "longitude_of_projection_origin"))
                crs = f"+proj=geos +sweep=x +h={h} +lon_0={lon0} +a={a} +b={b} +units=m"
                pos = [np.array(v) / h for v in warp_points("EPSG:4326", crs, lon, lat)]
                fx, fy = [(v - f[k].attrs["add_offset"][0]) / f[k].attrs["scale_factor"][0]
                          for k, v in zip("xy", pos)]
                rows, cols = f["DQF"].shape
                inside = (np.isfinite(fx) & np.isfinite(fy) & (fx > -.5) & (fx < cols - .5)
                          & (fy > -.5) & (fy < rows - .5))
                fx, fy = np.where(inside, fx, 0), np.where(inside, fy, 0)
                edge = (np.abs(fx % 1 - .5) < .02) | (np.abs(fy % 1 - .5) < .02)
                col, row = np.rint(fx).astype(int), np.rint(fy).astype(int)
                # view zenith from 3-D vectors on a sphere
                la, dl = np.radians(lat), np.radians(lon - float(f["nominal_satellite_subpoint_lon"][()]))
                up = np.stack([np.cos(la) * np.cos(dl), np.cos(la) * np.sin(dl), np.sin(la)])
                to_sat = np.array([[(h + a) / a], [0], [0]]) - up
                view = np.degrees(np.arccos((up * to_sat).sum(0) / np.linalg.norm(to_sat, axis=0)))
            q = f["DQF"][()][row, col]
            v = np.stack([f[f"BRF{b}"][()][row, col] for b in BANDS])
            when = dt.datetime(2000, 1, 1, 12) + dt.timedelta(seconds=float(f["t"][()]))
        stamp = name.split("_s")[1][:11]
        with h5py.File(next(cache.glob(f"*AODC*_G{satellite[4:]}_s{stamp}*.nc"))) as g:
            raw = g["AOD"][()][row, col]
            aod = np.where(raw == 65535, np.inf, raw * g["AOD"].attrs["scale_factor"][0]
                           + g["AOD"].attrs["add_offset"][0])
        gap = np.abs((when - dt.datetime.combine(day, dt.time())).total_seconds() / 60 - noon)
        ok = (inside & ((q & 31) == 16) & (aod <= float(tags["MAX_AOD"]))
              & ((v > 0) & (v < 65535)).all(0) & (gap <= limit))
        gap = np.where(ok, gap, 3e6)
        closer = gap < best
        second = np.where(closer, best, np.minimum(second, gap))
        want[:, closer] = v[:, closer] / 1e4
        best = np.minimum(best, gap)
    # near-ties in time or position, where either choice is right
    return want, view, ~(edge & inside) & (second - best >= 2) & (np.abs(best - limit) >= 2)


def check_day(args):
    """Rebuild one merged day at sample points without using goes_brf.py."""
    path, cache, r, c = args
    data, tags, t, _ = load(path)
    lon, lat = t.c + t.a * (c + .5), t.f + t.e * (r + .5)
    day = dt.date.fromisoformat(tags["DAY"])
    want, view = np.full((len(BANDS), len(r)), np.nan), np.full(len(r), np.inf)
    sure = np.ones(len(r), bool)
    for key in sorted(k for k in tags if k.startswith("SOURCE_FILES_")):
        got, angle, clear_cut = rebuild(tags[key].split(","), key[13:].lower(), cache, tags, day, lon, lat)
        sure &= clear_cut & ~(np.abs(angle - view) < .05)
        better = ~np.isnan(got[0]) & (angle < view)
        want[:, better], view[better] = got[:, better], angle[better]
    have = data[:5, r, c]
    match = (np.isclose(have, want, atol=1e-4) | (np.isnan(have) & np.isnan(want))).all(0)
    return day, match[sure].mean(), sure.sum(), (~np.isnan(want[0]) & sure).sum()


def shift_corr(a, b, dy, dx):
    """Correlation of a with b after moving b by (dy, dx) pixels."""
    b = np.roll(b, (dy, dx), (0, 1))[5:-5, 5:-5]
    a = a[5:-5, 5:-5]
    ok = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("brf_tif", type=Path)
    p.add_argument("--lai", type=Path)
    p.add_argument("--cache", type=Path, default=Path("data/goes"))
    p.add_argument("--samples", type=int, default=50_000)
    a = p.parse_args()
    failed = False

    def report(name, ok, detail=""):
        nonlocal failed
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    stem = str(a.brf_tif)[:-len("_brf.tif")]
    brf, tags, t, _ = load(a.brf_tif)
    aux, _, _, names = load(stem + "_aux.tif")
    aux = dict(zip(names, aux))
    ndvi = load(stem + "_index.tif")[0][0]
    daily = sorted(Path(stem).parent.glob(Path(stem).name + "_daily_*.tif"))
    files = [Path(stem + s) for s in ("_brf.tif", "_aux.tif", "_index.tif")] + daily
    report("COGs valid", all(cog_validate(f)[0] for f in files), f"{len(files)} files")

    rng = np.random.default_rng(0)
    seen = np.argwhere(~np.isnan(aux["view_zenith"]))
    pick = seen[rng.integers(0, len(seen), a.samples)]
    with ProcessPoolExecutor(4) as pool:
        for day, rate, n, land in pool.map(check_day, [(f, a.cache, *pick.T) for f in daily]):
            report(f"{day} matches source scans", rate > 0.999 and land > 0,
                   f"{rate:.3%} of {n} points, {land} with a value")

    # the composite must be one of that pixel's daily spectra, and the count must agree
    days = np.stack([load(f)[0][:5][:, pick[:, 0], pick[:, 1]] for f in daily])
    comp = brf[:, pick[:, 0], pick[:, 1]]
    report("composite is one real daily spectrum", bool((days == comp).all(1).any(0).all()))
    # aux counts the chosen satellite's clear days, so count only days that used that satellite
    sat_days = np.stack([load(f)[0][9][pick[:, 0], pick[:, 1]] for f in daily])
    n_clear = (sat_days == aux["satellite"][pick[:, 0], pick[:, 1]]).sum(0)
    report("clear-day count agrees", np.array_equal(n_clear, aux["clear_days"][pick[:, 0], pick[:, 1]]))

    ok = ~np.isnan(brf[0])
    off = np.abs(aux["minutes_from_noon"][ok])
    report("observation times inside the noon window", off.max() <= float(tags["WINDOW_MINUTES"]),
           f"median {np.median(off):.1f}, 95th percentile {np.percentile(off, 95):.1f} min")
    print("      clear days per filled pixel:", dict(zip(*[x.tolist() for x in np.unique(
        aux["clear_days"][ok].astype(int), return_counts=True)])))
    print("      median reflectance:", dict(zip(BANDS, [round(float(np.median(b[ok])), 3) for b in brf])),
          f"NDVI 5/50/95%: {np.nanpercentile(ndvi, [5, 50, 95]).round(2).tolist()}")
    for k in ("solar_zenith", "view_zenith", "relative_azimuth"):
        print(f"      {k}: {np.nanmin(aux[k]):.1f} to {np.nanmax(aux[k]):.1f}")

    # A seam is a systematic step where the scan changes, so test the mean signed step. Pixel to
    # pixel noise is somewhat higher across a change (two separate images); it is only reported.
    # Time from noon changes slightly between GOES pixels, so a zero change means a repeated one.
    for f in daily[::3]:
        d = load(f)[0]
        nir, mins = d[2], d[8]
        step, dt_ = np.diff(nir, axis=1), np.abs(np.diff(mins, axis=1))
        near = (np.abs(mins[:, 1:]) < 9) & (np.abs(mins[:, :-1]) < 9) & (np.diff(d[9], axis=1) == 0)
        change, same = near & (dt_ > 10), near & (dt_ > 0) & (dt_ < 1)
        jump, usual = np.abs(step[change]).mean(), np.abs(step[same]).mean()
        report(f"no seams between scans, {f.stem[-8:]}",
               change.sum() > 500 and abs(step[change].mean()) < 0.002,
               f"mean near-infrared step {step[change].mean():+.4f} at {change.sum()} changes; "
               f"mean size {jump:.4f}, against {usual:.4f} within a scan")

    # Where the satellite changes: a real difference in view direction, so reported, not judged
    change = np.diff(aux["satellite"], axis=1) < 0  # GOES-West to GOES-East, going east
    if change.any():
        print("      share of filled pixels:", {f"goes{int(k)}": round(float((aux["satellite"][ok] == k).mean()), 3)
                                                for k in np.unique(aux["satellite"][ok])})
        print(f"      mean step from west to east satellite at {change.sum()} changes:",
              {b: round(float(np.nanmean(np.diff(x, axis=1)[change])), 4) for b, x in zip(BANDS, brf)})

    if a.lai:
        lai, _, lt, _ = load(a.lai)
        lai = lai[0]
        if lt != t or lai.shape != ndvi.shape:
            raise SystemExit("The LAI map is on a different grid")
        both = ok & ~np.isnan(lai)
        land = ~np.isnan(lai)
        print(f"      VIIRS LAI pixels with a GOES composite: {both.sum() / land.sum():.1%}; "
              f"NDVI-LAI correlation {np.corrcoef(ndvi[both], lai[both])[0, 1]:.3f}")
        print("      median NDVI by LAI:", {f"{lo}-{lo + 1}": round(float(np.median(
            ndvi[both & (lai >= lo) & (lai < lo + 1)])), 2) for lo in range(7)
            if (both & (lai >= lo) & (lai < lo + 1)).any()})
        third = ndvi.shape[1] // 3
        for i, name in enumerate(("west", "centre", "east")):
            s = np.s_[:, i * third:(i + 1) * third]
            # high-pass, so that alignment is judged on local detail and not the wet-dry gradient
            local = [x[s] - np.nanmean(x[s], axis=1, keepdims=True) for x in (ndvi, lai)]
            scores = {(dy, dx): shift_corr(*local, dy, dx) for dy in range(-3, 4) for dx in range(-3, 4)}
            top = max(scores, key=scores.get)
            report(f"aligned with VIIRS, {name}", max(map(abs, top)) <= 1,
                   f"best shift (rows, cols) {top}, r {scores[top]:.3f}; unshifted {scores[0, 0]:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), layout="constrained")
    h, w = ndvi.shape
    ext = (t.c, t.c + w * t.a, t.f + h * t.e, t.f)
    # shortwave infrared, near infrared, red: vegetation looks green
    rgb = np.clip(brf[[3, 2, 1]] / np.array([.45, .5, .3])[:, None, None], 0, 1)
    rgb = np.moveaxis(np.where(np.isnan(rgb), .85, rgb), 0, -1)
    axes[0, 0].imshow(rgb, extent=ext, interpolation="nearest")
    axes[0, 0].set_title("False colour (bands 5, 3, 2)")
    panels = [(axes[0, 1], ndvi, "YlGn", 0, .9, "NDVI"),
              (axes[1, 0], np.where(aux["clear_days"] > 0, aux["clear_days"], np.nan), "Blues", 0, 8,
               "Clear days used (of 8)")]
    if a.lai:
        panels.append((axes[1, 1], lai, "YlGn", 0, 7, "VIIRS LAI, same period"))
    else:
        panels.append((axes[1, 1], aux["minutes_from_noon"], "RdBu", -60, 60, "Minutes from solar noon"))
    for ax, data, cmap, lo, hi, title in panels:
        ax.set_facecolor("0.85")
        fig.colorbar(ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi, extent=ext,
                               interpolation="nearest"), ax=ax, shrink=.8)
        ax.set_title(title)
    for ax in axes.flat:
        ax.set_aspect(1 / np.cos(np.radians((ext[2] + ext[3]) / 2)))
    fig.suptitle(f"{tags['SATELLITES'].upper()} noon composite, {tags['PERIOD_START']} to "
                 f"{tags['PERIOD_END']} (grey: water or no clear observation)")
    png = Path(stem + "_check.png")
    fig.savefig(png, dpi=120)
    print("wrote", png)
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
