"""8-day composites of GOES ABI surface reflectance at local solar noon, written as COGs.

Example (CONUS, GOES-16):
    python goes_brf.py --bbox -125 24 -66 50 --date 2024-07-04
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import re
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import rasterio
from rasterio.shutil import copy as rio_copy
from rasterio.transform import Affine, from_origin

NODATA = -9999.0

BANDS = {1: "blue 0.47um", 2: "red 0.64um", 3: "nir 0.865um", 5: "swir 1.61um", 6: "swir 2.25um"}
SATELLITES = ("goes16", "goes18", "goes19")
FILL = 65535
# DQF bits: 1 water, 2 sun too low, 4 view too oblique, 8+16 retrieval path.
# Path 16 is a real clear-sky observation; path 8 is modelled from earlier days (cloudy now).
DQF_BITS, DQF_CLEAR = 0b11111, 16
KEY_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d_e")


# ---------- periods, grid, COGs (same conventions as the VIIRS LAI workflow) ----------
def period_for(date: dt.date) -> tuple[dt.date, dt.date]:
    """8-day period containing date. Periods restart every 1 January."""
    jan1 = dt.date(date.year, 1, 1)
    start = jan1 + dt.timedelta(days=(date - jan1).days // 8 * 8)
    end = min(start + dt.timedelta(days=7), dt.date(date.year, 12, 31))
    return start, end


def make_grid(bbox, res) -> tuple[Affine, int, int]:
    """North-up grid anchored at the box's west/north corner, covering the whole box."""
    w, s, e, n = bbox
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("bbox must be W S E N in degrees, with W < E and S < N "
                         "(split boxes that cross the antimeridian)")
    if res <= 0:
        raise ValueError("res must be positive")
    # the small tolerance stops 3400.0000000001 becoming 3401
    width = max(1, math.ceil((e - w) / res - 1e-6))
    height = max(1, math.ceil((n - s) / res - 1e-6))
    return from_origin(w, n, res, res), width, height


def to_cog(src, dst, dtype):
    rio_copy(src, dst, driver="COG", compress="DEFLATE", predictor="YES", blocksize=512,
             overview_resampling="AVERAGE" if dtype == "float32" else "NEAREST",
             num_threads="ALL_CPUS", bigtiff="IF_SAFER")


# ---------- sun ----------
def sun_terms(when: dt.datetime) -> tuple[float, float]:
    """Equation of time (minutes) and solar declination (radians), Spencer/NOAA series."""
    day = when.timetuple().tm_yday - 1 + (when.hour + when.minute / 60 - 12) / 24
    g = 2 * math.pi * day / (366 if when.year % 4 == 0 else 365)
    eot = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
           - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
           - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    return eot, dec


def noon_minutes(lon, date: dt.date):
    """Local solar noon, in minutes after 00:00 UTC of the local date."""
    eot, _ = sun_terms(dt.datetime(date.year, date.month, date.day, 12))
    return 720 - 4 * lon - eot


def azimuth_zenith(lat, dlon, dec):
    """Azimuth (clockwise from north) and zenith, in degrees, of a direction whose
    sub-point is at latitude `dec` and `dlon` east of the pixel (all in radians)."""
    cosz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(dlon)
    az = np.arctan2(np.sin(dlon) * np.cos(dec),
                    np.cos(lat) * np.sin(dec) - np.sin(lat) * np.cos(dec) * np.cos(dlon))
    return np.degrees(az) % 360, np.degrees(np.arccos(np.clip(cosz, -1, 1)))


# ---------- ABI fixed grid ----------
def read_nav(path) -> dict:
    """Fixed-grid definition, read from a file."""
    with h5py.File(path, "r") as f:
        p = f["goes_imager_projection"].attrs
        def one(v):
            return float(np.ravel(v)[0])
        nav = dict(h=one(p["perspective_point_height"]), a=one(p["semi_major_axis"]),
                   b=one(p["semi_minor_axis"]), lon0=one(p["longitude_of_projection_origin"]),
                   sat_lon=one(f["nominal_satellite_subpoint_lon"][()]))
        for k in "xy":
            d = f[k]
            scale, offset = one(d.attrs["scale_factor"]), one(d.attrs["add_offset"])
            nav[k + "0"], nav["d" + k], nav["n" + k] = offset + scale * float(d[0]), scale, d.shape[0]
    return nav


def lonlat_to_rowcol(nav, lon, lat):
    """Nearest fixed-grid row and column; -1 where the point is off the image or not visible."""
    H, a, b = nav["h"] + nav["a"], nav["a"], nav["b"]
    lam, phi = np.radians(lon - nav["lon0"]), np.arctan((b / a) ** 2 * np.tan(np.radians(lat)))
    rc = b / np.sqrt(1 - (1 - (b / a) ** 2) * np.cos(phi) ** 2)
    sx, sy, sz = H - rc * np.cos(phi) * np.cos(lam), -rc * np.cos(phi) * np.sin(lam), rc * np.sin(phi)
    seen = H * (H - sx) >= sy ** 2 + (a / b) ** 2 * sz ** 2 + (H - sx) ** 2
    x = np.arcsin(-sy / np.sqrt(sx ** 2 + sy ** 2 + sz ** 2))
    y = np.arctan(sz / sx)
    col = np.rint((x - nav["x0"]) / nav["dx"]).astype("int32")
    row = np.rint((y - nav["y0"]) / nav["dy"]).astype("int32")
    ok = seen & (col >= 0) & (col < nav["nx"]) & (row >= 0) & (row < nav["ny"])
    return np.where(ok, row, -1), np.where(ok, col, -1)


def rowcol_to_lonlat(nav, rows, cols):
    """Longitude and latitude of fixed-grid pixel centres; NaN off the Earth."""
    H, a, b = nav["h"] + nav["a"], nav["a"], nav["b"]
    x, y = nav["x0"] + nav["dx"] * cols, nav["y0"] + nav["dy"] * rows
    A = np.sin(x) ** 2 + np.cos(x) ** 2 * (np.cos(y) ** 2 + (a / b) ** 2 * np.sin(y) ** 2)
    B = -2 * H * np.cos(x) * np.cos(y)
    with np.errstate(invalid="ignore"):
        rs = (-B - np.sqrt(B * B - 4 * A * (H * H - a * a))) / (2 * A)
    sx, sy, sz = rs * np.cos(x) * np.cos(y), -rs * np.sin(x), rs * np.cos(x) * np.sin(y)
    lat = np.degrees(np.arctan((a / b) ** 2 * sz / np.hypot(H - sx, sy)))
    return nav["lon0"] - np.degrees(np.arctan(sy / (H - sx))), lat


def view_angles(nav, lon, lat):
    """Azimuth and zenith (degrees) from each pixel to the satellite's actual position."""
    la, dl = np.radians(lat), np.radians(nav["sat_lon"] - lon)
    az, central = azimuth_zenith(la, dl, 0.0)
    c = np.radians(central)
    return az, np.degrees(np.arctan2(np.sin(c), np.cos(c) - nav["a"] / (nav["h"] + nav["a"])))


# ---------- find and download scans ----------
def scan_start(key: str) -> dt.datetime:
    y, j, h, m, s = map(int, KEY_RE.search(key).groups())
    return dt.datetime(y, 1, 1, h, m, s) + dt.timedelta(days=j - 1)


def http_get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def list_hour(satellite, product, hour: dt.datetime) -> dict[str, int]:
    """{key: size} of one product's files in one UTC hour."""
    query = urllib.parse.urlencode({"list-type": 2, "prefix": f"ABI-L2-{product}/{hour:%Y/%j/%H}/"})
    xml = http_get(f"https://noaa-{satellite}.s3.amazonaws.com/?{query}").decode()
    return {k: int(s) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", xml)}


def pick_scans(keys, first, last, step):
    """The first scan in each `step`-minute slot between two times."""
    slots = {}
    for k in sorted(keys, key=scan_start):
        t = scan_start(k)
        if first <= t <= last:
            slots.setdefault((t - dt.datetime(2000, 1, 1)) // dt.timedelta(minutes=step), k)
    return list(slots.values())


def find_scans(satellite, day, bbox, half, step, use_aod):
    """[(reflectance key, aerosol key or None)] and {key: size} for one local day."""
    midnight = dt.datetime(day.year, day.month, day.day)
    first = midnight + dt.timedelta(minutes=noon_minutes(bbox[2], day) - half)
    last = midnight + dt.timedelta(minutes=noon_minutes(bbox[0], day) + half)
    hours, h = [], first.replace(minute=0, second=0, microsecond=0)
    while h <= last:
        hours.append(h)
        h += dt.timedelta(hours=1)
    products = ["BRFC"] + (["AODC"] if use_aod else [])
    with ThreadPoolExecutor(8) as pool:
        found = {p: list(pool.map(lambda x, p=p: list_hour(satellite, p, x), hours)) for p in products}
    sizes = {k: s for lists in found.values() for d in lists for k, s in d.items()}
    brf = [k for d in found["BRFC"] for k in d]
    if not use_aod:
        return [(k, None) for k in pick_scans(brf, first, last, step)], sizes
    aod = {scan_start(k): k for d in found["AODC"] for k in d}
    # only scans that have both products, so a gap in one falls back to the next scan in the slot
    both = [k for k in brf if scan_start(k) in aod]
    return [(k, aod[scan_start(k)]) for k in pick_scans(both, first, last, step)], sizes


def fetch(satellite, sizes: dict[str, int], cache: Path):
    """Download the files that are missing or the wrong size."""
    cache.mkdir(parents=True, exist_ok=True)

    def missing(key):
        p = cache / Path(key).name
        return not p.exists() or p.stat().st_size != sizes[key]

    def get(key):
        data = http_get(f"https://noaa-{satellite}.s3.amazonaws.com/{key}")
        if len(data) != sizes[key]:
            raise OSError(f"incomplete download: {key}")
        path = cache / Path(key).name
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.replace(path)

    todo = [k for k in sizes if missing(k)]
    print(f"{len(sizes) - len(todo)} files cached, {len(todo)} to download "
          f"({sum(sizes[k] for k in todo) / 1e9:.2f} GB)", flush=True)
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(get, todo), 1):
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


# ---------- one day ----------
def daily_noon(day, scans, nav, window, half, max_aod):
    """Per pixel, the clear observation nearest local solar noon.

    `scans` is [(reflectance path, aerosol path or None)]; `window` is (r0, r1, c0, c1).
    Returns reflectance counts (band, row, col) and minutes from solar noon (NaN = none).
    """
    r0, r1, c0, c1 = window
    rows, cols = np.mgrid[r0:r1, c0:c1]
    lon, _ = rowcol_to_lonlat(nav, rows, cols)
    noon = noon_minutes(lon, day)
    midnight = dt.datetime(day.year, day.month, day.day)
    brf = np.full((len(BANDS), *lon.shape), FILL, "uint16")
    offset = np.full(lon.shape, np.nan, "float32")
    for brf_path, aod_path in scans:
        with h5py.File(brf_path, "r") as f:
            # `t` is the scan mid-point in seconds since 2000-01-01 12:00
            t = dt.datetime(2000, 1, 1, 12) + dt.timedelta(seconds=float(f["t"][()]))
            delta = (t - midnight).total_seconds() / 60 - noon
            # candidates: inside the noon window and nearer noon than what we already have
            use = (np.abs(delta) <= half) & ~(np.abs(delta) >= np.abs(offset))
            if not use.any():
                continue
            # read only the columns and rows that can contribute
            rr, cc = np.flatnonzero(use.any(1)), np.flatnonzero(use.any(0))
            sub = np.s_[rr[0]:rr[-1] + 1, cc[0]:cc[-1] + 1]
            src = np.s_[r0 + rr[0]:r0 + rr[-1] + 1, c0 + cc[0]:c0 + cc[-1] + 1]
            ok = use[sub] & (f["DQF"][src] & DQF_BITS == DQF_CLEAR)
            if aod_path is not None:
                with h5py.File(aod_path, "r") as g:
                    d = g["AOD"]
                    raw = d[src]
                    limit = ((max_aod - float(d.attrs["add_offset"][0]))
                             / float(d.attrs["scale_factor"][0]))
                    ok &= (raw != FILL) & (raw <= limit)
            data = np.stack([f[f"BRF{b}"][src] for b in BANDS])
            # 0 is the floor the product clips to, not a real reflectance
            ok &= ((data != FILL) & (data > 0)).all(0)
        for band, values in zip(brf, data):
            band[sub][ok] = values[ok]
        offset[sub][ok] = delta[sub][ok]
    return brf, offset


def _daily_job(args):
    return daily_noon(*args)


# ---------- 8-day composite ----------
def medoid(stack):
    """Index of the day whose spectrum is closest to all other clear days; -1 if none.

    `stack` is (day, band, row, col) reflectance with NaN where missing. The first band is
    blue, which settles ties (always the case with two clear days) in favour of less haze.
    """
    valid = ~np.isnan(stack[:, 0])
    cost = 1e-4 * np.nan_to_num(stack[:, 0])
    for i in range(len(stack)):
        for j in range(i):
            dist = np.nan_to_num(np.sqrt(((stack[i] - stack[j]) ** 2).sum(0)))
            cost[i] += dist
            cost[j] += dist
    cost[~valid] = np.inf
    return np.where(valid.any(0), cost.argmin(0), -1)


def composite(daily):
    """Medoid day index for a list of daily uint16 stacks, in strips to limit memory."""
    shape = daily[0].shape[1:]
    index = np.full(shape, -1, "int8")
    for top in range(0, shape[0], 128):
        part = np.stack([d[:, top:top + 128] for d in daily]).astype("float32")
        part[part == FILL] = np.nan
        index[top:top + 128] = medoid(part / 1e4)
    return index


def solar_layers(day, offset, noon, lat):
    """Solar azimuth and zenith (degrees) at the observation time."""
    # minutes from solar noon is the hour angle, at 4 minutes per degree
    _, dec = sun_terms(dt.datetime(day.year, day.month, day.day)
                       + dt.timedelta(minutes=float(np.nanmedian(noon))))
    return azimuth_zenith(np.radians(lat), np.radians(-offset / 4), dec)


# ---------- output ----------
def write_cog(path, grid, layers, tags, average):
    """Write [(description, 2-D array)] as one float32 COG; NaN becomes nodata."""
    transform, width, height = grid
    with tempfile.TemporaryDirectory(prefix="goes_brf_") as tmp:
        work = Path(tmp) / "work.tif"
        with rasterio.open(work, "w", driver="GTiff", width=width, height=height,
                           count=len(layers), dtype="float32", crs="EPSG:4326",
                           transform=transform, nodata=NODATA, tiled=True, blockxsize=512,
                           blockysize=512, bigtiff="IF_SAFER") as dst:
            dst.update_tags(**tags)
            for i, (name, data) in enumerate(layers, 1):
                dst.write(np.where(np.isnan(data), NODATA, data).astype("float32"), i)
                dst.set_band_description(i, name)
        to_cog(work, path, "float32" if average else "nearest")
    print("wrote", path, flush=True)


# ---------- command line ----------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    p.add_argument("--date", type=dt.date.fromisoformat, required=True, help="YYYY-MM-DD")
    p.add_argument("--res", type=float, default=0.02, help="output pixel size, degrees")
    p.add_argument("--satellite", choices=SATELLITES, default="goes16")
    p.add_argument("--window", type=float, default=60, help="most minutes from solar noon")
    p.add_argument("--step", type=int, default=15, help="minutes between scans; 5 uses them all")
    p.add_argument("--max-aod", type=float, default=0.5,
                   help="drop hazier pixels; a negative value skips the aerosol files")
    p.add_argument("--no-daily", action="store_true", help="write only the 8-day composite")
    p.add_argument("--cache", type=Path, default=Path("data/goes"))
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--workers", type=int, default=4, help="days processed at once")
    p.add_argument("--tag", default="", help="suffix for output names")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    clock = time.perf_counter()
    grid = make_grid(a.bbox, a.res)
    transform, width, height = grid
    start, end = period_for(a.date)
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    use_aod = a.max_aod >= 0
    print(f"{a.satellite}: 8-day period {start} to {end}; grid {width} x {height} at {a.res} deg")

    scans, sizes = {}, {}
    for day in days:
        pairs, found = find_scans(a.satellite, day, a.bbox, a.window, a.step, use_aod)
        print(f"  {day}: {len(pairs)} scans")
        if pairs:
            scans[day] = [tuple(k and a.cache / Path(k).name for k in pair) for pair in pairs]
            sizes.update({k: found[k] for pair in pairs for k in pair if k})
    if not scans:
        raise SystemExit("No scans found for that satellite, box and period")
    fetch(a.satellite, sizes, a.cache)
    print(f"search and download {time.perf_counter() - clock:.0f} s", flush=True)
    clock = time.perf_counter()

    # Where each output pixel sits on the fixed grid. All selection happens on that grid,
    # and values are looked up once at the end, so nothing is averaged or interpolated.
    nav = read_nav(next(iter(scans.values()))[0][0])
    lon = transform.c + transform.a * (np.arange(width) + 0.5)
    lat = transform.f + transform.e * (np.arange(height) + 0.5)
    row, col = lonlat_to_rowcol(nav, *np.meshgrid(lon, lat))
    seen = row >= 0
    if not seen.any():
        raise SystemExit(f"The box is outside the {a.satellite} CONUS sector")
    if not seen.all():
        print(f"WARNING: {1 - seen.mean():.1%} of the box is outside the CONUS sector")
    for path in {p for pairs in scans.values() for p, _ in pairs}:
        if read_nav(path) != nav:
            raise SystemExit(f"{path.name} is on a different fixed grid")
    window = (int(row[seen].min()), int(row[seen].max()) + 1,
              int(col[seen].min()), int(col[seen].max()) + 1)

    def remap(data):
        out = np.full((height, width), np.nan, "float32")
        out[seen] = data[row[seen] - window[0], col[seen] - window[2]]
        return out

    used = list(scans)
    jobs = [(d, scans[d], nav, window, a.window, a.max_aod) for d in used]
    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as pool:
            results = list(pool.map(_daily_job, jobs))
    else:
        results = [_daily_job(j) for j in jobs]
    brf, offsets = [r[0] for r in results], [r[1] for r in results]
    print(f"daily noon selection {time.perf_counter() - clock:.0f} s", flush=True)
    clock = time.perf_counter()

    native_lon, native_lat = rowcol_to_lonlat(nav, *np.mgrid[window[0]:window[1], window[2]:window[3]])
    view_az, view_zen = view_angles(nav, native_lon, native_lat)

    def angles(day, offset):
        sun_az, sun_zen = solar_layers(day, offset, noon_minutes(native_lon, day), native_lat)
        diff = np.abs(sun_az - view_az) % 360
        return sun_zen, np.minimum(diff, 360 - diff)  # 0 = sun behind the satellite

    def reflectance(counts):
        return np.where(counts == FILL, np.nan, counts / 1e4)

    a.out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.satellite}_brf_{start:%Y%m%d}{'_' + a.tag if a.tag else ''}"
    tags = dict(PERIOD_START=str(start), PERIOD_END=str(end), SATELLITE=a.satellite,
                WINDOW_MINUTES=a.window, STEP_MINUTES=a.step, MAX_AOD=a.max_aod if use_aod else "none",
                DAYS=",".join(map(str, used)))
    names = [f"BRF{b} {n}" for b, n in BANDS.items()]

    index = composite(brf)
    best = np.full((len(BANDS), *index.shape), np.nan, "float32")
    aux = {k: np.full(index.shape, np.nan, "float32")
           for k in ("solar_zenith", "relative_azimuth", "minutes_from_noon", "day_of_year")}
    for i, day in enumerate(used):
        sun_zen, rel_az = angles(day, offsets[i])
        pick = index == i
        best[:, pick] = reflectance(brf[i][:, pick])
        for k, v in zip(aux, (sun_zen, rel_az, offsets[i], np.full(pick.shape, day.timetuple().tm_yday))):
            aux[k][pick] = v[pick]
        if not a.no_daily:
            got = ~np.isnan(offsets[i])
            layers = [(n, remap(reflectance(b))) for n, b in zip(names, brf[i])]
            layers += [(k, remap(np.where(got, v, np.nan))) for k, v in
                       (("solar_zenith", sun_zen), ("view_zenith", view_zen),
                        ("relative_azimuth", rel_az), ("minutes_from_noon", offsets[i]))]
            write_cog(a.out / f"{stem}_daily_{day:%Y%m%d}.tif", grid, layers,
                      {**tags, "DAY": str(day), "SOURCE_FILES": ",".join(p.name for p, _ in scans[day])},
                      average=False)
    count = sum((~np.isnan(o)).astype("float32") for o in offsets)
    aux["view_zenith"] = np.where(index >= 0, view_zen, np.nan)
    aux["clear_days"] = count
    red, nir, swir = (best[list(BANDS).index(b)] for b in (2, 3, 5))
    write_cog(a.out / f"{stem}_brf.tif", grid, [(n, remap(b)) for n, b in zip(names, best)], tags, True)
    write_cog(a.out / f"{stem}_index.tif", grid,
              [("NDVI (3-2)/(3+2)", remap((nir - red) / (nir + red))),
               ("NDWI (3-5)/(3+5)", remap((nir - swir) / (nir + swir)))], tags, True)
    write_cog(a.out / f"{stem}_aux.tif", grid, [(k, remap(v)) for k, v in aux.items()], tags, False)
    print(f"composite and output {time.perf_counter() - clock:.0f} s")
    print(f"pixels with a value: {(remap(index) >= 0).mean():.1%} of the box (water is never filled)")


if __name__ == "__main__":
    main()
