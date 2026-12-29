"""8-day composites of GOES ABI surface reflectance at local solar noon, written as COGs.

With two satellites, each pixel comes from the one with the smaller view angle.

Example (CONUS, GOES-16 East and GOES-18 West):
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


# ---------- two satellites ----------
LAYERS = [f"BRF{b} {n}" for b, n in BANDS.items()] + [
    "solar_zenith", "view_zenith", "relative_azimuth", "minutes_from_noon", "satellite"]
VIEW = LAYERS.index("view_zenith")


class Satellite:
    """One satellite's scans, where the output grid falls on its image, and its results."""

    def __init__(self, name, nav, grid):
        transform, width, height = grid
        lon = transform.c + transform.a * (np.arange(width) + 0.5)
        lat = transform.f + transform.e * (np.arange(height) + 0.5)
        self.name, self.nav = name, nav
        self.row, self.col = lonlat_to_rowcol(nav, *np.meshgrid(lon, lat))
        self.seen = self.row >= 0
        self.scans, self.brf, self.offset, self.index = {}, {}, {}, None
        if self.seen.any():
            r, c = self.row[self.seen], self.col[self.seen]
            self.window = (int(r.min()), int(r.max()) + 1, int(c.min()), int(c.max()) + 1)
            columns = self.seen.any(0)
            self.lon_range = float(lon[columns].min()), float(lon[columns].max())
            self.lon, self.lat = rowcol_to_lonlat(
                nav, *np.mgrid[self.window[0]:self.window[1], self.window[2]:self.window[3]])
            self.view_az, self.view_zen = view_angles(nav, self.lon, self.lat)

    def remap(self, data):
        """Look up native-grid values (row, col) for every output pixel."""
        out = np.full(self.seen.shape, np.nan, "float32")
        out[self.seen] = data[self.row[self.seen] - self.window[0],
                              self.col[self.seen] - self.window[2]]
        return out

    def native_layers(self, day):
        """LAYERS for one day on the native grid, NaN where there is no clear observation."""
        offset = self.offset[day]
        sun_az, sun_zen = solar_layers(day, offset, noon_minutes(self.lon, day), self.lat)
        diff = np.abs(sun_az - self.view_az) % 360
        rel_az = np.minimum(diff, 360 - diff)  # 0 = sun behind the satellite
        number = np.full(offset.shape, int(self.name[4:]))
        out = np.stack([*(self.brf[day] / 1e4), sun_zen, self.view_zen, rel_az, offset, number])
        out = out.astype("float32")
        out[:, np.isnan(offset)] = np.nan
        return out

    def daily(self, day):
        return np.stack([self.remap(x) for x in self.native_layers(day)])

    def composite(self):
        """LAYERS of the medoid day, then day of year and number of clear days."""
        days = list(self.brf)
        index = composite([self.brf[d] for d in days])
        out = np.full((len(LAYERS) + 2, *index.shape), np.nan, "float32")
        for i, day in enumerate(days):
            pick = index == i
            out[:len(LAYERS), pick] = self.native_layers(day)[:, pick]
            out[-2, pick] = day.timetuple().tm_yday
        count = sum((~np.isnan(self.offset[d])).astype("float32") for d in days)
        out[-1] = np.where(index >= 0, count, np.nan)
        return np.stack([self.remap(x) for x in out])


def merge(parts):
    """Per pixel, all layers from the satellite with the smallest view angle that has a value.

    Values are never averaged, so each pixel keeps one satellite's spectrum and angles.
    """
    out = parts[0].copy()
    for part in parts[1:]:
        better = ~np.isnan(part[VIEW]) & ~(out[VIEW] <= part[VIEW])
        out[:, better] = part[:, better]
    return out


def prepare(name, days, a, grid):
    """Find and download one satellite's scans. Returns None if it cannot contribute."""
    use_aod = a.max_aod >= 0
    pairs, sizes = {}, {}
    for day in days:
        pairs[day], found = find_scans(name, day, a.bbox, a.window, a.step, use_aod)
        sizes.update({k: found[k] for pair in pairs[day] for k in pair if k})
    first = next((p[0][0] for p in pairs.values() if p), None)
    if first is None:
        print(f"{name}: no scans found")
        return None
    print(f"{name}: reading its grid from one scan; ", end="")
    fetch(name, {first: sizes[first]}, a.cache)
    sat = Satellite(name, read_nav(a.cache / Path(first).name), grid)
    if not sat.seen.any():
        print(f"{name}: the box is outside its CONUS sector")
        return None

    # a satellite that sees only part of the box needs only that part's noon scans
    west, east = sat.lon_range
    for day in days:
        midnight = dt.datetime(day.year, day.month, day.day)
        lo = midnight + dt.timedelta(minutes=noon_minutes(east, day) - a.window - 5)
        hi = midnight + dt.timedelta(minutes=noon_minutes(west, day) + a.window)
        pairs[day] = [p for p in pairs[day] if lo <= scan_start(p[0]) <= hi]
        if pairs[day]:
            sat.scans[day] = [tuple(k and a.cache / Path(k).name for k in p) for p in pairs[day]]
    print(f"{name}: sees {sat.seen.mean():.1%} of the box; scans per day "
          f"{[len(p) for p in pairs.values()]}; ", end="")
    fetch(name, {k: sizes[k] for ps in pairs.values() for p in ps for k in p if k}, a.cache)
    for ps in sat.scans.values():
        for path, _ in ps:
            if read_nav(path) != sat.nav:
                raise SystemExit(f"{path.name} is on a different fixed grid")
    return sat if sat.scans else None


# ---------- command line ----------
def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "S", "E", "N"))
    p.add_argument("--date", type=dt.date.fromisoformat, required=True, help="YYYY-MM-DD")
    p.add_argument("--res", type=float, default=0.02, help="output pixel size, degrees")
    p.add_argument("--satellites", nargs="+", choices=SATELLITES, default=["goes16", "goes18"],
                   help="one or more; pixels come from the one with the smallest view angle")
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
    start, end = period_for(a.date)
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    print(f"8-day period {start} to {end}; grid {grid[1]} x {grid[2]} at {a.res} deg")

    sats = [prepare(name, days, a, grid) for name in dict.fromkeys(a.satellites)]
    sats = [s for s in sats if s is not None]
    if not sats:
        raise SystemExit("No usable scans for those satellites, box and period")
    unseen = 1 - np.any([s.seen for s in sats], axis=0).mean()
    if unseen:
        print(f"WARNING: {unseen:.1%} of the box is outside the CONUS sectors used")
    print(f"search and download {time.perf_counter() - clock:.0f} s", flush=True)
    clock = time.perf_counter()

    # All selection happens on each satellite's own grid, and values are looked up once at
    # the end, so nothing is averaged or interpolated.
    owners = [(s, d) for s in sats for d in s.scans]
    jobs = [(d, s.scans[d], s.nav, s.window, a.window, a.max_aod) for s, d in owners]
    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as pool:
            results = list(pool.map(_daily_job, jobs))
    else:
        results = [_daily_job(j) for j in jobs]
    for (s, d), (brf, offset) in zip(owners, results):
        s.brf[d], s.offset[d] = brf, offset
    print(f"daily noon selection {time.perf_counter() - clock:.0f} s", flush=True)
    clock = time.perf_counter()

    a.out.mkdir(parents=True, exist_ok=True)
    names = "-".join(s.name for s in sats)
    stem = f"{names}_brf_{start:%Y%m%d}{'_' + a.tag if a.tag else ''}"
    used = [d for d in days if any(d in s.scans for s in sats)]
    tags = dict(PERIOD_START=str(start), PERIOD_END=str(end), SATELLITES=names,
                WINDOW_MINUTES=a.window, STEP_MINUTES=a.step,
                MAX_AOD=a.max_aod if a.max_aod >= 0 else "none", DAYS=",".join(map(str, used)))
    if not a.no_daily:
        for day in used:
            have = [s for s in sats if day in s.scans]
            files = {f"SOURCE_FILES_{s.name.upper()}": ",".join(p.name for p, _ in s.scans[day])
                     for s in have}
            write_cog(a.out / f"{stem}_daily_{day:%Y%m%d}.tif", grid,
                      list(zip(LAYERS, merge([s.daily(day) for s in have]))),
                      {**tags, "DAY": str(day), **files}, average=False)

    # Each satellite is composited alone, so the medoid never compares different view angles
    best = merge([s.composite() for s in sats])
    n = len(BANDS)
    red, nir, swir = (best[list(BANDS).index(b)] for b in (2, 3, 5))
    write_cog(a.out / f"{stem}_brf.tif", grid, list(zip(LAYERS[:n], best[:n])), tags, True)
    write_cog(a.out / f"{stem}_index.tif", grid,
              [("NDVI (3-2)/(3+2)", (nir - red) / (nir + red)),
               ("NDWI (3-5)/(3+5)", (nir - swir) / (nir + swir))], tags, True)
    write_cog(a.out / f"{stem}_aux.tif", grid,
              list(zip(LAYERS[n:] + ["day_of_year", "clear_days"], best[n:])), tags, False)
    print(f"composite and output {time.perf_counter() - clock:.0f} s")
    filled = ~np.isnan(best[VIEW])
    print(f"pixels with a value: {filled.mean():.1%} of the box (water is never filled); "
          + ", ".join(f"{s.name} {(best[LAYERS.index('satellite')] == int(s.name[4:])).mean():.1%}"
                      for s in sats))


if __name__ == "__main__":
    main()
