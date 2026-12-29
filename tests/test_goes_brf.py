"""Offline tests: synthetic scans only, no network needed."""
import datetime as dt
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import rasterio
from rasterio.warp import transform as warp_points

sys.path.insert(0, str(Path(__file__).parents[1]))
import goes_brf as gb

DAY = dt.date(2024, 7, 4)
NAV = dict(h=35786023.0, a=6378137.0, b=6356752.31414, lon0=-75.0, sat_lon=-75.2,
           x0=-0.101332, dx=5.6e-05, nx=2500, y0=0.128212, dy=-5.6e-05, ny=1500)
# GOES-West, with a wider sector than the real one so that both satellites see the test patches
WEST = {**NAV, "lon0": -137.0, "sat_lon": -137.0, "x0": -0.069972, "nx": 2800}


def write_scan(folder, when, value, dqf=16, aod=0.1, lon=-85.0, nav=NAV):
    """A small scan (40 x 40, centred at `lon` 33N) and its aerosol file."""
    row, col = (int(v) for v in gb.lonlat_to_rowcol(nav, np.array(lon), np.array(33.0)))
    stamp = f"_{nav['sat_lon']}" + when.strftime("_s%Y%j%H%M%S0_e")
    paths = folder / f"BRFC{stamp}.nc", folder / f"AODC{stamp}.nc"
    with h5py.File(paths[0], "w") as f:
        for k, first in (("x", col - 20), ("y", row - 20)):
            f[k] = np.arange(40, dtype="int16")
            f[k].attrs["scale_factor"] = [nav["d" + k]]
            f[k].attrs["add_offset"] = [nav[k + "0"] + nav["d" + k] * first]
        p = f.create_dataset("goes_imager_projection", data=0)
        for name, key in (("perspective_point_height", "h"), ("semi_major_axis", "a"),
                          ("semi_minor_axis", "b"), ("longitude_of_projection_origin", "lon0")):
            p.attrs[name] = [nav[key]]
        f["nominal_satellite_subpoint_lon"] = nav["sat_lon"]
        f["t"] = (when - dt.datetime(2000, 1, 1, 12)).total_seconds()
        f["DQF"] = np.broadcast_to(np.asarray(dqf, "uint8"), (40, 40))
        for b in gb.BANDS:
            f[f"BRF{b}"] = np.full((40, 40), value + b, "uint16")
    with h5py.File(paths[1], "w") as f:
        f["AOD"] = np.full((40, 40), round((aod + 0.05) / 7.706e-05), "uint16")
        f["AOD"].attrs["scale_factor"], f["AOD"].attrs["add_offset"] = [7.706e-05], [-0.05]
    return paths


def select(scans, half=60, max_aod=0.5):
    return gb.daily_noon(DAY, scans, gb.read_nav(scans[0][0]), (0, 40, 0, 40), half, max_aod)


def at(minutes):
    """A time this many minutes from solar noon at 85W."""
    return dt.datetime(2024, 7, 4) + dt.timedelta(minutes=float(gb.noon_minutes(-85.0, DAY)) + minutes)


@pytest.mark.parametrize("day,eot", [("2024-02-11", -14.2), ("2024-07-04", -4.4),
                                     ("2024-11-03", 16.4), ("2024-04-15", 0.0)])
def test_solar_noon(day, eot):
    """Almanac values of the equation of time."""
    assert gb.noon_minutes(-75.0, dt.date.fromisoformat(day)) == pytest.approx(720 + 300 - eot, abs=0.6)


def test_sun_position():
    for day, dec in ((dt.datetime(2024, 6, 20, 12), 23.44), (dt.datetime(2024, 12, 21, 12), -23.44)):
        assert np.degrees(gb.sun_terms(day)[1]) == pytest.approx(dec, abs=0.1)
        az, zen = gb.azimuth_zenith(np.radians(40.0), 0.0, np.radians(dec))
        assert zen == pytest.approx(40 - dec) and az == pytest.approx(180)
    # an hour before noon the sun is east of south
    az, _ = gb.solar_layers(DAY, np.array([-60.0]), np.array([1064.0]), np.array([40.0]))
    assert 90 < az[0] < 180


def test_navigation_matches_proj():
    """Our fixed-grid equations against PROJ's independent geostationary projection."""
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(-120, -66, 2000), rng.uniform(24, 50, 2000)
    crs = "+proj=geos +h=35786023 +lon_0=-75 +sweep=x +a=6378137 +b=6356752.31414 +units=m"
    x, y = (np.array(v) / NAV["h"] for v in warp_points("EPSG:4326", crs, lon, lat))
    fc, fr = (x - NAV["x0"]) / NAV["dx"], (y - NAV["y0"]) / NAV["dy"]
    row, col = gb.lonlat_to_rowcol(NAV, lon, lat)
    ok = row >= 0
    assert ok.mean() > 0.9
    assert np.abs(col - fc)[ok].max() < 0.51 and np.abs(row - fr)[ok].max() < 0.51


def test_navigation_round_trip():
    rows, cols = np.mgrid[200:1400:50, 300:2400:50]
    lon, lat = gb.rowcol_to_lonlat(NAV, rows, cols)
    ok = ~np.isnan(lon)
    r, c = gb.lonlat_to_rowcol(NAV, lon[ok], lat[ok])
    assert np.array_equal(r, rows[ok]) and np.array_equal(c, cols[ok])


def test_far_side_is_not_visible():
    assert gb.lonlat_to_rowcol(NAV, np.array([105.0]), np.array([30.0]))[0][0] == -1


def test_view_angle():
    _, zen = gb.view_angles(NAV, np.array([-75.2, -122.3]), np.array([0.0, 47.6]))
    assert zen[0] == pytest.approx(0, abs=1e-6) and zen[1] == pytest.approx(70.9, abs=0.1)


def test_nearest_to_noon_wins(tmp_path):
    scans = [write_scan(tmp_path, at(m), v) for m, v in ((-40, 1000), (5, 2000), (30, 3000))]
    for order in (scans, scans[::-1]):
        brf, offset = select(order)
        assert (brf[0] == 2001).all() and (brf[4] == 2006).all()
        assert np.abs(offset - 5).max() < 5  # noon moves 4 minutes per degree across the patch


def test_cloudy_noon_falls_back(tmp_path):
    scans = [write_scan(tmp_path, at(0), 9000, dqf=8), write_scan(tmp_path, at(30), 3000)]
    assert (select(scans)[0][0] == 3001).all()


@pytest.mark.parametrize("dqf", [8, 24, 17, 18, 20, 127])
def test_other_flags_rejected(tmp_path, dqf):
    brf, offset = select([write_scan(tmp_path, at(0), 1000, dqf=dqf)])
    assert (brf == gb.FILL).all() and np.isnan(offset).all()


def test_window_and_aerosol_limits(tmp_path):
    late = [write_scan(tmp_path, at(80), 1000)]
    assert (select(late)[0] == gb.FILL).all()
    assert (select(late, half=100)[0][0] == 1001).all()
    hazy = [write_scan(tmp_path, at(0), 1000, aod=0.8)]
    assert (select(hazy)[0] == gb.FILL).all()
    assert (select(hazy, max_aod=1.0)[0][0] == 1001).all()
    assert (select([(hazy[0][0], None)])[0][0] == 1001).all()


def test_medoid():
    n = np.nan
    #            typical  typical  cloud  |  two days: less blue | one day | none
    blue = [[.05, .09, n, n], [.06, .04, .07, n], [.50, n, n, n]]
    stack = np.stack([[np.array([row], "float32")] * 5 for row in blue])
    assert gb.medoid(stack).tolist() == [[1, 1, 1, -1]]


def test_composite_strips():
    rng = np.random.default_rng(0)
    daily = [rng.integers(1, 9000, (5, 300, 7)).astype("uint16") for _ in range(4)]
    daily[2][:, :150] = gb.FILL
    whole = np.stack(daily).astype("float32")
    whole[whole == gb.FILL] = np.nan
    index = gb.composite(daily)
    assert np.array_equal(index, gb.medoid(whole / 1e4)) and not (index[:150] == 2).any()


def test_pick_scans():
    base = dt.datetime(2024, 7, 4, 17, 1, 18)
    keys = [(base + dt.timedelta(minutes=5 * i)).strftime("x_s%Y%j%H%M%S1_e") for i in range(12)]
    minutes = [gb.scan_start(k).minute for k in gb.pick_scans(keys, base, base + dt.timedelta(hours=1), 15)]
    assert minutes == [1, 16, 31, 46]
    # a missing scan falls back to the next one in its slot
    minutes = [gb.scan_start(k).minute for k in gb.pick_scans(keys[1:], base, base + dt.timedelta(hours=1), 15)]
    assert minutes == [6, 16, 31, 46]


def fake_archive(monkeypatch, scans):
    """Serve {satellite: {day: scans}} from local files instead of the network."""
    def find(sat, day, *_):
        pairs = scans.get(sat, {}).get(day, [])
        return list(pairs), {k: 1 for pair in pairs for k in pair}
    monkeypatch.setattr(gb, "find_scans", find)
    monkeypatch.setattr(gb, "fetch", lambda *_: None)


def test_merge():
    """Smaller view angle wins where both have a value; otherwise whichever has one."""
    n = np.nan
    def part(view, value):
        p = np.full((len(gb.LAYERS), 1, 5), np.nan, "float32")
        p[gb.VIEW, 0] = view
        p[0, 0] = np.where(np.isnan(view), n, value)
        return p
    east, west = part([40, 60, 50, n, n], 1), part([60, 40, n, 65, n], 2)
    for parts in ([east, west], [west, east]):
        assert np.array_equal(gb.merge(parts)[0, 0], [1, 2, 1, 2, n], equal_nan=True)


@pytest.mark.parametrize("lon,near,far", [(-101.0, 16, 18), (-112.0, 18, 16)])
def test_two_satellites(tmp_path, monkeypatch, lon, near, far):
    """The nearer satellite is used, and the other one fills in where it is cloudy."""
    when = dt.datetime(2024, 7, 4) + dt.timedelta(minutes=float(gb.noon_minutes(lon, DAY)))
    cloudy_north = np.full((40, 40), 16)
    cloudy_north[:20] = 8
    scans = {}
    for number, nav in ((16, NAV), (18, WEST)):
        files = write_scan(tmp_path, when, number * 100, lon=lon, nav=nav,
                           dqf=cloudy_north if number == near else 16)
        scans[f"goes{number}"] = {DAY: [tuple(p.name for p in files)]}
    fake_archive(monkeypatch, scans)
    out = tmp_path / "out"
    gb.main(f"--bbox {lon - .2} 32.8 {lon + .2} 33.2 --date 2024-07-04 --workers 1 "
            f"--cache {tmp_path.as_posix()} --out {out.as_posix()}".split())
    for name in ("daily_20240704", "aux"):
        with rasterio.open(out / f"goes16-goes18_brf_20240703_{name}.tif") as src:
            d = dict(zip(src.descriptions, src.read()))
        assert (d["satellite"][:8] == far).all() and (d["satellite"][-8:] == near).all()
        assert d["view_zenith"][:8].min() > d["view_zenith"][-8:].max()
    with rasterio.open(out / "goes16-goes18_brf_20240703_brf.tif") as src:
        blue = src.read(1)
    assert np.allclose(blue[:8], far / 100 + 1e-4) and np.allclose(blue[-8:], near / 100 + 1e-4)


def test_end_to_end(tmp_path, monkeypatch):
    scans = {}
    for i in range(8):
        day = dt.date(2024, 7, 3) + dt.timedelta(days=i)
        when = dt.datetime(day.year, day.month, day.day) + dt.timedelta(
            minutes=float(gb.noon_minutes(-85.0, day)))
        if i != 3:  # a day with no scans
            scans[day] = [tuple(p.name for p in write_scan(tmp_path, when, 1000 + 10 * i))]
    fake_archive(monkeypatch, {"goes16": scans})
    out = tmp_path / "out"
    gb.main(f"--bbox -85.2 32.8 -84.8 33.2 --date 2024-07-04 --workers 1 --satellites goes16 "
            f"--cache {tmp_path.as_posix()} --out {out.as_posix()}".split())
    assert len(list(out.glob("*_daily_*.tif"))) == 7
    with rasterio.open(out / "goes16_brf_20240703_brf.tif") as src:
        assert src.count == 5 and src.crs.to_epsg() == 4326 and src.shape == (20, 20)
        assert np.allclose(src.read(1), 0.1041, atol=0.0011)  # a middle day
        assert src.descriptions[2].startswith("BRF3")
    with rasterio.open(out / "goes16_brf_20240703_aux.tif") as src:
        aux = dict(zip(src.descriptions, src.read()))
    assert (aux["clear_days"] == 7).all()
    assert np.allclose(aux["solar_zenith"], 33 - 22.8, atol=0.6)
    assert (np.abs(aux["minutes_from_noon"]) < 2).all()
