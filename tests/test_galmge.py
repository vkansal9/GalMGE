import json
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from galmge import fit_galaxy, legacy
from galmge.cli import main
from mocks import make

EXPECT = {"elliptical": "elliptical", "s0": "disc", "barred": "barred",
          "spiral": "spiral", "barred-spiral": "barred-spiral",
          "edge-on": "edge-on", "irregular": "irregular"}


@pytest.fixture(scope="module")
def fits_():
    return {k: fit_galaxy(make(k), scale=1.0, zp=25., verbose=False)
            for k in EXPECT}


@pytest.mark.parametrize("kind", EXPECT)
def test_type_and_quality(fits_, kind):
    r = fits_[kind]
    assert r.model == EXPECT[kind]
    assert r.scores[r.model] < 4


def test_shapes(fits_):
    for k in ("s0", "barred", "spiral", "barred-spiral"):
        d = fits_[k].summary()["disc"]
        assert abs(d["q"] - 0.65) < 0.03
        assert abs(d["pa_image"] - 30) < 2
    assert abs(fits_["barred"].summary()["bar"]["pa_image"] - 80) < 3


def test_pitch(fits_):
    for k, true in (("spiral", 20), ("barred-spiral", 16)):
        p = fits_[k].summary()["pitch_angle"]
        assert p["arms"] == 2 and p["reliable"]
        assert abs(p["pitch_deg"] - true) < 1.5


def test_thin_disc_is_not_masked(fits_):
    e = fits_["edge-on"].engine
    yy, xx = np.indices(e.good.shape)
    t = np.radians(25)
    dx, dy = xx - e.params["x0"], yy - e.params["y0"]
    u, v = dx*np.cos(t) + dy*np.sin(t), -dx*np.sin(t) + dy*np.cos(t)
    k = (np.abs(v) < 5) & (np.abs(u) < 180)
    assert e.good[k].mean() > 0.9
    assert abs((e.params["pa_disc"] - 25 + 90) % 180 - 90) < 1
    assert e.params["q_disc"] < 0.1
    # sech^2(z/5) convolved profile: dispersion about 0.9 x 5 pixels
    assert 3 < e.params["h_disc"] < 6


def test_small_galaxy_next_to_bright_stars():
    r = fit_galaxy(make("small"), scale=1.0, verbose=False)
    q = r.engine.params["q_disc"]
    assert abs(r.summary()["center_xy"][0] - 350) < 1 and abs(q - 0.6) < 0.05


def test_jam_table_conserves_light(fits_):
    r = fits_["s0"]
    surf, sig, q, inc = r.jam_table(sun_mag=4.5)
    # flux back from surface density: mu = sun + 21.572 - 2.5 log10(surf)
    mag = 4.5 + 21.572 - 2.5*np.log10((2*np.pi*q*sig**2*surf).sum())
    h = 45
    true = 25 - 2.5*np.log10(2*np.pi*(150*h*h*0.65 + 900*36))
    assert abs(mag - true) < 0.02 and 0 < inc < 90


def test_large_image_is_binned_without_losing_flux(fits_):
    a = fits_["s0"].summary()["magnitude_in_fit_region"]
    r = fit_galaxy(make("s0"), scale=1.0, zp=25., max_size=300, verbose=False)
    assert abs(r.summary()["magnitude_in_fit_region"] - a) < 0.02
    assert abs(r.summary()["half_light_radius_arcsec"]
               - fits_["s0"].summary()["half_light_radius_arcsec"]) < 2


def _serve(url, files):
    if "invvar" in url:
        raise OSError("no invvar")
    return files[url.split("legacysurvey-")[1][0]]


def _brick(path, img, w):
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(img.astype("f4"),
                                                   w.to_header())]).writeto(path)


def test_download_mosaic_and_cli(tmp_path, monkeypatch):
    """Two overlapping bricks, served locally instead of from the network."""
    ra, dec, n = 150.0, 2.0, 701
    big = make("s0", n=1001) - 100
    files = {}
    for name, c0 in (("a", 0), ("b", 380)):
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval = ["RA---TAN", "DEC--TAN"], [ra, dec]
        w.wcs.cdelt = [-0.262/3600, 0.262/3600]
        w.wcs.crpix = [501 - c0, 501]
        files[name] = tmp_path / f"{name}.fits"
        _brick(files[name], big[:, c0:c0+620], w)

    def fake_json(url):
        if "bricks" in url:
            return {"polys": [{"name": k} for k in files]}
        raise OSError("no gaia")
    monkeypatch.setattr(legacy, "_json", fake_json)
    monkeypatch.setattr(legacy, "download_file",
                        lambda u, **k: _serve(u, files))
    got = legacy.fetch((ra, dec), "i", size=n*0.262/60)
    m = got["img"].shape[0] // 2
    np.testing.assert_allclose(got["img"][m-200:m+201, m-200:m+201],
                               big[300:701, 300:701], atol=0.6)
    r = fit_galaxy((ra, dec), "disc", size=n*0.262/60, verbose=False)
    s = r.summary()
    assert abs(s["disc"]["q"] - 0.65) < 0.03
    # x grows to the West: image angle 30 deg = PA 120 deg East of North
    assert abs(s["disc"]["pa_north"] - 120) < 2
    main([str(files["a"]), "--model", "s0", "--center", "500", "500",
          "--out", str(tmp_path / "x")])
    assert json.load(open(tmp_path / "x_summary.json"))["model"] == "disc"
    for e in ("_gaussians.csv", "_axisymmetric.csv", "_model.fits", "_plot.png"):
        assert (tmp_path / ("x" + e)).exists()


def test_errors():
    with pytest.raises(ValueError):
        fit_galaxy(np.zeros((50, 50)), "banana")
    with pytest.raises(ValueError):
        fit_galaxy(np.zeros((3, 50, 50)))


def test_name_lookup_has_a_backup(monkeypatch):
    def down(*a):
        raise OSError("service down")
    monkeypatch.setattr(legacy, "_json", lambda u: {"ra": 8.5, "dec": -9.7})
    assert legacy.resolve("NGC 151") == (8.5, -9.7)
    monkeypatch.setattr(legacy, "_json", down)
    monkeypatch.setattr(legacy, "_sesame_name", lambda n: (1.0, 2.0))
    assert legacy.resolve("NGC 151") == (1.0, 2.0)
    monkeypatch.setattr(legacy, "_sesame_name", down)
    with pytest.raises(RuntimeError, match="ra, dec"):
        legacy.resolve("NGC 151")


def _wcs(n, ra, dec):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval = ["RA---TAN", "DEC--TAN"], [ra, dec]
    w.wcs.cdelt = [-0.262/3600, 0.262/3600]
    w.wcs.crpix = [n//2 + 1, n//2 + 1]
    return w


def _fake_survey(tmp_path, monkeypatch, dr9_gap=False):
    """DR10 with an empty strip across the galaxy and a blank nucleus."""
    ra, dec, n = 150.0, 2.0, 1001
    img = make("s0", n=n) - 100
    y, x = np.mgrid[:n, :n] - n//2
    gap = (x > 60) & (x < 180) | (np.hypot(x/2, y) < 3)
    w = _wcs(n, ra, dec)
    names = {}
    for sv, hole in (("dr10", gap), ("dr9", gap if dr9_gap else gap & False)):
        _brick(tmp_path / f"{sv}-im.fits", np.where(hole, 0, img), w)
        _brick(tmp_path / f"{sv}-iv.fits", np.where(hole, 0, 1.0), w)
    asked = []

    def json_(url):
        if "bricks" in url:
            return {"polys": [{"name": "a"}]}
        raise OSError("no gaia")

    def get(url, **k):
        sv = "dr10" if "/dr10/" in url else "dr9"
        if sv == "dr9" and url.endswith("-i.fits.fz"):
            raise OSError("DR9 has no i band")
        asked.append(url)
        return tmp_path / f"{sv}-{'iv' if 'invvar' in url else 'im'}.fits"
    monkeypatch.setattr(legacy, "_json", json_)
    monkeypatch.setattr(legacy, "download_file", get)
    return (ra, dec), 701*0.262/60


@pytest.mark.parametrize("band,used", [("i", "z"), ("r", "r")])
def test_gap_in_dr10_switches_to_dr9(tmp_path, monkeypatch, band, used):
    pos, size = _fake_survey(tmp_path, monkeypatch)
    with pytest.warns(UserWarning, match="DR9"):
        got = legacy.fetch_complete(pos, band, size)
    assert got["survey"] == "dr9-south" and got["band"] == used
    assert np.isfinite(got["img"]).all()


def test_gap_everywhere_is_ignored_not_fitted(tmp_path, monkeypatch):
    pos, size = _fake_survey(tmp_path, monkeypatch, dr9_gap=True)
    with pytest.warns(UserWarning, match="not better"):
        r = fit_galaxy(pos, size=size, verbose=False)
    assert r.source == dict(survey="dr10", band="i")
    assert r.model in ("disc", "elliptical")
    x, y = r.summary()["center_xy"]
    assert abs(x - 351) < 1 and abs(y - 351) < 1
    f = fit_galaxy(pos, "disc", size=size, survey="dr10", verbose=False)
    assert abs(f.engine.params["q_disc"] - 0.65) < 0.03


def test_neighbours_on_the_galaxy_are_masked():
    im = make("elliptical", seed=3)
    y, x = np.mgrid[:701, :701] - 350.0
    spots = ((-75, 12, 4, 160), (-55, 32, 4, 90), (20, -120, 9, 200))
    for a, b, s, p in spots:
        im += p*np.exp(-np.hypot((x-a)/1.6, y-b)/s)
    r = fit_galaxy(im, center=(350, 350), scale=1.0, verbose=False)
    e = r.engine
    for a, b, s, p in spots:
        i, j = int(round(e.params["x0"] + a)), int(round(e.params["y0"] + b))
        assert not e.good[j-3:j+4, i-3:i+4].any()
    assert r.model in ("elliptical", "disc") and r.scores[r.model] < 6


def test_exclude_arcsec_uses_plot_axes():
    r = fit_galaxy(make("s0"), "disc", scale=0.5, verbose=False,
                   exclude_arcsec=[(20, -10, 5)])
    e = r.engine
    x, y = int(round(e.params["x0"] + 40)), int(round(e.params["y0"] - 20))
    assert not e.good[y-5:y+6, x-5:x+6].any()
