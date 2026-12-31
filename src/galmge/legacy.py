"""Images from the DESI Legacy Imaging Surveys (needs internet access)."""
import json
import urllib.parse
import urllib.request
import warnings

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.utils.data import download_file
from astropy.wcs import WCS
from scipy import ndimage as ndi

from . import prep

VIEWER = "https://www.legacysurvey.org/viewer/"
DATA = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/"
# survey name: (viewer layer, data directory)
SURVEYS = {"dr10": ("ls-dr10", "dr10/south"),
           "dr9-south": ("ls-dr9-south", "dr9/south"),
           "dr9-north": ("ls-dr9-north", "dr9/north")}
SCALE, ZP = 0.262, 22.5  # arcsec/pixel, nanomaggies


def _json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def _box(ra, dec, half):
    d = half / 3600
    c = d / max(np.cos(np.radians(dec)), 0.05)
    return f"ralo={ra-c:.5f}&rahi={ra+c:.5f}&declo={dec-d:.5f}&dechi={dec+d:.5f}"


def _viewer_name(name):
    t = _json(f"{VIEWER}namequery/?obj={urllib.parse.quote(name)}")
    if "ra" not in t or "dec" not in t:
        raise ValueError(f"unknown to the Legacy Surveys viewer: {name}")
    return float(t["ra"]), float(t["dec"])


def _sesame_name(name):
    c = SkyCoord.from_name(name)
    return float(c.ra.deg), float(c.dec.deg)


def resolve(target):
    """Name or (ra, dec) in degrees -> (ra, dec)."""
    if isinstance(target, str):
        errors = []
        for find in (_viewer_name, _sesame_name):   # either service may be down
            try:
                return find(target)
            except Exception as e:
                errors.append(f"{type(e).__name__}: {str(e).splitlines()[0]}"
                              if str(e) else type(e).__name__)
        raise RuntimeError(
            f"Could not find coordinates for '{target}'. Check the spelling, or "
            "give them in degrees: fit_galaxy((ra, dec), ...). Details: "
            + " | ".join(errors))
    return float(target[0]), float(target[1])


def mosaic(files, ra, dec, size):
    """Resample brick images onto one North-up grid centred on (ra, dec).

    files  [(image, invvar or None), ...]. Pixels without data (gaps between
    CCDs, saturated cores) become NaN; the survey marks them with invvar = 0.
    """
    n = int(np.ceil(size / SCALE / 2)) * 2 + 1
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [ra, dec], [(n + 1) / 2] * 2
    w.wcs.cdelt = [-SCALE / 3600, SCALE / 3600]
    out = np.full((n, n), np.nan)
    yy, xx = np.mgrid[:n, :n]
    a, d = w.pixel_to_world_values(xx, yy)
    for f, iv in files:
        img, wb = _read(f)
        bx, by = wb.world_to_pixel_values(a, d)
        inside = ((bx > 2) & (by > 2) & (bx < img.shape[1] - 3)
                  & (by < img.shape[0] - 3) & ~np.isfinite(out))
        if not inside.any():
            continue
        bx, by = bx[inside], by[inside]
        x0, y0 = max(int(bx.min()) - 12, 0), max(int(by.min()) - 12, 0)
        cut = np.s_[y0:int(by.max()) + 13, x0:int(bx.max()) + 13]
        img = img[cut]
        bad = ~np.isfinite(img)
        if iv is not None:
            bad |= ~(_read(iv)[0][cut] > 0)
        else:
            bad |= ndi.binary_opening(img == 0, np.ones((5, 5)))
        if bad.all():
            continue
        if bad.any():           # fill, so that gaps do not ripple into data
            k = ndi.distance_transform_edt(bad, return_distances=False,
                                           return_indices=True)
            img = img[tuple(k)]
        pos = [by - y0, bx - x0]
        v = ndi.map_coordinates(img, pos, order=3)
        lost = ndi.map_coordinates(ndi.binary_dilation(bad).astype(float), pos,
                                   order=0) > 0.5
        out[inside] = np.where(lost, np.nan, v)
    return out, w


def _read(path):
    with fits.open(path) as h:
        hdu = next(x for x in h if x.data is not None and x.data.ndim == 2)
        return hdu.data.astype(float), WCS(hdu.header)


def fetch(target, band="i", size=8.0, survey=None):
    """Download a galaxy from one survey. size in arcmin.

    Returns dict(img, wcs, scale, zp, radec, survey, band, stars); img is NaN
    where there is no data. dr10 covers the sky south of about Dec +32 (g, r,
    i, z; i not everywhere), dr9-south the same sky and dr9-north the rest
    (both g, r, z only).
    """
    ra, dec = resolve(target)
    order = [survey] if survey else (["dr10", "dr9-north"] if dec < 32.4
                                     else ["dr9-north", "dr10"])
    problem = ""
    for s in order:
        if s not in SURVEYS:
            raise ValueError(f"survey must be one of {list(SURVEYS)}")
        layer, path = SURVEYS[s]
        try:
            polys = _json(f"{VIEWER}bricks/?{_box(ra, dec, size*30)}"
                          f"&layer={layer}")["polys"]
        except Exception as e:
            problem = str(e)
            continue
        files = []
        for b in polys:
            name = b["name"]
            url = (f"{DATA}{path}/coadd/{name[:3]}/{name}/legacysurvey-{name}-"
                   f"{{}}-{band}.fits.fz")
            try:
                im = download_file(url.format("image"), cache=True, timeout=300)
            except Exception as e:          # a neighbouring brick may not exist
                problem = f"{name}: {e}"
                continue
            try:
                iv = download_file(url.format("invvar"), cache=True, timeout=300)
            except Exception:
                iv = None
            files.append((im, iv))
        if files:
            img, w = mosaic(files, ra, dec, size * 60)
            n = img.shape[0] // 2
            # a saturated nucleus may be missing, but not the whole galaxy
            if np.isfinite(img[n-40:n+41, n-40:n+41]).mean() > 0.4:
                return dict(img=img, wcs=w, scale=SCALE, zp=ZP, survey=s,
                            band=band, radec=(ra, dec),
                            stars=gaia(ra, dec, size*30))
            problem = "no data at the galaxy"
    raise RuntimeError(f"No {band}-band Legacy Survey image for {target} "
                       f"({problem}). Try another band, or give a FITS file.")


def coverage(got):
    """Fraction of the galaxy (and at least the inner 30 arcsec) with data."""
    img = got["img"]
    ok = np.isfinite(img)
    c = ((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = prep.measure_galaxy(np.nan_to_num(img), ok, c)
    r = min(max(0.8 * g["r_max"], 30 / SCALE), 0.9 * c[0])
    # a circle: the ellipse itself is distorted when half the galaxy is missing
    return float(ok[prep.ell_radius(img.shape, c, 1, 0) < r].mean())


def fetch_complete(target, band="i", size=8.0, survey=None):
    """Like fetch(), but switches from DR10 to DR9 when DR10 has a gap.

    DR9 has no i band; z, the nearest band, is used instead. A survey chosen
    by the user is never replaced.
    """
    if survey is not None:
        return fetch(target, band, size, survey)
    try:
        got = fetch(target, band, size)
        cov = coverage(got)
        if got["survey"] != "dr10" or cov > 0.97:
            return got
        why = f"DR10 {band} has no data for {100*(1-cov):.0f}% of the galaxy"
    except RuntimeError as e:
        got, cov, why = None, 0.0, str(e)
    new = "z" if band == "i" else band
    try:
        alt = fetch(target, new, size, "dr9-south")
        if coverage(alt) > cov + 0.01:
            warnings.warn(f"{why}: using DR9 {new} band instead."
                          + (" DR9 has no i band." if band == "i" else ""))
            return alt
    except RuntimeError:
        pass
    if got is None:
        raise RuntimeError(why)
    warnings.warn(f"{why}, and DR9 is not better. The missing part is ignored; "
                  "try another band.")
    return got


def gaia(ra, dec, half):
    """Foreground stars (significant parallax or proper motion), or None."""
    try:
        t = _json(f"{VIEWER}gaia-dr2/1/cat.json?{_box(ra, dec, half)}")
        g = {k: np.array(t[k], float) for k in
             ("gmag", "pmra", "pmdec", "parallax", "pmra_err", "pmdec_err",
              "parallax_err")}
        rd = np.array(t["rd"], float).reshape(-1, 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            sig = np.nanmax([np.abs(g[k]) / g[k + "_err"] for k in
                             ("pmra", "pmdec", "parallax")], axis=0)
        k = np.isfinite(sig) & (sig > 5)
        return np.column_stack([rd[k], g["gmag"][k]])
    except Exception:
        return None
