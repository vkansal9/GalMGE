"""High-level interface: fit_galaxy() and the Result it returns."""
import csv
import json
import os
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import legacy, prep
from .core import Engine

# model
MODELS = {
    "elliptical":     ({"smooth"}, None),
    "disc":           ({"bulge", "disc"}, None),
    "barred":         ({"bulge", "disc", "bar"}, None),
    "spiral":         ({"bulge", "disc"}, "disc"),
    "barred-spiral":  ({"bulge", "disc", "bar"}, "disc"),
    "edge-on":        ({"bulge", "disc"}, None),
    "edge-on+detail": ({"bulge", "disc"}, "sky"),
    "irregular":      ({"smooth"}, "sky"),
}
ALIASES = {"e": "elliptical", "s0": "disc", "lenticular": "disc", "disk": "disc",
           "sb0": "barred", "barred spiral": "barred-spiral", "sb": "barred-spiral",
           "sa": "spiral", "edgeon": "edge-on", "merger": "irregular",
           "irr": "irregular"}


def fit_galaxy(image, model="auto", *, band="i", size=8.0, survey=None, ext=None,
               center=None, radec=None, mask=None, exclude=(),
               exclude_arcsec=(), psf=None,
               psf_fwhm=None, stars=None, sky=None, sky_rms=None, r_max=None,
               scale=None, zp=None, bar_length=None, detail=0.10, ridge=0.03,
               max_size=1600, verbose=True):
    """Fit a Multi-Gaussian Expansion to a galaxy of any type.

    image     galaxy name ("NGC 151") or (ra, dec) to download from the Legacy
              Surveys, a FITS file, or a 2D array
    model     "auto" or one of galmge.MODELS
    center    (x, y) pixel position, or radec=(ra, dec) in degrees
    mask      array or FITS file, non-zero = BAD pixel
    exclude   extra circular masks: (x, y, radius) in pixels
    exclude_arcsec   the same, as read from the axes of the plot: (x, y, radius)
              in arcsec from the galaxy centre
    survey    "dr10", "dr9-south" or "dr9-north"; by default DR10, with an
              automatic switch to DR9 if DR10 has a gap in the galaxy
    psf       sigma in pixels or [(weight, sigma), ...]; psf_fwhm in arcsec
    stars     [(x, y), ...] stars to use for the PSF
    sky, sky_rms   per pixel; measured when not given
    r_max     fit radius in pixels
    scale, zp      arcsec per pixel and magnitude zero point
    bar_length     bar half-length in pixels, when known
    detail    spacing of the free Gaussians / radius; ridge: see add_free
    max_size  larger galaxies (fit diameter, pixels) are binned
    """
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)
    model = ALIASES.get(str(model).lower(), str(model).lower())
    if model != "auto" and model not in MODELS:
        raise ValueError(f"model must be 'auto' or one of {list(MODELS)}")
    name, wcs, gaia, source = "galaxy", None, None, None

    # load
    download = isinstance(image, (tuple, list)) and len(image) == 2 or (
        isinstance(image, str) and not os.path.exists(image)
        and ".fit" not in image.lower())
    if download:
        name = image if isinstance(image, str) else "%.4f_%.4f" % tuple(image)
        while True:
            log(f"Downloading {name}, {band} band, {size:g} arcmin ...")
            got = legacy.fetch_complete(image, band, size, survey)
            img, wcs, gaia = got["img"], got["wcs"], got["stars"]
            scale, zp = got["scale"], got["zp"] if zp is None else zp
            c = ((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2)
            if size >= 30 or not prep.measure_galaxy(
                    np.nan_to_num(img), np.isfinite(img), c, sky)["fills"]:
                break
            size *= 2
        center = center or c
        source = dict(survey=got["survey"], band=got["band"])
        log(f"Using {source['survey']}, {source['band']} band")
    elif isinstance(image, (str, os.PathLike)):
        name = os.path.basename(str(image)).split(".fit")[0]
        with fits.open(image) as h:
            hdu = h[ext] if ext is not None else next(
                x for x in h if x.data is not None and np.ndim(x.data) == 2)
            img = np.array(hdu.data, float)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    wcs = WCS(hdu.header).celestial
                wcs = wcs if wcs.has_celestial else None
            except Exception:
                wcs = None
    else:
        img = np.array(image, float)
    if img.ndim != 2:
        raise ValueError("the image must be two-dimensional")
    if scale is None:
        if wcs is not None:
            scale = 3600 * float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))))
        else:
            scale = 1.0
            warnings.warn("No pixel scale known: sizes are in pixels. Pass scale=...")
    good = np.isfinite(img)
    flat = prep.ndi.binary_opening(np.nan_to_num(img) == 0, np.ones((5, 5)))
    good &= ~prep.ndi.binary_dilation(flat, iterations=2)
    if mask is not None:
        m = fits.getdata(mask) if isinstance(mask, (str, os.PathLike)) else mask
        if np.shape(m) != img.shape:
            raise ValueError("mask and image have different shapes")
        good &= ~np.asarray(m).astype(bool)
    yy, xx = np.indices(img.shape)
    for x, y, r in exclude:
        good &= np.hypot(xx - x, yy - y) > r
    if radec is not None:
        if wcs is None:
            raise ValueError("radec needs an image with sky coordinates")
        center = tuple(float(v) for v in wcs.world_to_pixel_values(*radec))
    if gaia is not None and len(gaia):          # foreground stars
        gx, gy = wcs.world_to_pixel_values(gaia[:, 0], gaia[:, 1])
        for x, y, g in zip(gx, gy, gaia[:, 2]):
            if np.hypot(x - center[0], y - center[1]) * scale > 3:
                rr = max(1.5, 2.0 * 10**(0.13 * (19 - g))) / scale
                good &= np.hypot(xx - x, yy - y) > rr

    # galaxy, sky, PSF, masks
    img0 = np.where(np.isfinite(img), img, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = prep.measure_galaxy(img0, good, center, sky)
    if center is None:
        center = g["center"]
    for x, y, r in exclude_arcsec:
        good &= np.hypot(xx - g["center"][0] - x/scale,
                         yy - g["center"][1] - y/scale) > r/scale
    # neighbours can be mistaken for part of the galaxy: mask and measure again
    clean = good & ~prep.source_mask(img0, good, {**g, "r_max": 0.6*g["r_max"]})
    g = prep.measure_galaxy(img0, clean, center, sky)
    if sky_rms is not None:
        g["sky_rms"] = float(sky_rms)
    if r_max is not None:
        g["r_max"] = float(r_max)
    psf_info = "given"
    if psf_fwhm is not None and psf is None:
        psf = psf_fwhm / scale / 2.3548
    if psf is None:
        psf, info = prep.psf_from_stars(img0, np.isfinite(img), g, stars)
        if psf is None:
            warnings.warn(f"PSF: {info}. Fitting without PSF correction; the "
                          "centre will look too smooth. Pass psf_fwhm=...")
            psf, psf_info = 0.01, "none"
        else:
            psf_info = (f"{info['n_stars']} stars, FWHM "
                        f"{info['fwhm_pix']*scale:.2f} arcsec")
    good &= ~prep.source_mask(img0, good, g)
    data = np.where(good, img0 - g["sky"], 0)
    slope = prep.photon_slope(np.where(good, img0, 0), good, g["sky"], g["sky_rms"])
    # keep only the region that matters, and bin very large galaxies
    R, (cx, cy) = g["r_max"], g["center"]
    h = int(R + 10)
    x0, y0 = max(int(cx) - h, 0), max(int(cy) - h, 0)
    cut = np.s_[y0:int(cy)+h+1, x0:int(cx)+h+1]
    data, good, rms = data[cut], good[cut], g["sky_rms"]
    b = max(1, int(np.ceil(2 * R / max_size)))
    if b > 1:
        ny, nx = data.shape[0]//b, data.shape[1]//b
        block = lambda a: a[:ny*b, :nx*b].reshape(ny, b, nx, b).sum((1, 3))
        n = block(good.astype(float))
        data = block(data) * b*b / np.maximum(n, 1)
        good, rms, slope = n > 0.5*b*b, rms * b, slope
        psf = psf / b if np.isscalar(psf) else [(a, s/b) for a, s in psf]
        log(f"Large galaxy: binned {b} x {b}")
    to_full = lambda x, y: (x0 + (x + 0.5)*b - 0.5, y0 + (y + 0.5)*b - 0.5)
    cen = ((cx - x0 + 0.5)/b - 0.5, (cy - y0 + 0.5)/b - 0.5)
    log(f"Size {R*scale:.1f} arcsec, axis ratio {g['q']:.2f}, sky {g['sky']:.4g} "
        f"+- {g['sky_rms']:.3g}; PSF: {psf_info}")
    if R * scale > 0 and not np.isscalar(psf):
        w = np.sqrt(sum(a*s*s for a, s in psf))
        if R / b < 12 * w:
            warnings.warn("The galaxy is barely larger than the PSF: only its "
                          "overall shape can be trusted.")

    # models
    base = dict(img=data, sky_rms=rms, psf=psf, mask=good, center=cen,
                r_max=R/b, q0=g["q"], pa0=g["pa"], slope=slope)
    cap = None if bar_length is None else 0.75 * bar_length / b
    done, scores, bar = {}, {}, None

    def run(kind, **kw):
        parts, plane = MODELS[kind]
        twin = next((e for k, e in done.items() if MODELS[k][0] == parts
                     and k.startswith("edge") == kind.startswith("edge")), None)
        e = Engine(**{**base, **kw}, parts=parts,
                   bulge_max=0.5 if kind.startswith("edge") else 0.15,
                   thick=kind.startswith("edge"))
        if twin is not None:
            e.params, e.n_knots = dict(twin.params), getattr(twin, "n_knots", 5)
            e._fine = twin._fine
        else:
            start = None
            if "bar" in parts and "disc" in done:
                start = done["disc"].params
            e.fit(start)
        if plane == "disc":
            e.fit_between_arms()
            e._fine = None
        if plane:
            e.add_free(detail, ridge, plane)
        done[kind], scores[kind] = e, e.holdout_error()
        log(f"  {kind:15s} error on hidden pixels "
            f"{'<0.5' if scores[kind] < 0.5 else '%.1f' % scores[kind]:>5}%   "
            f"{len(e.table)} Gaussians")
        return e

    def bar_options():
        s = done["disc"].bar_signal()
        length = s["length"]
        if cap is not None:
            return s, dict(bar_max=cap)
        if s["strength"] > 0.05:
            return s, dict(bar_max=0.75 * length, bar_pa=s["pa"])
        return s, {}

    if model != "auto":
        if "bar" in MODELS[model][0]:
            run("disc")
            bar, opt = bar_options()
            run(model, **opt)
        else:
            run(model)
        chosen = model
    else:
        run("elliptical")
        disc = run("disc")
        flat = min(disc.params["q_disc"], g["q"] * 1.1) < 0.30
        smooth = ["disc", "elliptical"]
        if flat:
            run("edge-on")
            smooth = ["edge-on", "elliptical"]
        else:
            bar, opt = bar_options()
            if bar["strength"] > 0.05 or cap is not None:
                run("barred", **opt)
                # a large, round "bar" is a twisted elliptical, not a bar
                b_ = done["barred"]
                if (b_.params["q_bar"] < 0.7 and b_.fractions.get("bar", 0) < 0.5
                        and b_.params["s_bar"] < 0.6*b_.half_light_radius()):
                    smooth.append("barred")
        # simplest first; a richer model must be clearly better
        chosen = smooth[0]
        for k in smooth[1:]:
            if scores[k] < 0.85 * scores[chosen] - 0.3:
                chosen = k
        if scores[chosen] > 6:
            asym = asymmetry(disc, rms)
            if flat:
                rich = "edge-on+detail"
            elif asym > 0.35:
                rich = "irregular"
            elif "barred" in smooth and scores["barred"] < 0.95*scores["disc"]:
                rich = "barred-spiral"
            else:
                rich = "spiral"
            opt_ = opt if rich == "barred-spiral" else {}
            run(rich, **opt_)
            if scores[rich] < 0.75 * scores[chosen]:
                chosen = rich
        log(f"Chosen model: {chosen}")
    res = Result(name, chosen, done, scores, bar, scale, b, zp, wcs, to_full,
                  g, psf, psf_info, base)
    res.source = source
    return res


def asymmetry(e, rms):
    """Rotational (180 deg) asymmetry, noise-corrected, on 3-pixel smoothing."""
    p, im = e.params, prep.ndi.gaussian_filter(np.where(e.good, e.img, e.model), 3)
    yy, xx = np.indices(im.shape)
    rot = prep.ndi.map_coordinates(im, [2*p["y0"] - yy, 2*p["x0"] - xx], order=1,
                                   cval=np.nan)
    k = e.used & np.isfinite(rot) & (e.smooth > 2 * rms)
    if k.sum() < 50:
        return 0.0
    noise = rms / (2*np.sqrt(np.pi)*3) * np.sqrt(2) * 0.8 * k.sum()
    return float(max(np.abs(im - rot)[k].sum() - noise, 0) / np.abs(im)[k].sum())


class Result:
    """Outcome of fit_galaxy()."""

    def __init__(self, name, model, fits_, scores, bar, scale, binning, zp, wcs,
                 to_full, galaxy, psf, psf_info, base):
        self.name, self.model, self.engines = name, model, fits_
        self.scores, self.bar, self.zp, self.wcs = scores, bar, zp, wcs
        self.engine = fits_[model]
        self.scale_known = scale != 1.0
        self.scale = scale * binning            # arcsec per fitted pixel
        self._to_full, self.galaxy, self._base = to_full, galaxy, base
        self.psf, self.psf_info = psf, psf_info
        self._axi = None
        self.source = None

    # helpers
    def pa_north(self, angle):
        """Image angle -> degrees East of North (None without coordinates)."""
        if self.wcs is None:
            return None
        x, y = self._to_full(self.engine.params["x0"], self.engine.params["y0"])
        t = np.radians(angle)
        c = self.wcs.pixel_to_world([x, x + 20*np.cos(t)], [y, y + 20*np.sin(t)])
        return float(c[0].position_angle(c[1]).deg % 180)

    def _mag(self, flux):
        return None if self.zp is None or flux <= 0 else \
            float(self.zp - 2.5*np.log10(flux))

    def table(self, engine=None):
        """One dict per Gaussian; sigma in arcsec, flux in image units."""
        out = []
        for c in (engine or self.engine).table:
            x, y = self._to_full(c["x0"], c["y0"])
            mu = self._mag(c["peak"] / self.scale**2)
            out.append(dict(group=c["group"], flux=c["flux"],
                            peak_mag_arcsec2=mu, sigma_arcsec=c["sigma_pix"]*self.scale,
                            q=c["q"], pa_image=c["pa_image"],
                            pa_north=self.pa_north(c["pa_image"]), x=x, y=y))
        return out

    def summary(self):
        e, p = self.engine, self.engine.params
        x, y = self._to_full(p["x0"], p["y0"])
        a, b = self.scores.get("disc", 99), self.scores.get("elliptical", 99)
        s = dict(name=self.name, image=self.source, model=self.model,
                 elliptical_or_disc_ambiguous=bool(
                     self.model in ("disc", "elliptical") and abs(a - b) < 1),
                 error_percent={k: round(v, 2) for k, v in self.scores.items()},
                 center_xy=[round(x, 2), round(y, 2)],
                 half_light_radius_arcsec=round(
                     e.half_light_radius() * self.scale, 2),
                 fit_radius_arcsec=round(e.r_max * self.scale, 2),
                 magnitude_in_fit_region=self._mag(e.model[e.used].sum()),
                 light_fractions={k: round(v, 4) for k, v in e.fractions.items()},
                 n_gaussians=len(e.table), sky=self.galaxy["sky"],
                 sky_rms=self.galaxy["sky_rms"], psf=self.psf_info)
        if "q_disc" in p:
            s["disc"] = dict(q=p["q_disc"], pa_image=p["pa_disc"] % 180,
                             pa_north=self.pa_north(p["pa_disc"]),
                             thin_disc_inclination=float(
                                 np.degrees(np.arccos(p["q_disc"]))))
            if e.thick:
                s["disc"]["height_sigma_arcsec"] = p["h_disc"] * self.scale
        else:
            n = e.n_knots
            s["shape_centre_to_edge"] = dict(
                q=[round(p[f"q{i}"], 3) for i in range(n)],
                pa_image=[round(p[f"pa{i}"] % 180, 1) for i in range(n)])
        if "s_bar" in p:
            s["bar"] = dict(q=p["q_bar"], pa_image=p["pa_bar"] % 180,
                            pa_north=self.pa_north(p["pa_bar"]),
                            largest_sigma_arcsec=p["s_bar"] * self.scale,
                            size_at_limit=bool(p["s_bar"] > 0.97 * e.bar_max))
        if self.bar and "s_bar" in p:
            s["bar_signal"] = dict(strength=round(self.bar["strength"], 3),
                                   half_length_arcsec=self.bar["length"]*self.scale)
        pitch = self.pitch()
        if pitch:
            s["pitch_angle"] = pitch
        return s

    def pitch(self):
        """Dominant log-spiral in several radial ranges, with a verdict."""
        e = self.engine
        if MODELS[self.model][1] != "disc":
            return None
        R, vals, amps = e.half_light_radius(), [], []
        for a, b in ((.6, 2.6), (.75, 2.2), (.6, 1.8), (1.0, 2.7)):
            sp = e.spiral_spectrum(a*R, b*R)
            vals.append(sp)
            amps.append([sp[m][1] for m in sp])
        m = list(vals[0])[int(np.argmax(np.mean(amps, 0)))]
        v = np.array([s[m][0] for s in vals])
        amp = float(np.mean([s[m][1] for s in vals]))
        stable = bool(np.ptp(v) < 0.35 * abs(np.median(v)) and amp > 0.25)
        return dict(arms=int(m), pitch_deg=float(abs(np.median(v))),
                    range_deg=[float(np.abs(v).min()), float(np.abs(v).max())]
                    if np.all(v > 0) or np.all(v < 0) else [float(v.min()), float(v.max())],
                    amplitude=amp, reliable=stable)

    # dynamics
    def axisymmetric(self):
        """Bulge + disc fit with one PA and centre (input for JAM and others)."""
        if self._axi is None:
            parts, wide = {"bulge", "disc"}, dict(
                bulge_max=0.5, thick=self.model.startswith("edge"))
            self._axi = Engine(**self._base, parts=parts, **wide).fit()
        return self._axi

    def jam_table(self, sun_mag, extinction=0.0):
        """(surf [Lsun/pc^2], sigma [arcsec], q, minimum inclination [deg])."""
        if self.zp is None:
            raise ValueError("jam_table needs the zero point: fit_galaxy(..., zp=)")
        t = self.axisymmetric().table
        pk, s, q = (np.array([c[k] for c in t]) for k in ("peak", "sigma_pix", "q"))
        mu = self.zp - 2.5*np.log10(pk / self.scale**2) - extinction
        return (10**(0.4*(sun_mag - mu + 21.572)), s * self.scale, q,
                float(np.degrees(np.arccos(q.min()))))

    # output
    def plot(self, path=None):
        import matplotlib.pyplot as plt
        e = self.engine
        s = max(e.sky_rms, 1e-4 * np.percentile(e.smooth[e.used], 99.9))
        st = lambda a: np.arcsinh(a / s / 2)
        ny, nx = e.img.shape
        p, k = e.params, self.scale
        ext = [(-0.5-p["x0"])*k, (nx-0.5-p["x0"])*k, (-0.5-p["y0"])*k, (ny-0.5-p["y0"])*k]
        kw = dict(origin="lower", extent=ext, cmap="magma", vmin=0,
                  vmax=st(np.percentile(e.smooth[e.used], 99.9)))
        extra = e.images["bar"] + e.images["free"]
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.9), layout="constrained")
        ax[0].imshow(st(np.where(e.good, e.img, np.nan)), **kw)
        ax[0].set(title=f"{self.name}: data" + (
            f" ({self.source['survey']}, {self.source['band']})" if self.source else ""))
        ax[1].imshow(st(e.model), **kw)
        ax[1].set(title=f"Model: {self.model}")
        if extra.any():
            ax[2].imshow(st(extra), **kw)
            ax[2].set(title="Bar + free layer")
        else:                               # brightness profile instead
            r = prep.ell_radius(e.img.shape, (p["x0"], p["y0"]),
                                self._base["q0"], self._base["pa0"])
            ed = np.geomspace(1, e.r_max, 30)
            i = np.digitize(r, ed)
            sel = [e.used & (i == j) for j in range(1, ed.size)]
            rr = [k * r[z].mean() for z in sel if z.sum() > 3]
            for im_, sty, lab in ((e.img, "ko", "data"), (e.model, "C3-", "model")):
                ax[2].loglog(rr, [im_[z].mean() for z in sel if z.sum() > 3],
                             sty, ms=4, label=lab)
            ax[2].set(title="Mean brightness profile")
            ax[2].legend()
        rel = 100 * (e.img - e.model) / np.maximum(e.smooth, 3*e.sky_rms)
        im = ax[3].imshow(np.where(e.used, rel, np.nan), origin="lower", extent=ext,
                          cmap="RdBu_r", vmin=-30, vmax=30)
        ax[3].set(title=f"Residual (error on hidden pixels {self.scores[self.model]:.1f}%)")
        fig.colorbar(im, ax=ax[3], label="(data - model) / data (%)")
        for a in ax:
            a.set_xlabel("arcsec" if self.scale_known else "pixels")
        if path:
            fig.savefig(path, dpi=120)
            plt.close(fig)
        return fig

    def save(self, prefix=None):
        """Write table, summary, FITS images and plot; returns the file names."""
        prefix = prefix or self.name.replace(" ", "").lower()
        rows = self.table()
        with open(prefix + "_gaussians.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(prefix + "_axisymmetric.csv", "w", newline="") as f:
            rows = self.table(self.axisymmetric())
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(prefix + "_summary.json", "w") as f:
            json.dump(self.summary(), f, indent=2)
        e = self.engine
        hd = [fits.PrimaryHDU(e.model.astype("f4")),
              fits.ImageHDU(np.where(e.good, e.img, np.nan).astype("f4"), name="DATA"),
              fits.ImageHDU(np.where(e.used, e.img - e.model, np.nan).astype("f4"),
                            name="RESIDUAL")]
        hd += [fits.ImageHDU(v.astype("f4"), name=k.upper())
               for k, v in e.images.items() if v.any()]
        fits.HDUList(hd).writeto(prefix + "_model.fits", overwrite=True)
        self.plot(prefix + "_plot.png")
        return [prefix + x for x in ("_gaussians.csv", "_axisymmetric.csv",
                                     "_summary.json", "_model.fits", "_plot.png")]
