"""Fitting: sums of non-negative 2D Gaussians.

Shapes are found by non-linear least squares; at every step the amplitudes are
solved by non-negative least squares (variable projection). PSF convolution is
analytic because everything is a Gaussian.

Angles are degrees counter-clockwise from the image +x axis. Pixel (0, 0) is
the centre of the first pixel; x = column, y = row.
"""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares, nnls

GROUPS = ("smooth", "bulge", "disc", "bar", "free")


def gaussian(x, y, x0, y0, sigma, q, pa, var_extra):
    """Unit-flux elliptical Gaussian, broadened by a circular variance."""
    t = np.radians(pa)
    dx, dy = x - x0, y - y0
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    su2, sv2 = sigma**2 + var_extra, (q * sigma)**2 + var_extra
    return np.exp(-0.5*(u*u/su2 + v*v/sv2)) / (2*np.pi*np.sqrt(su2*sv2))


def solve_nnls(H, g, ridge=1e-9):
    """Non-negative least squares from normal equations H w = g."""
    norm = np.sqrt(np.diag(H))
    w = np.zeros(len(g))
    ok = np.flatnonzero(norm > 0)
    n = norm[ok]
    M = H[np.ix_(ok, ok)] / np.outer(n, n)
    rd = np.broadcast_to(ridge, len(g))[ok]
    for boost in (1, 1e2, 1e4, 1e6):  # nearly identical Gaussians
        try:
            L = np.linalg.cholesky(M + np.diag(rd + 1e-10 * boost))
            break
        except np.linalg.LinAlgError:
            continue
    sol, _ = nnls(L.T, np.linalg.solve(L, g[ok] / n), maxiter=100 * ok.size)
    w[ok] = sol / n
    return w


class Engine:
    """One galaxy image with one choice of components.

    img        sky-subtracted image; sky_rms its noise per pixel
    thick      disc of constant thickness (edge-on) instead of constant q
    slope      extra variance per unit of galaxy light (photon noise)
    psf        dispersion in pixels, or [(weight, sigma), ...]
    mask       True = good pixel
    r_max      fit radius along the major axis [pixels]
    q0, pa0    first guess (and shape of the fitted region)
    parts      subset of {"smooth", "bulge", "disc", "bar"}
    """

    def __init__(self, img, sky_rms, psf, mask, center, r_max, q0, pa0,
                 parts, bar_max=None, bar_pa=None, bulge_max=0.15,
                 frac_err=0.03, n_gauss=12, slope=0.0,
                 thick=False):
        self.img, self.sky_rms = img, float(sky_rms)
        psf = [(1.0, float(psf))] if np.isscalar(psf) else psf
        tot = sum(a for a, _ in psf)
        self.psf = [(a / tot, float(s)) for a, s in psf]
        self.psf_rms = np.sqrt(sum(a*s*s for a, s in self.psf))
        self.good = mask & np.isfinite(img)
        self.center0, self.r_max = center, float(r_max)
        self.q0, self.pa0 = float(np.clip(q0, 0.06, 0.99)), float(pa0)
        self.parts = set(parts)
        self.bar_max, self.bar_pa = bar_max or 0.2 * r_max, bar_pa
        self.bulge_max, self.frac_err = bulge_max, frac_err
        self.n_gauss, self.slope, self.thick = n_gauss, slope, thick
        filled = np.where(self.good, img, 0.0)
        w = gaussian_filter(self.good.astype(float), 1.5)
        self.smooth = np.where(self.good, gaussian_filter(filled, 1.5) / np.maximum(w, 1e-3), 0)
        # shape search: coarse; flat galaxies need finer sampling
        self.pix = self._pixels(12 if self.q0 > 0.35 else 24)
        self._fine = self._weight = None
        self.nodes, self.w_free = [], np.zeros(0)

    # ------------------------------------------------------- data
    def _pixels(self, samp):
        """Good pixels, binned in blocks that grow with radius.

        Block size stays below radius/samp, so the nucleus is unbinned and
        every octave in radius gets similar weight.
        """
        cx, cy = self.center0
        ny0, nx0 = self.img.shape
        yy, xx = np.mgrid[:ny0, :nx0]
        smooth, out, b = self.smooth, [], 1
        while True:
            ny, nx = ny0 // b * b, nx0 // b * b

            def block(a):
                return a[:ny, :nx].reshape(ny//b, b, nx//b, b).sum((1, 3))
            n = block(self.good.astype(float))
            k = np.maximum(n, 1)
            x, y = block(xx * self.good) / k, block(yy * self.good) / k
            r = np.hypot(x - cx, y - cy)
            ok = (n >= 0.5*b*b) & (r < 2*samp*b) & self._inside(x, y)
            if b > 1:
                ok &= r >= samp * b
            d = block(np.where(self.good, self.img, 0)) / k
            s = block(smooth) / k
            e = np.sqrt((self.sky_rms**2 + self.slope*np.maximum(s, 0)) / k
                        + (self.frac_err * np.maximum(s, 0))**2)
            out.append([a[ok] for a in (x, y, d, e, np.full(d.shape, b*b/12.), n, s)])
            if 2 * samp * b >= self.r_max or min(ny0, nx0) // (2*b) < 8:
                break
            b *= 2
        cols = [np.concatenate(c) for c in zip(*out)]
        return dict(zip(("x", "y", "d", "e", "var", "area", "s"), cols))

    def _inside(self, x, y):
        """Fit region: ellipse, never thinner than 0.35 (keeps some sky)."""
        t = np.radians(self.pa0)
        dx, dy = x - self.center0[0], y - self.center0[1]
        u, v = dx*np.cos(t) + dy*np.sin(t), -dx*np.sin(t) + dy*np.cos(t)
        q = max(min(1.0, 1.25 * self.q0), 0.35)
        return np.hypot(u, v / q) < self.r_max

    # ------------------------------------------------------- components
    def components(self, p):
        """List of (group, x0, y0, sigma, q, pa), one amplitude each."""
        rows, R = [], self.r_max
        x0, y0 = p["x0"], p["y0"]
        lo = max(0.5, 0.35 * self.psf_rms)
        if "smooth" in self.parts:  # q and PA vary with radius
            s = np.geomspace(lo, 0.7 * R, self.n_gauss + 4)
            knots = np.linspace(0, 1, self.n_knots)
            t = np.linspace(0, 1, s.size)
            qs = np.interp(t, knots, [p[f"q{i}"] for i in range(knots.size)])
            ps = np.interp(t, knots, [p[f"pa{i}"] for i in range(knots.size)])
            rows += [("smooth", x0, y0, a, b, c) for a, b, c in zip(s, qs, ps)]
        if "bulge" in self.parts:
            for s in np.geomspace(lo, self.bulge_max * R, 9 if self.bulge_max < 0.3 else 13):
                rows.append(("bulge", x0, y0, s, p["q_bulge"], p["pa_disc"]))
        if "disc" in self.parts:
            for s in np.geomspace(0.03 * R, 0.8 * R, self.n_gauss):
                q = p["q_disc"]
                if self.thick:  # projected height + tilt
                    q = min(1.0, np.hypot(q, p["h_disc"] / s))
                rows.append(("disc", x0, y0, s, q, p["pa_disc"]))
        if "bar" in self.parts and "s_bar" in p:
            for s in p["s_bar"] * np.geomspace(0.25, 1, 5):
                rows.append(("bar", x0, y0, s, p["q_bar"], p["pa_bar"]))
        return rows

    def _blurred(self, x, y, x0, y0, s, q, pa, var):
        psf = self.psf
        if q * s > 6 * max(b for _, b in psf):
            psf = [(1.0, self.psf_rms)]
        return sum(a * gaussian(x, y, x0, y0, s, q, pa, b*b + var) for a, b in psf)

    def _design(self, p, pix):
        return np.array([self._blurred(pix["x"], pix["y"], *c[1:], pix["var"])
                         for c in self.components(p)]).T

    # shape search
    def _resid(self, p):
        A = self._design(p, self.pix) / self.pix["e"][:, None]
        b = self.pix["d"] / self.pix["e"]
        if self._weight is not None:
            A, b = A * self._weight[:, None], b * self._weight
        res = A @ solve_nnls(A.T @ A, A.T @ b) - b
        if "smooth" in self.parts:
            # weak prior: q and PA change gradually where the light is faint
            i = np.arange(self.n_knots - 1)
            dq = [(p[f"q{k+1}"] - p[f"q{k}"]) / 0.2 for k in i]
            da = [(p[f"pa{k+1}"] - p[f"pa{k}"]) / 30 for k in i]
            res = np.concatenate([res, dq, da])
        return res

    def fit_between_arms(self, n_iter=4):
        """Refit the disc shape to the light between the arms.

        Arms only add light, so pixels brighter than the smooth model get a
        low weight. This removes most of the bias arms cause in q and PA.
        """
        p = self.params
        for _ in range(n_iter):
            A = self._design(p, self.pix)
            e = self.pix["e"]
            f = 1/e if self._weight is None else self._weight/e
            A1 = A * f[:, None]
            m = A @ solve_nnls(A1.T @ A1, A1.T @ (self.pix["d"] * f))
            self._weight = np.where(self.pix["d"] > m + e, 0.15, 1.0)
            p = self._optimise(p, ["q_disc", "pa_disc"], 15)
        self._weight = None
        self.params = p
        return self

    def _robust(self, p):
        return np.sum(np.sqrt(1 + self._resid(p)**2 / 9) - 1)

    def _optimise(self, p, names, max_nfev=40):
        R, any_pa = self.r_max, (-1e4, 1e4)
        c = 3 + 0.01 * R
        bounds = dict(h_disc=(0.3, 0.2*R), x0=(self.center0[0]-c, self.center0[0]+c),
                      y0=(self.center0[1]-c, self.center0[1]+c),
                      q_disc=(0.01 if self.thick else 0.04, 1), q_bulge=(0.15, 1), q_bar=(0.1, 0.85), s_bar=(0.02*R, max(self.bar_max, 0.03*R)))
        size = dict(x0=1, y0=1, h_disc=max(1, 0.01*R), s_bar=0.05*R)
        lo, hi, sc = [], [], []
        for n in names:
            a, b = bounds.get(n, any_pa if n.startswith("pa") else (0.1, 1))
            lo.append(a), hi.append(b)
            sc.append(size.get(n, 10 if n.startswith("pa") else 0.1))
        lo, hi, sc = map(np.array, (lo, hi, sc))
        v0 = np.clip([p[n] for n in names], lo + 1e-6*sc, hi - 1e-6*sc)

        def full(v):
            return {**p, **{n: float(a) for n, a in zip(names, v * sc)}}
        r = least_squares(lambda v: self._resid(full(v)), v0 / sc, bounds=(lo/sc, hi/sc), diff_step=1e-3, loss="soft_l1", f_scale=3.0, max_nfev=max_nfev)
        return full(r.x)

    def fit(self, start=None):
        """Find the shapes, then solve the brightnesses."""
        p = dict(x0=self.center0[0], y0=self.center0[1])
        p.update(start or {})
        names = ["x0", "y0"]
        if "smooth" in self.parts:
            # constant shape first, then let q and PA vary with radius
            self.n_knots = 2
            p.update(q0=self.q0, q1=self.q0, pa0=self.pa0, pa1=self.pa0)
            p = self._optimise(p, names + ["q0", "q1", "pa0", "pa1"], 25)
            old_q, old_pa = (p["q0"], p["q1"]), (p["pa0"], p["pa1"])
            self.n_knots = 5
            for i, t in enumerate(np.linspace(0, 1, 5)):
                p[f"q{i}"] = float(np.interp(t, (0, 1), old_q))
                p[f"pa{i}"] = float(np.interp(t, (0, 1), old_pa))
            p = self._optimise(p, names + [f"{a}{i}" for i in range(5) for a in ("q", "pa")], 30)
        else:
            shape = names + ["q_disc", "pa_disc", "q_bulge"]
            if self.thick:
                shape.append("h_disc")
                p["h_disc"] = max(1.0, 0.25 * self.q0 * self.r_max / 2)
            if "q_disc" not in p:
                p.update(q_disc=self.q0, pa_disc=self.pa0)
                p = min((self._optimise({**p, "q_bulge": qb}, shape)
                         for qb in {0.9, max(self.q0, 0.5)}), key=self._robust)
            if "bar" in self.parts:
                pas = ([self.bar_pa] if self.bar_pa is not None
                       else np.arange(0, 180, 15.))
                trials = [{**p, "q_bar": q, "pa_bar": a, "s_bar": f*self.bar_max}
                          for f in (.4, .7, .98) for q in (.3, .5) for a in pas]
                p = self._optimise(min(trials, key=self._robust), shape + ["q_bar", "pa_bar", "s_bar"])
        self.params = p
        return self.solve()

    def _lattice(self, dlnr, plane, r_in, r_out):
        """Small Gaussians covering the disc plane or the plane of the sky."""
        p = self.params
        q, pa = ((p["q_disc"], p["pa_disc"]) if plane == "disc" else (1., 0.))
        t, nodes = np.radians(pa), []
        n = int(np.ceil(np.log(r_out / r_in) / dlnr))
        m = int(np.ceil(2 * np.pi / dlnr))
        for i, rad in enumerate(np.geomspace(r_in, r_out, n + 1)):
            for phi in 2*np.pi*(np.arange(m) + 0.5*(i % 2))/m:
                u, v = rad * np.cos(phi), rad * np.sin(phi) * q
                nodes.append((p["x0"] + u*np.cos(t) - v*np.sin(t),
                              p["y0"] + u*np.sin(t) + v*np.cos(t),
                              0.75*dlnr*rad, q, pa, rad, phi, i))
        return nodes

    def add_free(self, detail=0.10, ridge=0.03, plane="disc"):
        """Add the free layer and solve all brightnesses together.

        detail  spacing of the Gaussians divided by radius
        ridge   penalty that leaves light in the smooth parts when possible
        """
        r_in = max(0.05 * self.r_max, 2.0 * self.psf_rms, 4.0)
        nodes = self._lattice(detail, plane, r_in, 0.95 * self.r_max)
        x, y = np.array([n[0] for n in nodes]), np.array([n[1] for n in nodes])
        keep = self._inside(x, y)
        self.nodes = [n for n, k in zip(nodes, keep) if k]
        self.ridge, self._free = ridge, None
        return self.solve()

    def _free_design(self, pix):
        order = np.argsort(pix["y"])
        ys = pix["y"][order]
        data, ri, ci = [], [], []
        for j, (x0, y0, s, q, pa, *_) in enumerate(self.nodes):
            h = 4.5 * np.sqrt(s*s + self.psf_rms**2 + pix["var"].max()/8) + 1
            a, b = np.searchsorted(ys, (y0 - h, y0 + h))
            k = order[a:b]
            k = k[np.abs(pix["x"][k] - x0) < h]
            data.append(self._blurred(pix["x"][k], pix["y"][k], x0, y0, s, q, pa, pix["var"][k]))
            ri.append(k)
            ci.append(np.full(k.size, j))
        return sparse.csr_matrix((np.concatenate(data), (np.concatenate(ri), np.concatenate(ci))), (pix["x"].size, len(self.nodes)))

    # amplitudes
    def _amplitudes(self, train=None):
        """Weights and prediction on the fine pixel set."""
        if self._fine is None:
            self._fine = self._pixels(40)
        pix = self._fine
        e = 1 / pix["e"]
        if train is not None:
            e = np.where(train, e, 0)
        A = self._design(self.params, pix)
        ns = A.shape[1]
        A1, d1 = A * e[:, None], pix["d"] * e
        if not self.nodes:
            w = solve_nnls(A1.T @ A1, A1.T @ d1)
            return w, A @ w
        if self._free is None:
            self._free = self._free_design(pix)
        S = self._free
        S1 = sparse.diags(e) @ S
        C = np.asarray(S1.T @ A1)
        H = np.block([[A1.T @ A1, C.T], [C, (S1.T @ S1).toarray()]])
        g = np.concatenate([A1.T @ d1, S1.T @ d1])
        # Gaussians that lie mostly under a mask are unconstrained: drop them
        seen = np.asarray(S.T @ pix["area"]).ravel()
        dead = ns + np.flatnonzero(seen < 0.4)
        H[dead], H[:, dead], g[dead] = 0, 0, 0
        ridge = np.r_[np.full(ns, 1e-9), np.full(len(self.nodes), self.ridge)]
        w = solve_nnls(H, g, ridge)
        return w, A @ w[:ns] + S @ w[ns:]

    def holdout_error(self):
        """Typical error (%) on pixels hidden from the brightness fit.

        Cells of a (ln r, angle) checkerboard are hidden in turn. The value is
        1.48 x median |data - model| / data on bright pixels, with the photon
        and sky noise removed in quadrature.
        """
        if self._fine is None:
            self._fine = self._pixels(40)
        pix = self._fine
        dx, dy = pix["x"] - self.center0[0], pix["y"] - self.center0[1]
        cell = (np.floor(np.log(np.hypot(dx, dy) + 1) / 0.06) + np.floor(np.arctan2(dy, dx) / (2*np.pi / 104))) % 2 == 0
        pred = np.where(cell, self._amplitudes(~cell)[1], self._amplitudes(cell)[1])
        noise = np.sqrt((self.sky_rms**2 + self.slope*np.maximum(pix["s"], 0)) / pix["area"])
        ok = pix["s"] > np.maximum(3 * noise, 0.5 * self.sky_rms)
        if ok.sum() < 30:
            return np.nan
        rel = 1.4826*np.median(np.abs(pix["d"] - pred)[ok] / pix["s"][ok])
        # the same statistic for pure noise
        z = np.abs(np.random.default_rng(1).normal(size=ok.sum()))
        floor = 1.4826*np.median(z * noise[ok] / pix["s"][ok])
        return float(100 * np.sqrt(max(rel**2 - floor**2, 0)))

    def solve(self):
        w, _ = self._amplitudes()
        rows = self.components(self.params)
        comps = [(*c, f) for c, f in zip(rows, w)]
        self.w_free = w[len(rows):]
        comps += [("free", *n[:5], f) for n, f in zip(self.nodes, self.w_free)]
        self._render(comps)
        return self

    def _render(self, comps):
        yy, xx = np.mgrid[:self.img.shape[0], :self.img.shape[1]].astype(float)
        self.images = {g: np.zeros(self.img.shape) for g in GROUPS}
        self.table = []
        pmax = max(s for _, s in self.psf)
        for (g, x0, y0, s, q, pa, f) in comps:
            if f <= 0:
                continue
            h = 5.5 * np.hypot(s, pmax) + 2
            box = np.s_[max(int(y0-h), 0):max(int(y0+h)+1, 0),
                        max(int(x0-h), 0):max(int(x0+h)+1, 0)]
            if yy[box].size:
                self.images[g][box] += f * self._blurred(xx[box], yy[box], x0, y0, s, q, pa, 1/12)
            self.table.append(dict(group=g, flux=f, peak=f/(2*np.pi*q*s*s),
                                   sigma_pix=s, q=q, pa_image=pa % 180, x0=x0, y0=y0))
        self.model = sum(self.images.values())
        self.used = self.good & self._inside(xx, yy)
        tot = max(self.model[self.used].sum(), 1e-300)
        self.fractions = {g: float(im[self.used].sum() / tot) for g, im in self.images.items() if im.any()}

    # diagnostics
    def bar_signal(self):
        """Look for a bar in what bulge + disc leave behind.

        Uses the m = 2 pattern in the disc plane. A bar has constant phase over
        a wide radial range; spiral arms do not. Returns strength (relative to
        the total light), length [pixels along the bar] and PA on the sky.
        """
        p, pix = self.params, self._fine
        w, pred = self._amplitudes()
        t, q = np.radians(p["pa_disc"]), p["q_disc"]
        dx, dy = pix["x"] - p["x0"], pix["y"] - p["y0"]
        u, v = dx*np.cos(t) + dy*np.sin(t), (-dx*np.sin(t) + dy*np.cos(t))/q
        r, phi = np.hypot(u, v), np.arctan2(v, u)
        edges = np.geomspace(max(4, 3*self.psf_rms, 0.03*self.r_max), 0.8*self.r_max, 26)
        mid = np.sqrt(edges[1:] * edges[:-1])
        z = np.zeros(mid.size, complex)
        for i in range(mid.size):
            k = (r >= edges[i]) & (r < edges[i+1])
            if k.sum() > 20:
                a = pix["area"][k]
                z[i] = 2*np.sum(a*(pix["d"]-pred)[k]*np.exp(2j*phi[k])) / max(np.sum(a*pix["s"][k]), 1e-300)
        best = dict(strength=0.0, length=0.0, pa=0.0)
        for i in range(mid.size):  # seed = local phase
            same = np.abs(np.angle(z * np.conj(z[i]))) < np.radians(24)
            same &= np.abs(z) > 0.4 * np.abs(z[i])
            a = b = i
            while a > 0 and same[a-1]:
                a -= 1
            while b < mid.size - 1 and same[b+1]:
                b += 1
            wide = np.log(edges[b+1] / edges[a])
            if wide > 0.45 and np.abs(z[a:b+1]).mean() > best["strength"]:
                ph = np.angle(z[a:b+1].sum()) / 2
                x, y = np.cos(ph), np.sin(ph) * q
                best = dict(strength=float(np.abs(z[a:b+1]).mean()),
                            length=float(edges[b+1] * np.hypot(x, y)),
                            pa=float((np.degrees(np.arctan2(y, x)) + p["pa_disc"]) % 180))
        return best

    def half_light_radius(self):
        """Semi-major axis (pixels) of the ellipse with half the model light."""
        p = self.params
        q, pa = ((p["q_disc"], p["pa_disc"]) if "q_disc" in p
                 else (p[f"q{self.n_knots//2}"], p[f"pa{self.n_knots//2}"]))
        yy, xx = np.indices(self.model.shape)
        t = np.radians(pa)
        dx, dy = xx - p["x0"], yy - p["y0"]
        a = np.hypot(dx*np.cos(t) + dy*np.sin(t), (-dx*np.sin(t) + dy*np.cos(t)) / q).ravel()
        k = np.argsort(a)
        c = np.cumsum(self.model.ravel()[k])
        return float(a[k][np.searchsorted(c, 0.5 * c[-1])])

    def spiral_spectrum(self, r1, r2, modes=(1, 2, 3, 4)):
        """Log-spiral transform of the free layer between r1 and r2 [pixels].

        Returns {m: (pitch angle in deg, amplitude relative to m = 0)}. The
        sign of the pitch gives the winding sense in the image.
        """
        k = [i for i, n in enumerate(self.nodes) if r1 <= n[5] <= r2]
        if not k:
            return {}
        s, q, rad, phi, ring = (np.array([self.nodes[i][j] for i in k])
                                for j in (2, 3, 5, 6, 7))
        f = self.w_free[k] / (2*np.pi*q*s*s)
        base = sum(c["peak"] * np.exp(-0.5*(rad/c["sigma_pix"])**2)
                   for c in self.table if c["group"] != "free")
        for i in np.unique(ring):
            j = ring == i
            f[j] /= max(f[j].mean() + np.mean(np.broadcast_to(base, f.shape)[j]), 1e-300)
        lr = np.log(rad)
        win = np.sin(np.pi * (lr - np.log(r1)) / np.log(r2/r1))**2
        freq, out = np.arange(-40, 40.01, 0.1), {}
        for m in modes:
            F = np.abs((f*win) @ np.exp(-1j*(m*phi[:, None] + lr[:, None]*freq)))
            F[np.abs(freq) * np.tan(np.radians(60)) < m] = 0
            j = np.argmax(F)
            out[m] = (float(np.degrees(np.arctan(-m / freq[j]))), float(F[j] / max(win @ f, 1e-300)))
        return out
