"""Automatic image preparation: galaxy size, sky, masks and PSF."""
import warnings

import numpy as np
from scipy import ndimage as ndi

from .core import gaussian, solve_nnls


def clipped(a, n=6):
    """Sigma-clipped median and standard deviation."""
    a = np.asarray(a)[np.isfinite(a)]
    for _ in range(n):
        m = np.median(a)
        s = 1.4826 * np.median(np.abs(a - m))
        k = np.abs(a - m) < 3 * s
        if s == 0 or k.all():
            break
        a = a[k]
    return float(np.median(a)), float(np.std(a))


def ell_radius(shape, center, q, pa):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    t = np.radians(pa)
    dx, dy = xx - center[0], yy - center[1]
    return np.hypot(dx*np.cos(t) + dy*np.sin(t),
                    (-dx*np.sin(t) + dy*np.cos(t)) / q)


def pixel_noise(img, good):
    """Noise from differences of neighbouring pixels in the faintest part."""
    d = (img[:, 1:] - img[:, :-1])[good[:, 1:] & good[:, :-1]] / np.sqrt(2)
    lev = (img[:, 1:] + img[:, :-1])[good[:, 1:] & good[:, :-1]]
    faint = lev <= np.percentile(lev, 25)
    return 1.4826 * float(np.median(np.abs(d[faint] - np.median(d[faint]))))


def photon_slope(img, good, sky, rms):
    """k in variance = rms^2 + k * (galaxy light), from pixel-to-pixel scatter.

    Contains photon noise and, for nearby galaxies, the graininess of stars.
    """
    a, b, c = img[:, :-2], img[:, 1:-1], img[:, 2:]
    k = good[:, :-2] & good[:, 1:-1] & good[:, 2:]
    d = ((a - 2*b + c) / np.sqrt(6))[k]
    lev = ((a + b + c) / 3 - sky)[k]
    if (lev > 3 * rms).sum() < 500:
        return 0.0
    edges = np.unique(np.percentile(lev[lev > 3 * rms], np.linspace(0, 97, 12)))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        j = (lev >= lo) & (lev < hi)
        if j.sum() > 40:
            v = (1.4826 * np.median(np.abs(d[j])))**2
            out.append((v - rms**2) / np.median(lev[j]))
    return float(max(np.median(out), 0)) if out else 0.0


def measure_galaxy(img, good, center=None, sky=None):
    """Centre, sky level and noise, and the ellipse containing the galaxy."""
    ny, nx = img.shape
    b = max(1, int(np.ceil(max(nx, ny) / 250)))
    my, mx = ny // b, nx // b

    def bin_(a):
        return a[:my*b, :mx*b].reshape(my, b, mx, b).sum((1, 3))
    n = bin_(good.astype(float))
    if center is None:
        # the largest source, favouring the middle of the image
        im = ndi.gaussian_filter(bin_(np.where(good, img, 0))
                                 / np.maximum(n, 1), 1)
        m, s = clipped(im[n > 0.5*b*b])
        lab, k = ndi.label(im > m + 5*s)
        yy, xx = np.mgrid[:my, :mx]
        w = np.exp(-0.5*(((xx-mx/2)/(0.2*mx))**2 + ((yy-my/2)/(0.2*my))**2))
        if k:
            best = 1 + np.argmax(ndi.sum(w, lab, np.arange(1, k+1)))
            # the median filter removes stars, even bright ones on the galaxy
            core = ndi.gaussian_filter(ndi.median_filter(im, 9), 1.5)
            sm = np.where(lab == best, (core - m) * w, -np.inf)
        else:
            sm = im * w
        cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
        cx, cy = (cx + 0.5)*b - 0.5, (cy + 0.5)*b - 0.5
    else:
        cx, cy = center
    # step to the local brightness peak near the starting position
    h = max(4, int((0.01 if center is not None else 0.02) * max(nx, ny)))
    y0, x0 = max(int(cy) - h, 0), max(int(cx) - h, 0)
    # weighted smoothing, so a blank (saturated) nucleus does not shift the peak
    wt = ndi.gaussian_filter(good.astype(float), 2.5)
    sm = ndi.gaussian_filter(np.where(good, img, 0), 2.5) / np.maximum(wt, 1e-3)
    sm = np.where(wt > 0.05, sm, -np.inf)
    if not good[int(round(cy)), int(round(cx))] and center is not None:
        sm = -np.hypot(*(np.indices(img.shape) - np.array([cy, cx])[:, None, None]))
    cut = sm[y0:int(cy)+h+1, x0:int(cx)+h+1]
    j, i = np.unravel_index(np.argmax(cut), cut.shape)
    cx, cy = float(x0 + i), float(y0 + j)

    im = bin_(np.where(good, img, 0)) / np.maximum(n, 1)
    ok = n > 0.3 * b * b
    im = ndi.gaussian_filter(np.where(ok, im, 0), 1.0) / np.maximum(
        ndi.gaussian_filter(ok.astype(float), 1.0), 1e-3)
    bx, by = (cx + 0.5)/b - 0.5, (cy + 0.5)/b - 0.5
    ibx, iby = (int(np.clip(round(v), 0, m-1)) for v, m in ((bx, mx), (by, my)))
    q, pa, a = 1.0, 0.0, 0.25 * min(mx, my)
    given = sky is not None
    for _ in range(8):
        far = ok & (ell_radius(im.shape, (bx, by), q, pa) > 1.35 * a)
        enough = far.sum() > 0.04 * ok.sum() and far.sum() > 60
        level, scatter = clipped(im[far] if enough else
                                 im[ok & (im <= np.percentile(im[ok], 10))])
        if given:
            level = sky
        seg = ok & (im > level + 2.5 * max(scatter, 1e-300))
        seg = ndi.binary_opening(seg, iterations=1) | (seg & (
            ell_radius(im.shape, (bx, by), 1, 0) < 3))
        # a blank (saturated) nucleus still belongs to the galaxy
        round_ = ell_radius(im.shape, (bx, by), 1, 0)
        seg |= (round_ < 3) | (~ok & (round_ < 0.05 * max(mx, my)))
        lab, _ = ndi.label(seg)
        if lab[iby, ibx] == 0:
            break
        s = lab == lab[iby, ibx]
        yy, xx = np.nonzero(s)
        dx, dy = xx - bx, yy - by
        # where one side has no data, use the opposite side twice
        ox, oy = np.round(bx - dx).astype(int), np.round(by - dy).astype(int)
        gone = (ox < 0) | (oy < 0) | (ox >= mx) | (oy >= my)
        gone[~gone] = ~ok[oy[~gone], ox[~gone]]
        dx, dy = np.r_[dx, -dx[gone]], np.r_[dy, -dy[gone]]
        ev, vec = np.linalg.eigh(np.cov(np.vstack([dx, dy]), ddof=0) + 0.05*np.eye(2))
        q = float(np.clip(np.sqrt(ev[0]/ev[1]), 0.06, 1))
        pa = float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1])))
        new = float(np.percentile(ell_radius(im.shape, (bx, by), q, pa)[s], 95))
        done = abs(new - a) < 0.02 * a
        a = new
        if done:
            break
    edge = min(cx, cy, nx - 1 - cx, ny - 1 - cy)
    r = ell_radius(img.shape, (cx, cy), q, pa)
    far = good & (r > 1.4 * a * b)
    fills = far.sum() < 0.03 * good.sum()
    if fills:
        rms = pixel_noise(img, good)
        if not given:
            warnings.warn("The galaxy fills the image, so the sky level cannot "
                          "be measured; assuming it is already subtracted "
                          "(sky=0). Pass sky=... if it is not.")
            level = 0.0
    else:
        m, rms = clipped(img[far])
        level = sky if given else m
    r_max = 1.15 * a * b
    if fills:
        r_max = max(edge, min(r_max, np.hypot(nx, ny) / 2))
    # shape of the bright half, less affected by the noise edge
    return dict(center=(cx, cy), sky=float(level), sky_rms=max(rms, 1e-12),
                q=q, pa=pa, r_max=float(max(r_max, 8)), fills=bool(fills))


def source_mask(img, good, g, contrast=1.0):
    """True where another source contaminates the galaxy image.

    Outside the galaxy every 5-sigma source is masked. Inside, only compact
    sources that at least double the local brightness, so star-forming knots
    in arms mostly stay.
    """
    sub = np.where(good, img - g["sky"], 0)
    sm = ndi.gaussian_filter(sub, 1.5)
    step = max(2, int(g["r_max"] / 100))
    size = 21
    local = ndi.median_filter(sm[::step, ::step], size)
    local = ndi.map_coordinates(local, np.mgrid[:img.shape[0], :img.shape[1]]
                                / step, order=1, mode="nearest")
    r = ell_radius(img.shape, g["center"], max(g["q"], 0.1), g["pa"])
    noise = g["sky_rms"] / (2 * np.sqrt(np.pi) * 1.5)
    excess = sm - local
    out = (r > g["r_max"]) & (excess > 5 * noise)
    # follow the halos of bright stars down to the noise
    out = ndi.binary_propagation(out, mask=(r > g["r_max"])
                                 & (excess > 1.5 * noise))
    # within the galaxy compare with a narrow ring, not the wide median
    ring = ndi.gaussian_filter(sub, 6.0)
    knot = sm - ring > np.maximum(8*noise, contrast * np.maximum(ring, 0) * 0.5)
    # the galaxy's own steep nucleus is not a contaminant
    knot &= (r <= g["r_max"]) & (r > max(0.15 * g["r_max"], 12))
    knot = ndi.binary_propagation(knot, mask=(r > max(0.15*g["r_max"], 12)) & (
        sm - ring > np.maximum(4*noise, 0.12 * contrast * np.maximum(ring, 0))))
    out = _drop_galaxy_parts(out, g, compact=False)
    knot = _drop_galaxy_parts(knot, g, compact=True)
    mask = ndi.binary_dilation(out | knot, iterations=4)
    return mask | neighbour_mask(sub, good, g)


def neighbour_mask(sub, good, g):
    """Other galaxies and stars projected on the galaxy.

    A galaxy looks (nearly) the same after half a turn, bars and arms included;
    a neighbour does not. A source must be brighter than both the opposite side
    and the mean galaxy light at its radius.
    """
    b = int(np.ceil(g["r_max"] / 350))
    if b > 1:                               # large galaxies: work on a binned image
        ny, nx = sub.shape[0] // b, sub.shape[1] // b

        def bin_(a):
            return a[:ny*b, :nx*b].reshape(ny, b, nx, b).sum((1, 3))
        n = bin_(good.astype(float))
        small = neighbour_mask(
            bin_(np.where(good, sub, 0)) / np.maximum(n, 1), n > 0.5*b*b,
            {**g, "center": tuple((c + 0.5)/b - 0.5 for c in g["center"]),
             "sky_rms": g["sky_rms"] / b, "r_max": g["r_max"] / b})
        out = np.zeros(sub.shape, bool)
        out[:ny*b, :nx*b] = np.repeat(np.repeat(small, b, 0), b, 1)
        return out
    cx, cy = g["center"]
    r = ell_radius(sub.shape, g["center"], max(g["q"], 0.1), g["pa"])
    inner = max(0.08 * g["r_max"], 9)
    s = 2.0
    wt = ndi.gaussian_filter(good.astype(float), s)
    sm = ndi.gaussian_filter(np.where(good, sub, 0), s) / np.maximum(wt, 1e-3)
    ok = good & (wt > 0.5)
    # mean light at each radius (median: neighbours have no influence)
    edges = np.geomspace(max(inner / 2, 2), 1.3 * g["r_max"], 40)
    i = np.digitize(r, edges)
    mid, med = [], []
    for k in range(1, edges.size):
        sel = ok & (i == k)
        if sel.sum() > 20:
            mid.append(r[sel].mean())
            med.append(np.median(sm[sel]))
    if len(mid) < 3:
        return np.zeros(sub.shape, bool)
    mean = np.interp(r, mid, med)
    yy, xx = np.indices(sub.shape)
    pos = [2*cy - yy, 2*cx - xx]
    turned = ndi.map_coordinates(np.where(ok, sm, 0), pos, order=1)
    seen = ndi.map_coordinates(ok.astype(float), pos, order=1) > 0.99
    excess = sm - np.where(seen, np.maximum(turned, mean), mean)
    noise = np.hypot(g["sky_rms"] / (2*np.sqrt(np.pi)*s), 0) * np.sqrt(2)
    level = np.maximum(mean, 0)
    zone = ok & (r > inner) & (r < 1.05 * g["r_max"])
    light = max(level[zone].sum(), 1e-300)
    seed = zone & (excess > np.maximum(7*noise, 0.35 * level))
    peak = seed & (excess == ndi.maximum_filter(excess, 9))
    ys, xs = np.nonzero(peak)
    order = np.argsort(-excess[ys, xs])[:300]
    out = np.zeros(sub.shape, bool)
    lost, W = 0.0, int(0.35 * g["r_max"]) + 5
    for y, x in zip(ys[order], xs[order]):
        if out[y, x]:
            continue
        y0, x0 = max(y - W, 0), max(x - W, 0)
        win = np.s_[y0:y + W + 1, x0:x + W + 1]
        ex, top = excess[win], excess[y, x]
        best = _grow(ex, top, noise, level[win], ok[win], (x - x0, y - y0))
        # second try for a blended pair: divide it half-way between the peaks
        py, px = ys[order], xs[order]
        d = np.hypot(py - y, px - x)
        near = np.flatnonzero((d > 0) & (d < 0.15 * g["r_max"])
                              & (excess[py, px] > max(0.15 * top, 10 * noise)))
        if 0 < near.size <= 2 and top > 0.6 * level[y, x]:
            wy, wx = np.indices(ex.shape)
            own = ok[win].copy()
            for k in near:
                own &= (np.hypot(wy - y + y0, wx - x + x0)
                        <= np.hypot(wy - py[k] + y0, wx - px[k] + x0) + 0.5)
            half = _grow(ex, top, noise, level[win], own, (x - x0, y - y0), 0.36)
            if half is not None and (best is None or half.sum() > best.sum()):
                best = half
        if best is None:
            continue
        part, size = best, np.sqrt(best.sum() / np.pi)
        part = ndi.binary_dilation(part, iterations=int(3 + 0.35 * size))
        loss = level[win][part].sum() / light
        if loss > 0.12 or lost + loss > 0.25:
            continue
        lost += loss
        out[win] |= part
    return out


def _grow(ex, top, noise, level, ok, xy, max_flat=0.5):
    """Largest region around a peak that still looks like one source."""
    best = None
    for frac in (0.08, 0.04, 0.02, 0.01, 0.005):
        lab, _ = ndi.label((ex > np.maximum(max(2.5*noise, frac*top),
                                            0.07*level)) & ok)
        part = lab == lab[xy[1], xy[0]]
        if lab[xy[1], xy[0]] == 0:
            break
        if best is not None and part.sum() == best.sum():
            continue
        if not _is_blob(part, ex, top, xy, max_flat):
            break
        best = part
    return best


def _is_blob(part, ex, top, xy, max_flat):
    """True for one compact blob that fades away from its own centre.

    Pieces of arms are ragged, long, flat, or peak near one end.
    """
    m = part.sum()
    if m < 9 or part[[0, -1]].any() or part[:, [0, -1]].any():
        return False
    py, px = np.nonzero(part)
    ev = np.linalg.eigvalsh(np.cov(np.vstack([px, py])) + 0.08*np.eye(2))
    filled = m / (4 * np.pi * np.sqrt(ev[0] * ev[1]))
    off = np.hypot(px.mean() - xy[0], py.mean() - xy[1]) / np.sqrt(ev[1])
    flat = ex[part].mean() / top
    return bool(filled > 0.8 and np.sqrt(ev[0]/ev[1]) > 0.22 and off < 0.6
                and (flat < max_flat or m < 200))


def _drop_galaxy_parts(mask, g, compact):
    """Remove detections that belong to the galaxy, such as a thin disc.

    A long, thin detection lying along the major axis is the disc itself.
    Inside the galaxy (compact=True) anything long and thin is kept as galaxy.
    """
    lab, n = ndi.label(mask, np.ones((3, 3)))
    if n == 0:
        return mask
    out = mask.copy()
    for i, box in enumerate(ndi.find_objects(lab), 1):
        size = max(b.stop - b.start for b in box)
        if size < max(12, 0.05 * g["r_max"]):
            continue
        part = lab[box] == i
        y, x = np.nonzero(part)
        ev, vec = np.linalg.eigh(np.cov(np.vstack([x, y])) + 0.08*np.eye(2))
        if np.sqrt(ev[0] / ev[1]) > 0.45:
            continue
        turn = np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) - g["pa"]
        dx = x.mean() + box[1].start - g["center"][0]
        dy = y.mean() + box[0].start - g["center"][1]
        away = np.degrees(np.arctan2(dy, dx)) - g["pa"]
        off = np.hypot(dx, dy) * abs(np.sin(np.radians(away)))
        aligned = abs((turn + 90) % 180 - 90) < 15 and off < 0.12 * g["r_max"]
        if compact or aligned:
            out[box][part] = False
    return out


def psf_fwhm(psf):
    """FWHM of a multi-Gaussian PSF."""
    top = max(s for _, s in psf)
    r = np.linspace(0, 4 * top, 8001)
    f = sum(a / (s*s) * np.exp(-0.5 * (r/s)**2) for a, s in psf)
    return float(2 * r[np.argmax(f < 0.5 * f[0])])


def fit_psf(star, center, fwhm):
    """Circular MGE of a star cutout -> [(weight, sigma)], model image."""
    sig = np.geomspace(0.15, 2.2, 14) * fwhm
    yy, xx = np.mgrid[:star.shape[0], :star.shape[1]].astype(float)
    r = np.hypot(xx - center[0], yy - center[1])
    ok = np.isfinite(star) & (r < 5 * fwhm)
    rms = clipped(star[r > 4 * fwhm])[1]
    err = np.sqrt(rms**2 + (0.02 * np.clip(star, 0, None))**2)
    G = [gaussian(xx, yy, *center, s, 1, 0, 1/12) for s in sig]
    G += [np.ones(star.shape), -np.ones(star.shape)]
    A = np.array([(g / err)[ok] for g in G]).T
    w = solve_nnls(A.T @ A, A.T @ (star / err)[ok])
    k = w[:14] > 1e-3 * w[:14].sum()
    tot = w[:14][k].sum()
    return ([(float(a / tot), float(s)) for a, s in zip(w[:14][k], sig[k])],
            sum(a * g for a, g in zip(w, G)))


def _moments(s, size=2.0):
    """Centroid, FWHM and axis ratio with a Gaussian window that adapts."""
    yy, xx = np.mgrid[:s.shape[0], :s.shape[1]]
    cx = cy = (s.shape[0] - 1) / 2
    C = np.eye(2) * size**2
    for _ in range(40):
        d = np.stack([xx - cx, yy - cy])
        w = np.exp(-0.5*np.einsum("iyx,ij,jyx->yx", d, np.linalg.inv(C), d)) * s
        t = w.sum()
        if t <= 0:
            return None
        cx, cy = cx + 2*(w*d[0]).sum()/t, cy + 2*(w*d[1]).sum()/t
        new = 2 * np.einsum("iyx,jyx,yx->ij", d, d, w) / t
        ev = np.linalg.eigvalsh(new)
        if ev[0] < 0.05 or ev[1] > 200 or np.hypot(
                cx - s.shape[1]/2, cy - s.shape[0]/2) > 4:
            return None
        if np.abs(new - C).max() < 1e-3:
            break
        C = new
    ev = np.linalg.eigvalsh(C)
    return cx, cy, 2.3548 * (ev[0]*ev[1])**0.25, np.sqrt(ev[0]/ev[1])


def psf_from_stars(img, good, g, positions=None, max_stars=10):
    """Find stars, stack the best ones and fit the PSF.

    positions  optional [(x, y), ...] of known stars. Returns (psf, info), or
    (None, reason) when no usable star exists.
    """
    sub = np.where(good, img - g["sky"], 0)
    r = ell_radius(img.shape, g["center"], max(g["q"], 0.2), g["pa"])
    if positions is None:
        sm = ndi.gaussian_filter(sub, 1.2)
        peak = (sm == ndi.maximum_filter(sm, 9)) & (sm > 15*g["sky_rms"]/4)
        peak &= r > 0.9 * g["r_max"]
        ys, xs = np.nonzero(peak)
        k = np.argsort(-sm[ys, xs])[:400]
        positions = list(zip(xs[k], ys[k]))
    n, found = 25, []
    for x, y in positions:
        i, j = int(round(x)), int(round(y))
        if not (n <= i < img.shape[1]-n and n <= j < img.shape[0]-n):
            continue
        s = sub[j-n:j+n+1, i-n:i+n+1]
        if not good[j-n:j+n+1, i-n:i+n+1].all():
            continue
        yy, xx = np.mgrid[-n:n+1, -n:n+1]
        ringv = s[np.hypot(xx, yy) > 0.7*n]
        s = s - np.median(ringv)
        m = _moments(s)
        if m is None or m[3] < 0.8 or m[2] < 1.2:
            continue
        snr = s[n-3:n+4, n-3:n+4].sum() / (7 * g["sky_rms"])
        # a second source in the cutout disqualifies the star
        far = np.hypot(xx, yy) > max(5, 1.8 * m[2])
        if snr < 25 or ndi.gaussian_filter(s, 1)[far].max() > max(
                0.03 * s.max(), 5 * g["sky_rms"] / 3.5):
            continue
        # flat-topped = saturated
        top = np.sort(s.ravel())[-4:]
        flat = top[0] > 0.985 * top[-1] and m[2] > 2
        found.append((m[2], snr, flat, s, m))
    found = [f for f in found if not f[2]]
    if not found:
        return None, "no isolated, unsaturated star found"
    fw = np.array([f[0] for f in found])
    # stars share the smallest size: densest group of similar FWHM
    count = np.array([np.sum(np.abs(fw - f) < 0.07*f) for f in fw])
    f0 = np.median(fw[np.abs(fw - fw[np.argmax(count)]) < 0.07*fw[np.argmax(count)]])
    if (count < 0.6*count.max()).any() and count.max() < 3:
        f0 = fw.min()
    use = sorted((f for f in found if abs(f[0]-f0) < 0.1*f0),
                 key=lambda f: -f[1])[:max_stars]
    stack = np.median([ndi.shift(f[3], (n - f[4][1], n - f[4][0]), order=3)
                       / f[3][n-8:n+9, n-8:n+9].sum() for f in use], 0)
    psf, model = fit_psf(stack, (n, n), f0)
    return psf, dict(n_stars=len(use), fwhm_pix=psf_fwhm(psf), stack=stack,
                     model=model)
