"""Simulated galaxies made from non-Gaussian profiles."""
import numpy as np
from scipy.signal import fftconvolve

FWHM = 4.0


def moffat(d, fwhm=FWHM, beta=3.0):
    a = fwhm / 2 / np.sqrt(2**(1/beta) - 1)
    return (beta-1)/(np.pi*a*a) * (1 + (d/a)**2)**-beta


def make(kind, n=701, sky=100., rms=1., seed=0, stars=25):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n] - n//2 + 0.0

    def ell(q, pa, x0=0, y0=0):
        t = np.radians(pa)
        u = (x-x0)*np.cos(t) + (y-y0)*np.sin(t)
        return u, (-(x-x0)*np.sin(t) + (y-y0)*np.cos(t)) / q
    u, v = ell(.65, 30)
    r, phi = np.hypot(u, v) + 1e-6, np.arctan2(v, u)
    disc = 150*np.exp(-r/45)
    bulge = 900*np.exp(-np.hypot(x, y)/6)

    def arms(pitch, amp, m=2):
        ridge = np.log(r/80)/np.tan(np.radians(pitch))
        return disc*amp*np.exp(4*(np.cos(m*(phi-ridge))-1))/(1+np.exp(-(r-45)/5))

    def bar():
        a, b = ell(.38, 80)
        return 130*np.clip(1-(np.abs(a/42)**2.5+np.abs(b/42)**2.5)**.8, 0, None)**1.5
    if kind == "elliptical":            # de Vaucouleurs, twist and changing q
        rr = np.hypot(x, y)
        w = np.clip(np.log(rr/5+1)/np.log(30), 0, 1)
        t, q = np.radians(20+35*w), .85-.2*w
        a = x*np.cos(t)+y*np.sin(t)
        b = -x*np.sin(t)+y*np.cos(t)
        img = 60*np.exp(-7.67*((np.sqrt(q*a*a+b*b/q)/40)**.25-1))
    elif kind == "s0":
        img = disc + bulge
    elif kind == "barred":
        img = disc + bulge + bar()
    elif kind == "spiral":
        img = disc + bulge + arms(20, 1.4)
    elif kind == "barred-spiral":
        img = disc + bulge + bar() + arms(16, 1.4)
    elif kind == "edge-on":
        u, v = ell(1, 25)
        img = 400*np.exp(-np.abs(u)/55)/np.cosh(v/5)**2
        img += 500*np.exp(-np.hypot(u, v/.7)/10)
    elif kind == "irregular":
        img = 40*np.exp(-np.hypot(*ell(.7, 40))/45)
        for _ in range(35):
            a, b = rng.normal(25, 40), rng.normal(10, 30)
            s = rng.uniform(4, 14)
            img += rng.uniform(20, 120)*np.exp(-((x-a)**2+(y-b)**2)/2/s**2)
    elif kind == "small":
        img = 300*np.exp(-np.hypot(*ell(.6, 70))/6)
    yy, xx = np.mgrid[-40:41, -40:41]
    k = moffat(np.hypot(xx, yy))
    img = fftconvolve(img, k/k.sum(), "same")
    for _ in range(stars):
        a, b = rng.uniform(-n/2+10, n/2-10, 2)
        if np.hypot(a, b) > 60:
            img += 10**rng.uniform(2.8, 5)*moffat(np.hypot(x-a, y-b))
    return img + sky + rng.normal(0, rms, img.shape)


KINDS = ("elliptical", "s0", "barred", "spiral", "barred-spiral", "edge-on",
         "irregular", "small")
