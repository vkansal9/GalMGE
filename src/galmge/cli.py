"""Command line: galmge "NGC 151" --band i"""
import argparse
import json


def main(argv=None):
    a = argparse.ArgumentParser("galmge", description="MGE fit for any galaxy type")
    a.add_argument("image", help="FITS file, or a galaxy name to download")
    a.add_argument("--model", default="auto")
    a.add_argument("--band", default="i", help="for downloads: g, r, i or z")
    a.add_argument("--size", type=float, default=8, help="download size [arcmin]")
    a.add_argument("--ext", type=int)
    a.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"))
    a.add_argument("--radec", type=float, nargs=2, metavar=("RA", "DEC"))
    a.add_argument("--mask", help="FITS mask, non-zero = bad")
    a.add_argument("--exclude", type=float, nargs=3, action="append", default=[],
                   metavar=("X", "Y", "R"), help="circular mask, repeatable")
    a.add_argument("--psf-fwhm", type=float, help="arcsec")
    a.add_argument("--sky", type=float)
    a.add_argument("--sky-rms", type=float)
    a.add_argument("--r-max", type=float, help="fit radius [pixels]")
    a.add_argument("--scale", type=float, help="arcsec per pixel")
    a.add_argument("--zp", type=float, help="magnitude zero point")
    a.add_argument("--bar-length", type=float, help="bar half-length [pixels]")
    a.add_argument("--detail", type=float, default=0.10)
    a.add_argument("--out", help="prefix of the output files")
    o = vars(a.parse_args(argv))
    image, out = o.pop("image"), o.pop("out")
    import matplotlib
    matplotlib.use("Agg")
    from .api import fit_galaxy
    r = fit_galaxy(image, **o)
    files = r.save(out)
    print(json.dumps(r.summary(), indent=2))
    print("Saved:", ", ".join(files))


if __name__ == "__main__":
    main()
