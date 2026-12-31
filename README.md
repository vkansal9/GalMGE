# GalMGE

Multi-Gaussian Expansion (MGE) photometry for ellipticals, S0s, barred and unbarred spirals, edge-on and irregular galaxies.

## Install

    pip install galmge

## Use

```python
from galmge import fit_galaxy

r = fit_galaxy("NGC 151", band="i")            # downloads from the Legacy Surveys
r = fit_galaxy("image.fits", zp=22.5)          # or your own image
r = fit_galaxy("image.fits", model="barred-spiral", center=(512, 498),
               psf_fwhm=1.1, exclude=[(700, 610, 40)])

r.plot(); r.summary(); r.save("ngc151")
surf, sigma, q, min_inc = r.jam_table(sun_mag=4.52, extinction=0.05)
```

Give `sun_mag` (absolute AB magnitude of the Sun) and `extinction` for your own band, the numbers above are only an example.

Command line: `galmge "NGC 151" --band i --out ngc151`

If DR10 has a gap in the galaxy, `galmge` switches to DR9 and tells you. DR9 has no i band, so i becomes z: check `r.source` or the plot title for the image used, and use the magnitude of the Sun and extinction for *that* band. Choose the image yourself with `survey=` (`"dr10"`, `"dr9-south"`, `"dr9-north"`) and `band=`.


## Models

| `model=` | For | Components |
|---|---|---|
| `elliptical` | ellipticals | axis ratio and angle vary with radius |
| `disc` (`s0`) | S0s, smooth discs | bulge + disc |
| `barred` | SB0 | bulge + disc + bar |
| `spiral` | unbarred spirals | bulge + disc + free layer |
| `barred-spiral` | barred spirals | bulge + disc + bar + free layer |
| `edge-on`, `edge-on+detail` | edge-on discs | thin disc + large round bulge/halo (+ free layer) |
| `irregular` | irregulars, mergers | smooth body + free layer |
| `auto` | unknown | tries several, keeps the simplest good one |

The *free layer* is a lattice of ~1000 small non-negative Gaussians. It describes arms, rings and clumps but has no physical meaning by itself.

## Always check

1. **The plot.** Neighbours are masked automatically (white). If one is missed, read its position from the plot axes: `exclude_arcsec=[(x, y, radius)]`. Also possible: `exclude=` in pixels, or `mask=`.
2. **The sky.** If the galaxy fills the image you get a warning: pass `sky=`.
3. **The model name is the best description of the light, not a morphological classification.** Set `model=` yourself when you know the type.
4. **`pitch_angle.reliable`** in the summary. Do not quote a pitch angle if false.
5. **`bar.size_at_limit`**: if true, the bar length is set by the program. Give `bar_length=` (pixels).

## Limits

- Dust lanes in edge-on galaxies are not modelled.
- Galaxies hardly larger than the PSF give only size and overall shape.
- Saturated nuclei must be masked.
- The Gaussians are fitted with a circular PSF.
- No statistical errors: vary `sky`, `r_max` and the PSF to see the changes.
- For dynamics (JAM) use `jam_table()` or `*_axisymmetric.csv`, never the bar or the free layer. An axisymmetric model is a poor description of strong bars.

## Output of `save()`

`_gaussians.csv` (chosen model), `_axisymmetric.csv` (bulge + disc, one PA),
`_summary.json`, `_model.fits` (model, data, residual, components), `_plot.png`.
Angles: `pa_image` is counter-clockwise from +x, `pa_north` is East of North.

## Tests

    pip install pytest && pytest tests

Method: Emsellem et al. 1994; Cappellari 2002, MNRAS 333, 400.
