# Separate SFRMAT5-derived MTF engine

The candidate engine is implemented in `support/mtf_sfr.py`. The application
continues to use `support/mtf.py`; importing or testing the candidate does not
replace that calculator. No dependency installation is required.

The numerical implementation uses NumPy and the existing `MtfCurve` result
type. It does not import the reference program, its GUI, spreadsheet exporter
or runtime patches. The existing `support` package initializer imports Tk;
the candidate adds no GUI imports and creates no windows.

## Calculation profile

The fixed profile follows the pinned author's Python SFRMAT5 release candidate:

1. Use the supplied mask direction, transposing horizontal crops without
   resampling. Treat grayscale intensities as linear and retain pixel-aperture
   response.
2. Calculate derivative-weighted row centroids in two passes. Each pass uses
   the reference asymmetric Tukey window with alpha 1 and the 5% window floor.
   Fit a fifth-order polynomial using centred/scaled row coordinates. Use a
   separate linear fit for phase trimming and normal-distance calibration.
3. Retain a whole number of edge phase cycles. Project samples into four bins
   per image pixel, following the reference's decimal rounding, buffer origin
   and sequential count/sum repair for empty bins. Accumulation order matches
   the reference's column-then-row traversal.
4. Differentiate the edge-spread function using the three-point filter. Centre
   the line-spread function on its maximum (averaging tied peak locations),
   shift with zero padding and apply the alpha-1 Tukey window.
5. Scale the windowed profile before the FFT, normalize its magnitude by DC,
   and apply the reference's `fir2fix(n, 3)` derivative correction, capped at 10.
   Return its frequency band using the angle-adjusted sample spacing.
6. Use `MtfCurve.value_at` to interpolate object-plane frequency:
   `cycles/pixel = lp/mm * micrometres_per_image_pixel / 1000`.
   Thus 1000 lp/mm at 0.11924764148611074 micrometres/pixel samples the curve at
   0.11924764148611074 cycles/pixel. No camera-binning factor is applied.

There are no contrast, blur, clipping or fit-residual quality gates. A fixed
fifth-order fit requires at least six rows along the edge. Zero derivative
centroids, insufficient fit rank, empty phase-trimmed data, unrepaired empty
bins and undefined normalization raise calculation errors. The DC threshold
is the reference's `1e-15` after scaling the LSF by its maximum magnitude.

Optional `diagnostics` records immutable intermediate arrays. This does not
change the returned curve; input samples are never modified. Results are not
clamped to one, extrapolated outside the curve or interpolated over missing
samples.

## Deliberate differences from the Python reference

- Mask direction is authoritative. Automatic orientation can measure another
  edge when a region is blurred or contains a stronger perpendicular feature.
- Zero intensity in an occupied bin remains zero. Only empty bins are repaired;
  black pixels are not treated as missing samples.
- Undefined centroids, profiles and normalization produce calculation errors.
  They are not replaced by zero coordinates, zero derivatives or zero curves.

Of the 24 frozen fixtures, 17 support direct agreement checks. The four
undefined reference responses and the single-row input must fail numerically.
The orientation-conflict fixture must retain its mask direction; that selected
edge cannot populate the required profile, so this fixture also fails. The
clipped-edge fixture preserves its 186 occupied zero-intensity ESF bins and has
an intentionally different curve. Adding a constant intensity offset must
leave the candidate's response unchanged.

## Checks and comparison

The tests compare row centroids, polynomial coefficients, repaired bin counts
and sums, ESF, LSF centring, window, FFT and correction against the frozen
reference. Frequency tolerance is absolute `1e-12`; curve tolerance is
`rtol=1e-7, atol=1e-8`. These are numerical comparison tolerances, not ISO limits.
Independent Gaussian-blur/pixel-aperture checks use the existing 0.035 maximum
absolute error through 0.5 cycles/pixel.

From the repository root:

```powershell
& .\environments\codex-psyros_mtf_tool\python.exe -B -m pytest -q `
    tests/mtf_tool/test_mtf_sfr.py tests/mtf_tool/test_sfrmat5_baseline.py

& .\environments\codex-psyros_mtf_tool\python.exe -B -m tools.mtf_reference.compare_candidate `
    --output outputs/mtf-reference/candidate-comparison.json
```

The comparison writes every case, including failures and deliberate
differences, plus source hashes, calibration and runtime versions. It refuses
to overwrite an existing output and returns a nonzero exit code if an
expectation fails. Original fixture files and the pre-upgrade application
comparison remain unchanged.

Application integration, GUI checks and the full recorded-stack comparison
remain separate work. MATLAB agreement and ISO 12233:2024 conformity have not
been established. Upstream copyright and BSD licence notices are preserved in
`support/mtf_sfr_LICENSE.txt`; this is a derived implementation, not a modified
copy of the pinned reference files.
