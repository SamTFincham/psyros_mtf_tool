# MTF fitting and measurement quality

The source application uses the `robust-edge-1` calculation and
`edge-quality-1` quality criteria. Every supplied edge region is attempted on
every original slice. A calculated curve can be **usable** or **unreliable**;
a **failed** calculation has no curve. Best MTF and Best Z consider only usable
measurements with a finite value at the requested frequency.

## Edge location and fitting

Crop bounds are integer, half-open coordinates in the original image. Crops
outside the image fail without being clipped or moved. The mask supplies the
edge direction and expected angle. Horizontal edges are transposed for the
calculation; images are not rotated or resampled.

For edge location only, a separate floating-point copy is averaged over nine
rows and five columns, with smaller filters for very small crops. The medians
of the leftmost and rightmost eighths establish polarity, contrast and the
midpoint intensity. Each row's midpoint crossing is interpolated between
pixels. When several crossings exist, the expected mask slope and pooled
profile guide the choice.

A straight line is fitted through these positions using iteratively weighted
least squares. Tukey weights reduce the influence of blemishes and displaced
crossings; the residual scale is based on the median absolute deviation. The
mask angle guides location but does not replace the measured angle. Exported
fit angles use `atan(dx/dy)` for vertical edges and `atan(dy/dx)` after
transposing horizontal edges, so their sign can differ from the square angle.
If the
crop is shortened to retain whole subpixel phase cycles, the location and fit
are recomputed and quality is assessed on that final crop.

## Curve calculation

The original, unfiltered pixel intensities are grouped by perpendicular
distance from the fitted line into quarter-pixel ESF bins. Empty bins are
interpolated for the raw curve; their occupancy is checked separately. Ends
with fewer than half the median occupied-bin count are trimmed. The profile
is oriented from dark to bright.

Central differences of the ESF produce the LSF. A Hamming window is centred
on its absolute-weighted centre, then the magnitude of its Fourier transform
is divided by its zero-frequency response. The central-difference response
is corrected using `sinc(2 f / 4)`; samples where that correction is at most
0.1 remain unavailable. Pixel-aperture response is retained. Intensities are
assumed linear; no gamma or dark-level correction is applied.

Object-plane frequency is converted using
`cycles/pixel = lp/mm × sampling_um_per_pixel / 1000`. Values are interpolated
between adjacent finite samples, without extrapolation or filling missing
neighbours. Responses are not clamped to 0–1. Quarter-pixel ESF bins do not
raise the native image Nyquist frequency of 0.5 cycles/pixel.

## Quality criteria

Quality is assessed once per curve and does not depend on its score at the
requested frequency, its slice index, or neighbouring edges' Best Z values.
A curve is unreliable if any of the following applies:

| Check | Rejection criterion |
| --- | --- |
| Mask agreement | Measured angle differs from the expected oriented angle by more than 2°. |
| Straight-edge support | Fewer than 75% of retained rows support the fit, or inlier RMS residual exceeds 1.5 pixels. |
| Contrast and noise | Contrast-to-noise ratio is below 10. Noise is estimated robustly from second differences along rows. |
| Transition containment | The fitted line comes within 5 pixels of a crop side, or either ESF tail changes by more than 5% of the estimated contrast between its outer two tenth-length segments. |
| Subpixel sampling | The final line spans fewer than two phase cycles, or fewer than 95% of retained ESF bins are occupied before interpolation. |
| Normalization | Absolute signed sum of the windowed LSF is less than half its absolute-value sum. |

These criteria flag crop and fit limitations; they are not a measurement of
focus confidence. Low MTF alone is acceptable. A broad but contained edge can
remain usable, while a cropped transition may need a wider or better centred
region. The application does not adjust crops automatically.

## Best Z, display and export

Best Z is the original slice with the highest usable finite MTF at the selected
frequency. Exact ties use the earliest original slice. An edge with no eligible
sample has no Best MTF or Best Z; an unreliable finite value is never used as
a fallback. Changing frequency reuses both the stored curves and their quality.

Raw unreliable values remain visible as crosses in plots and with an asterisk
on image annotations. The table gives the reason. CSV scores retain raw MTF,
quality, reasons, eligibility, fit diagnostics and algorithm/quality versions;
full curves remain exportable. Calculation failure and unavailable frequency
are recorded separately from measurement quality.

Small changes to a mask can change the selected slice when nearby focus peaks
are nearly equal. Different Z spacing and acquisition conditions also affect
comparisons. Quality filtering does not establish repeatability, physical
focus truth or standards conformity. Review crop placement, the usable focus
curve and scan coverage when interpreting Best Z.

The [original worked calculation](mtf_calculation_explained.md) and its
[illustrated Word edition](mtf_calculation_explained.docx) preserve numerical
examples from the earlier row-centroid engine. Their fitting steps and numeric
results do not describe this revised algorithm. The ESF/LSF and frequency
formulas provide background to the retained curve calculation.
