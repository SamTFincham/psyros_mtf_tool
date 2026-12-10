# How MTF Tool calculates MTF

The calculation starts by reading the original pixels inside each selected
region. It locates the edge, combines the pixel measurements into a brightness
profile, and converts that profile into a frequency-response curve. The same
process runs separately for every region on every original slice.

**Modulation transfer function (MTF)** describes the contrast response at a
particular detail size, relative to the response at zero spatial frequency.
An MTF of 0.5 means half that reference response. One line pair is one complete
bright/dark cycle. MTF is not a percentage of pixels in focus.

This guide describes the active calculation in MTF Tool 1.5.0. It starts
after the regions have been selected and aligned. The twelve steps below follow
the application's calculation order.

## Recorded data used in the examples

The examples use region **R1C6:left** from the recorded slanted-edge scan
`20261203_Slanted Edge_fine_scan_dot_target`, segment
`segment_01_fine_scan_dot_target`. Both crops use columns 3970 to 4070 and rows
141 to 417 of the original image: a rectangle 101 pixels wide and 277 pixels
high. In array notation, the bounds are x = 3970:4071 and y = 141:418, with the
upper bounds excluded. Coordinates and slice indices start at zero.

| Example | Original filename | Recorded Z (µm) | MTF at 1000 lp/mm |
| --- | --- | ---: | ---: |
| Slice 0, broader transition | frame_000_z_12436_um.tiff | 12436 | 0.03432936 |
| Slice 18, sharper transition | frame_018_z_12454_um.tiff | 12454 | 0.21947268 |

Slice 18 has the highest calculated MTF at 1000 lp/mm for this region among the
41 recorded slices. It provides the clearer example for following the
intermediate calculations. Slice 0 retains the worked numerical example used
below. Recorded Z values identify commanded scan positions.

The object-plane sampling is **0.11924764148611074 µm per image pixel**. The
pixels are 8-bit grayscale values from 0 to 255. All measured examples use the
recorded pixels and the application's active calculator.

## 1. Extract and check the crop

Read the rectangular region from the original slice using its selected pixel
boundaries. Check that the region has positive width and height and lies fully
inside the image. An unavailable crop produces a calculation error for that
region; calculation continues for the other regions.

The selected crop supplies the intensities used throughout the calculation.
For this example, it contains 27,977 original pixel values.

## 2. Prepare the pixel array

Convert the intensities to 64-bit floating-point numbers so differences,
averages and subsequent calculations can retain fractional values. A pixel
value of 127 becomes 127.0; its brightness is unchanged. Check that the array
has at least two rows and two columns and that every value is finite.

The mask supplies the edge direction. For a horizontal edge, swap rows and
columns so each calculation row crosses the transition. For a vertical edge,
keep the array as it is. This is a change of indexing, without rotating or
resampling the image. The R1C6:left example uses the vertical-edge direction.

## 3. Determine which side is brighter

Compare the mean intensity in the leftmost third of the oriented crop with the
mean in its rightmost third. This establishes the **polarity**: use +1 when
the right side is brighter and -1 when the left side is brighter. If the means
are equal, the code uses +1.

For slice 18, the left and right means are approximately 153.59 and 13.07.
The polarity is therefore -1. Multiplying the brightness differences by this
sign makes the main bright-to-dark transition positive for edge location.

## 4. Calculate brightness differences across each row

Subtract each pixel from its neighbour, then apply the polarity sign:

$$
D_i = s(I_{i+1} - I_i)
$$

Here, I is the intensity, i is the column index and s is the polarity. Each
difference is positioned halfway between its two pixels. Large differences
show where brightness changes rapidly; small differences show relatively
constant brightness. Noise can produce differences of either sign.

For a simple illustrative row [20, 20, 40, 100, 180, 180] with polarity +1,
the differences are [0, 20, 60, 80, 0]. This short row illustrates the subtraction;
the recorded-data examples use the actual measured intensities.

## 5. Estimate the edge position in each row

Average up to five neighbouring differences and locate the largest result.
This gives an initial estimate of the transition's position. The moving average
is used to find that position; the next calculation uses the unsmoothed
differences.

Centre a **Hamming window** on the estimate. This is a smooth weighting shape
that gives more weight to nearby differences and less to differences farther
away. The location window has a half-width of one quarter of the crop width,
rounded down, with a minimum of eight pixels. Values outside it receive zero
weight.

Multiply the differences by these weights and calculate their weighted centre,
called the **centroid**. This can locate the edge between pixels. A row whose
weighted differences have a non-positive sum has no usable centroid.

In slice 18, crop row 133 has an initial peak at column 43.5 and a weighted
centroid at approximately column 43.532. These are coordinates within the crop.

## 6. Fit and refine a straight line through the edge positions

Fit a straight line through the row centroids:

$$
x_{\mathrm{edge}}(y) = ay + b
$$

Here, y is the row index, a is the edge's sideways movement per row, and b is
its column position at row zero. Centroids more than three standard deviations
from the fitted line can be excluded from the fit. The fit allows up to three
iterations and needs at least two finite centroids.

Repeat the centroid calculation with the Hamming windows centred on the fitted
line, then fit again. This gives the rows a shared estimate of where to look.
Excluding a centroid from the line fit does not itself discard that row's
pixels from the later brightness profile.

As a slanted edge crosses successive rows, its position shifts through
fractions of a pixel. The app may shorten the crop along the edge to retain
whole pixel-phase cycles, then refit. For slice 18, it retains the first
266 of 277 rows. The final line is approximately:

$$
x_{\mathrm{edge}}(y) = -0.09417316y + 56.00399327
$$

## 7. Build the edge spread function

The **edge spread function (ESF)** is one brightness profile across the edge,
formed by combining measurements from the retained rows. First calculate each
pixel's perpendicular distance from the fitted line:

$$
d(x,y) = \frac{x-(ay+b)}{\sqrt{1+a^2}}
$$

Group the original pixel intensities into bins one quarter of a pixel wide,
using the distance rather than the original column number. Average the
intensities in each bin. The slant provides samples at different fractional
positions across the edge, allowing a more finely sampled profile.

Fill empty bins by linear interpolation, using the nearest available value at
an end if necessary. Trim the profile to the first and last bins whose counts
are at least half the median count of the occupied bins. This removes sparsely
populated ends; it does not remove every low-count interior bin. Neither of
the two recorded examples has empty bins before trimming.

Compare the mean of the first and last quarters of the resulting profile. If
it descends from bright to dark, reverse it so the ESF rises from dark to bright.
Slice 18 produces 403 ESF samples; slice 0 produces 406. The broader transition
in slice 0 is visible in this profile.

## 8. Differentiate the ESF to obtain the line spread function

The **line spread function (LSF)** describes how quickly the brightness profile
changes. Calculate a central difference from the ESF samples E:

$$
L_j = \frac{E_{j+1}-E_{j-1}}{2}
$$

Copy the adjacent interior value to each endpoint. The result is expressed
per ESF sample index; the constant scale is removed by the later normalisation.
A sharper transition generally produces a narrower LSF. Recorded noise can
also produce smaller positive and negative fluctuations around the main peak.

## 9. Apply a Hamming window to the LSF

Find the weighted centre of the LSF using the absolute values of its samples.
Centre a Hamming window there, with a half-width equal to the distance to the
farther end of the profile. Multiply the LSF by this window.

This reduces the contribution of the ends before the Fourier transform. It is
a second use of Hamming weighting: step 5 weights row differences to locate
the edge, while this step weights the completed one-dimensional LSF.

## 10. Transform the LSF and normalise its frequency response

Take the Fourier transform of the windowed LSF and retain its magnitude. This
expresses the profile as a response at a set of spatial frequencies. Divide
every magnitude by the magnitude at zero frequency, also called the DC response:

$$
M_{\mathrm{raw}}(f_k) = \frac{|\operatorname{FFT}(wL)_k|}{|\operatorname{FFT}(wL)_0|}
$$

Here, w is the window and k identifies a frequency sample. The response at zero
frequency becomes 1. A zero LSF or zero DC response cannot be normalised and
produces a calculation error.

For N ESF/LSF samples spaced one quarter pixel apart, the frequency samples are:

$$
f_k = \frac{4k}{N}\quad\text{cycles per image pixel}
$$

The app stores the non-negative frequencies. For slice 18, N is 403, giving a
frequency spacing of approximately 0.00992556 cycles per image pixel.

## 11. Correct for the numerical differentiation

The short difference operation in step 8 attenuates higher frequencies. Correct
for that numerical response by dividing the normalised spectrum by:

$$
c(f) = \operatorname{sinc}(f/2)
$$

The final curve is therefore:

$$
M(f) = \frac{M_{\mathrm{raw}}(f)}{\operatorname{sinc}(f/2)}
$$

Here, sinc(u) means sin(πu)/(πu), with sinc(0) = 1. Frequencies at which the
denominator is at most 0.1 are marked missing, avoiding excessive or undefined
division. This corrects the numerical differentiation, not optical blur or
the finite pixel-aperture response.

## 12. Read the MTF at the requested physical frequency

The stored curve uses cycles per image pixel. Convert the requested frequency
F in line pairs per millimetre (lp/mm), using object-plane sampling p in
micrometres per image pixel:

$$
f^* = \frac{Fp}{1000}
$$

With F = 1000 lp/mm and p = 0.11924764148611074 µm/pixel, the target is
0.11924764148611074 cycles per image pixel. One complete bright/dark cycle is
1 µm long at the target, or approximately 8.386 image pixels. One line pair
already represents a complete cycle, so no extra factor of two is required.

If the target matches a stored frequency, use that MTF sample. Otherwise, find
the two surrounding samples and interpolate between them:

$$
M(f^*) = M_1 + \frac{f^*-f_1}{f_2-f_1}(M_2-M_1)
$$

For the original slice 0 example, the surrounding samples are:

| Frequency (cycles/pixel) | Frequency (lp/mm) | Corrected MTF |
| ---: | ---: | ---: |
| 0.118226600985 | 991.437646 | 0.025898630392 |
| 0.128078817734 | 1074.057450 | 0.107248390866 |

The requested frequency lies approximately 10.364% of the way between them.
The calculation is:

$$
M(1000\ \mathrm{lp/mm}) = 0.02589863 + 0.10363561(0.10724839-0.02589863) \approx 0.03432936
$$

The application displays **0.034** after rounding. Repeating the calculation
for slice 18 gives **0.21947268**, displayed as **0.219**. Changing the requested
frequency reads another point on each retained curve; the edge calculation
does not need to run again.

## Interpreting the result

- **Calibration:** Sampling must represent the object plane. Pixels are assumed
  square and binning is assumed to be 1. No additional magnification or binning
  factor is applied.
- **Intensity response:** Intensities are assumed linear. The calculation does
  not apply gamma, dark-level or pixel-aperture correction, or smooth the source
  image before measurement.
- **Missing results:** All supplied regions are attempted without an edge-quality
  screening threshold. Unusable crops and numerical failures remain missing.
  A requested frequency outside the stored curve, or interpolation requiring a
  missing neighbour, also produces a missing value rather than a substituted zero.
- **Curve shape:** Scores are not clamped to 0–1 or forced to decrease with
  frequency. Noise and image processing can produce irregular curves or values
  above 1. A single score should be interpreted with its crop and full curve.
- **Sampling limit:** Quarter-pixel ESF bins do not increase the original image's
  native axis Nyquist frequency of 0.5 cycles per pixel. That is 500/p lp/mm,
  approximately 4193 lp/mm for this calibration. The stored curve extends beyond
  that limit, where aliasing affects interpretation.
- **Best slice:** The highest finite score at the selected frequency identifies
  the app's best slice for that region. A different frequency can select a
  different slice. This is a calculation result, not independent evidence of
  the physical focus position.
- **Status:** Conformity with ISO 12233:2024 has not been established.

## Calculation sources

The active numerical implementation is [support/mtf.py](../../support/mtf.py),
including edge location, line fitting, ESF construction, LSF processing and
frequency interpolation. Region extraction and iteration over the original
slices are implemented in [support/mtf_analysis.py](../../support/mtf_analysis.py).
The example geometry and calibration come from
[config/mtf/default_mtf_mask.json](../../config/mtf/default_mtf_mask.json).
