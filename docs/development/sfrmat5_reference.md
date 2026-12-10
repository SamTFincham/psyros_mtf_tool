# SFRMAT5 reference baseline

This tooling preserves SFRMAT5 source, synthetic input crops and numerical
outputs for comparing the MTF Tool MTF engine. It is separate from the
application and does not change its calculation, dependencies or mask handling.

**The executed reference is the author's Python release candidate. The MATLAB
source is pinned but has not been executed. MATLAB parity and ISO 12233:2024
conformity have not been established.**

## Reference identity

The sources come from the publisher's [SFRMAT page](http://burnsdigitalimaging.com/software/sfrmat/)
and [MATLAB distribution page](http://burnsdigitalimaging.com/software/sfrmat/iso12233-sfrmat5/).
Selected source files are preserved byte-for-byte, with their licence notices,
under `tools/mtf_reference/vendor`.
`tools/mtf_reference/reference.lock.json` records the download URLs, archive
hashes, individual file hashes and calculation settings. The publisher links
use HTTP; the recorded hashes identify the retrieved content, rather than a
signed publisher release.

| Source | Identity | Use here |
| --- | --- | --- |
| MATLAB SFRMAT5 | v1, main-file header dated 28 February 2023, edition-4 description | Pinned source and a prepared export driver; no executed outputs. |
| Python SFRMAT5 | Publisher-distributed release candidate, main-file header dated 5 May 2026, no release tag | Executed reference, identified by its archive and file hashes. |

The Python archive contains a BSD-3-Clause licence and the original Burns BSD
notice. The MATLAB source retains its headers and the publisher-linked BSD
licence. Example photographs/chart images, macOS metadata and the Python GUI
demo are excluded. No calculation module has been edited. Git attributes in
the reference tooling and fixture folders preserve upstream source and frozen
JSON fixture bytes across Git line-ending conversions.

The reference runner uses the existing repository interpreter, NumPy and
Matplotlib. It imports Tk but creates no windows. The upstream program eagerly
imports its Excel exporter, although non-GUI calculation never calls it. The
runner replaces only that export module with a function that raises if called,
so `openpyxl` is not needed. GUI creation is also guarded. No numerical function
is replaced, and no dependency installation or network access is required to
replay the stored fixtures.

## Inputs and calculation settings

The fixture set contains **24 synthetic grayscale uint8 crops**. It covers both
polarities, horizontal and vertical mask directions, positive and negative
slopes, near-axis and steep edges, different blur widths, subpixel phases,
off-centre and curved edges, noise, clipping, low contrast and degenerate inputs.
It includes a deliberate conflict between the mask direction and the strongest
image transition. No private recorded images are included.

Frozen pixel arrays and their hashes are the authoritative inputs. Each case
records its shape, generating parameters, mask direction and calibration.
Generation is independent of both the application engine and SFRMAT5.

The reference profile is:

- Non-GUI operation, `io=1`.
- Sampling interval `del=1`, giving cycles per image pixel.
- Fifth-order edge fit, `npol=5`.
- Tukey window, `wflag=0`, with alpha 1.
- Grayscale intensities supplied as linear data; no inverse-OECF correction.
- Object-plane sampling of 0.11924764148611074 µm/pixel for the 1000 lp/mm
  comparison, corresponding to 0.11924764148611074 cycles/pixel.

Horizontal mask regions are transposed before calling the reference, matching
the application's indexing convention without resampling. The reference then
performs its own automatic orientation step. Its resulting rotation flag is
recorded. A disagreement with the mask is reported separately; the application
axis is never changed to obtain agreement.

## Stored results

The files in `tests/mtf_tool/fixtures/sfrmat5` contain:

| File | Contents |
| --- | --- |
| `inputs.json` | Case definitions, dimensions, calibration and pixel hashes. |
| `pixels.npz` | Exact input arrays, loaded with pickling disabled. |
| `python_reference.json` | Full reference curves, ESFs, fits, returned status, warnings, failures, runtime versions and intermediate traces. |
| `current_engine_comparison.json` | Pre-upgrade application curves, engine source hash and per-case differences against the Python reference. |

Arrays preserve NaN, positive infinity and negative infinity explicitly. A
missing measurement is not converted to zero. All cases remain in the output,
including exceptions and undefined responses.

Passive tracing records centroid/fitting passes, projection counts and sums
after empty-bin repair, the projected ESF, LSF centring, the window, the scaled
windowed LSF, the FFT magnitude and derivative correction. A replay test compares
every returned numerical value with tracing enabled and disabled.

The current-engine comparison interpolates the application curve onto the
reference grid, without extrapolating or bridging missing samples. It reports
maximum absolute differences through 0.5 cycles/pixel and through the reference
band, plus the difference at 1000 lp/mm. Missing pairs are counted. These are
observed differences, not pass/fail assertions of engine parity. The two engines
currently use different frequency grids and numerical methods.

## Initial observations

The Python reference returned curves for 23 cases and raised a numerical
exception for the single-row case. Four returned cases had zero DC response;
upstream code replaced their undefined responses with zero curves while
returning status 0. Those cases are explicitly flagged. One further case used a
different orientation from the mask.

The comparison records 18 ordinary curve comparisons, two undefined-reference
cases where the application returned a curve, one orientation disagreement and
three cases where the application or reference failed. The latter include the
two constant images, whose reference zero-response flags remain visible.

For example, at 1000 object-plane lp/mm:

| Synthetic fixture | Current application MTF | Python-reference MTF | Absolute difference |
| --- | ---: | ---: | ---: |
| Standard straight edge | 0.81691314 | 0.81663076 | 0.00028238 |
| Curved edge | 0.65831298 | 0.81639572 | 0.15808274 |
| Broad blurred edge with noise | 0.01309778 | 0.01044883 | 0.00264895 |

These figures describe this fixture set. They are not acceptance limits or
measurements of the recorded microscope stack.

## Reference limitations to retain during the upgrade

Source inspection found numerical differences between the pinned Python
candidate and MATLAB distribution. The Python code adds rounding before
projection binning, interpolation of zero-valued ESF samples, replacement of
NaN LSF values, and a zero-DC fallback. Its edge-polarity test also samples a
different number of columns on one side. These details must not silently become
requirements for an ISO-targeted engine merely because they appear in fixtures.

The Python fixtures establish what this pinned Python candidate does. They do
not establish that it reproduces MATLAB on these inputs. A MATLAB run and a
review against the full ISO 12233:2024 text remain separate requirements before
making those claims. In particular, the zero-response fallbacks must not be
copied into the application as valid zero MTF measurements.

## Replay and compare

Run these commands from the repository root. Output paths must be new so an
earlier baseline cannot be overwritten accidentally.

```powershell
& .\environments\codex-psyros_mtf_tool\python.exe -B -m tools.mtf_reference.run_python `
    --output outputs/mtf-reference/python-replay.json

& .\environments\codex-psyros_mtf_tool\python.exe -B -m tools.mtf_reference.compare_current `
    --output outputs/mtf-reference/current-comparison.json
```

`--no-trace` on the reference runner provides the observation-free replay used
by the tests. `--case` can select individual cases for investigation. The normal
comparison requires the complete fixture set and traced orientation/DC fields;
it rejects a changed input manifest or calculation profile.

To regenerate input images for inspection without replacing the frozen files:

```powershell
& .\environments\codex-psyros_mtf_tool\python.exe -B -m tools.mtf_reference.fixture_set `
    --build outputs/mtf-reference/regenerated-inputs
```

The focused checks run entirely in the existing Python environment:

```powershell
& .\environments\codex-psyros_mtf_tool\python.exe -B -m pytest -q tests/mtf_tool/test_sfrmat5_baseline.py
```

Checks cover source/input integrity, deterministic generation, full reference
replay including intermediates, traced/untraced equality, an independent
Gaussian-plus-pixel-aperture sanity check, calibration metadata, non-finite
values, missing pairs, orientation disagreements and MATLAB input export.
Replay tolerances are numerical regression tolerances, not ISO limits.

## Preparing an original MATLAB run

The export driver is supplied for a machine with MATLAB. It has not been
executed here. It checks the pinned source hashes, calls the original
`sfrmat5(1, 1, double(pixels), 5, 0)` function and records its returned arrays and
errors. It does not patch the MATLAB algorithm or assert Python/MATLAB parity.

First export the same native pixel buffers:

```powershell
& .\environments\codex-psyros_mtf_tool\python.exe -B -m tools.mtf_reference.fixture_set `
    --export-matlab outputs/mtf-reference/matlab-inputs.json
```

Then, in a fresh MATLAB process with this repository as its working directory:

```matlab
addpath(fullfile(pwd, 'tools', 'mtf_reference'));
export_matlab( ...
    fullfile(pwd, 'outputs', 'mtf-reference', 'matlab-inputs.json'), ...
    fullfile(pwd, 'outputs', 'mtf-reference', 'matlab-results.json'), ...
    fullfile(pwd, 'tools', 'mtf_reference', 'vendor', 'matlab'));
```

Keep those outputs separately identified as MATLAB results. The current Python
comparison command intentionally rejects a different reference identity; adding
MATLAB result comparison and acceptance criteria requires reviewing the actual
MATLAB outputs first.
