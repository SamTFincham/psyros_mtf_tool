# MTF user guide

Open **tools/launch_mtf_tool.bat** to run the source application,
or **MtfTool.exe** in a portable release.

## 1. Load and align

1. Choose **Import Image/Stack** for a TIFF, or **Import Slice Folder** for
   separate slices. For a commissioning scan, select the segment's **stack**
   folder. Images must be matching grayscale 8-bit TIFFs.
2. Open **MTF Mask** and check **Sampling (µm/pixel)**: the object-plane size of
   one image pixel. Use the calibration for the captured images; binning is
   assumed to be 1.
3. Set the visible **Rows** and **Columns**, **Square side (µm)** and
   **Grid pitch (µm)**. Pitch is centre-to-centre spacing. **Angle** rotates
   each square clockwise; it does not rotate the grid.
4. Set **Edge coverage (%)** to choose the central portion of each edge and
   **Region width (px)** to set the crop width across it. Select
   **Generate / update mask**.
5. Choose **Place first centre…**, then click the first square's centre.
   Use **Drag whole mask**, the one-pixel arrow buttons or X/Y fields to align.
   Turn off toolbar Pan/Zoom before placing or dragging.
6. Scroll through slices to check alignment. One mask applies to the whole
   stack. Keep each rectangle on its intended edge; regions outside the image
   cannot be calculated.

Region names identify a square's one-based row, column and side, for example
**R2C3:left**. Slice indices start at zero.

**Save JSON…** and **Load JSON…** store or restore calibration, geometry and
placement. Startup settings come from **config/mtf/default_mtf_mask.json**.
Save to that file to change the next launch's defaults; named presets leave it
unchanged. Existing Explorer MTF mask JSON files remain compatible.

## 2. Calculate and inspect

Select **Calculate MTF**. Progress appears in **MTF Results**, and navigation
remains available. Every region is attempted on every original slice.
**Cancel** stops the calculation and discards its partial results.

**Object-plane frequency (lp/mm)** starts at 1000. Enter a frequency and select
**Update values** or press Enter. The views update from retained curves.

| View | Use |
| --- | --- |
| **MTF Results → MTF vs Z** | Select multiple edges to compare their curves. **All** and **Clear** change the selection. Click a measured point to select its slice. |
| **MTF Results → Table** | Read values and calculation status for the selected slice. |
| **MTF Image** | See each edge's value on the current image. Click a region to toggle its curve selection. |
| **Best MTF** | Four colour-mapped grids show the highest usable finite MTF across the stack, separately for Left, Right, Top and Bottom edges. Click a cell to select its best slice. |
| **Best Z** | Four matching grids show the recorded Z position in µm at each edge's highest usable MTF. If Z is incomplete or unavailable, the grids explicitly show zero-based slice indices. Click a cell to select that slice. |

All views share the selected slice and frequency. Missing results appear as
**—**; the table gives the reason. Plots use recorded Z in µm when every slice
has a usable coordinate; otherwise the entire plot uses **Slice index**.
Repeated Z coordinates remain separate measurements. Best-value ties select
the earliest original slice.

Each calculation is **usable**, **unreliable** or **failed**. Unreliable curves
remain available for inspection, but cannot win Best MTF or Best Z. Their raw
values appear as **×** markers in plots and with **\*** on image annotations;
the table explains the quality failure. If every measurement for an edge is
unreliable, failed or unavailable at the frequency, its Best cells show **—**.
Low MTF alone does not make a result unreliable. For a cropped transition,
recenter or widen the region and calculate again; crops are not adjusted
automatically. Nearly equal focus peaks may still exchange places after small
mask adjustments.

Best MTF and Best Z each arrange their four grids in a 2 × 2 layout, with
Left/Right above Top/Bottom. Each grid follows the mask's configured rows and
columns: R1C1 is at the top left, rows run down and columns run right. Cells
show numeric values; grey **—** cells have no usable result. All four grids
on a tab share one colour scale spanning their available values. The scale
updates with frequency or results; a constant value has a single colour-bar
tick. MTF values are ratios, displayed to three decimal places without
clipping values outside 0–1.

These grids always include all edges and slices, regardless of curve selection
or the current slice. Hover over a cell for its MTF and best source location;
click it, then open **stack** or **MTF Image** to inspect the selected slice.
Use the toolbar to zoom dense grids or save the four-grid figure.

Mask edits or successful source reloads clear results and require recalculation.
Results also disappear when the app closes. Mask JSON files do not contain
analysis results. For formulas and interpretation, see
[MTF fitting and measurement quality](mtf_robust_calculation.md).

## 3. Export

After calculation, use the two buttons in **MTF Results** and choose an output
folder. Each operation creates a new dated subfolder, preserving previous
exports. It includes **all squares and slices**, regardless of the plot's
current selection or zoom. Any frequency still being edited is applied first.

- **Export square plots…** saves one PNG per square, such as **R1C1.png**.
  Each graph contains top, bottom, left and right curves at the selected
  frequency, with a legend and labelled axes. All PNGs in the batch use the
  same axis limits; missing or unreliable values leave gaps in the usable
  curves, and raw unreliable values are marked with crosses.
- **Export analysis CSVs…** saves the following pair:

| File | Contents |
| --- | --- |
| **mtf_scores.csv** | One row per edge/slice: source file and page, original slice index, recorded Z, square/edge ID, crop bounds, calibration, requested frequency, raw MTF, calculation status/error, quality/reasons, fit diagnostics, algorithm/quality versions and mask settings. **best_eligible** indicates whether the sample can compete; **is_best_slice** marks the slice shown by Best Z. |
| **mtf_curves.csv** | One row per stored frequency sample: slice/region ID, sample index, frequency in cycles/pixel and object-plane lp/mm, and MTF. Join to the scores using slice index and region ID. |

CSV values retain numerical precision; missing numbers are blank, while measured
zeros remain zero. Failed calculations appear in scores and have no curve rows.
Crop upper bounds are excluded, as in image slicing. Mask coverage is a fraction
(0.75 means 75%). Text that could be read as a spreadsheet formula is prefixed
with an apostrophe. Large curve files may exceed a spreadsheet application's
row limit; the CSV itself is not truncated.

Navigation and frequency changes remain available during export. The files use
the results and frequency captured when export started. **Cancel**, a mask/source
change or closing the app stops export; any partial files remain in its folder.
Check **export_status.txt**: **COMPLETE** means the batch finished;
**INCOMPLETE** means it was interrupted or failed. Start a fresh export to retry.
