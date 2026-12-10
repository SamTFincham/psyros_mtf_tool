# MTF Tool user guide

Launch tools/launch_mtf_tool.bat from source, or MtfTool.exe from a complete
portable package. Keep the package's config folder beside its executable.

## Import and navigate

Choose **Import Image/Stack** for a grayscale uint8 TIFF image or multi-page
stack. Choose **Import Slice Folder** for matching TIFF files directly inside a
single folder. Each folder file must contain exactly one image. Subfolders
are not searched. RGB, 16-bit, floating-point, mismatched and malformed images
are rejected rather than converted.

For a commissioning scan, select the segment's **stack** folder. Keep the
segment's metadata.json beside it to retain exposure and full scan information.
Files named frame_000_z_101_um.tiff are ordered by numeric frame index, even
when Z decreases. Indices must start at zero and remain consecutive and unique.
Mixing these names with arbitrary TIFF names is rejected.

Other slice folders use natural numeric filename order: slice_2.tif precedes
slice_10.tif. Name files in the intended order when acquisition order is not
encoded. No files outside the selected folder are added automatically.

Commissioning sidecar records are matched by frame index and filename, allowing
copied folders to retain metadata despite paths from another computer. Malformed
or inconsistent sidecars are reported as errors. Without a sidecar, filename
indices cannot reveal a missing final slice.

The **stack** tab displays the original pixels. Use the first, previous, next,
last or index controls to change slices; indices start at zero. The current
filename, recorded Z in micrometres and exposure in milliseconds appear when
available. Unknown Z is shown as unavailable. Commanded scan coordinates are
not independently measured positions.

**file_details** shows selected-page metadata, source identity and conflicts.
Import does not rewrite source images. Failed imports retain the preceding
stack and its mask/results. **Clear** removes the loaded stack and analysis.

## Metadata and Save Slice

TIFF imports retain each page's own metadata and original page index. Embedded
metadata, including explicit unavailable values, takes precedence over filename
fields. Filename concentration remains separate from named analyte concentrations.

**Save Slice** opens a file dialog for the selected original image. Its default
name is `<source-stem>_slice_001.tif`, with a zero-based index padded to at least
three digits. Commissioning folders named stack use the segment name.

V4 slice exports retain the selected page's acquisition record, capture time,
software and unknown fields. MTF Tool adds source-page and export-software
context under mtf_tool_export; repeated MTF Tool exports retain previous context
under previous_export. Earlier Explorer export context remains readable and
is retained. Saving a later page never substitutes page zero's Z or exposure.

V1–V4 assay filenames, unversioned/schema-0/schema-1 metadata, ordinary TIFFs
and commissioning folders remain supported. Filename version and metadata
schema are independent. Legacy exports retain selected-page metadata separately
from the original stack summary. Folder exports retain the chosen slice's
filename, frame index, Z, exposure, sidecar context and TIFF metadata.

Imported historical composite metadata is preserved and can be inspected;
the application does not produce new composite images.

Custom save names and locations are supported. The dialog confirms overwriting
an existing destination. Saving over a loaded source, including a hard-link
alias, is blocked.

## MTF analysis

Use **MTF Mask** to set object-plane sampling, generate the target grid and align
the edge regions. One mask applies across all slices. **Calculate MTF** measures
every region on every original slice.

**MTF Results**, **MTF Image**, **Best MTF** and **Best Z** share the selected
slice and frequency. Best values use only usable measurements. If coordinates
are incomplete, the Z views explicitly use slice indices.

Follow the [MTF user guide](mtf_user_guide.md) for alignment, interpretation,
mask JSON files and PNG/CSV exports. The [calculation guide](mtf_robust_calculation.md)
describes the active engine and quality criteria.
