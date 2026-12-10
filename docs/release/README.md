# Psyros MTF Tool

Portable Windows x64 application for inspecting grayscale uint8 TIFF stacks
and measuring slanted-edge MTF on their original slices.

## Start

Extract the complete ZIP into a writable folder, keep config beside MtfTool.exe,
and open MtfTool.exe. Python, Conda and OpenCV do not need separate installation.

1. Select **Import Image/Stack** or **Import Slice Folder**.
2. Inspect **stack** and **file_details**.
3. Align the calibrated mask in **MTF Mask**, then select **Calculate MTF**.
4. Review **MTF Results**, **MTF Image**, **Best MTF** and **Best Z**.
5. Export MTF PNG/CSV results or use **Save Slice** for the selected image.

Only matching grayscale 8-bit TIFF images are supported. Import errors retain
the preceding stack and results. Use the segment's stack folder for commissioning
scans and keep metadata.json beside it.

## Guides and defaults

- [Application guide](docs/guides/mtf_tool_user_guide.md): import, navigation,
  metadata and selected-slice TIFF export.
- [MTF guide](docs/guides/mtf_user_guide.md): masks, views and analysis exports.
- [MTF fitting and measurement quality](docs/guides/mtf_robust_calculation.md):
  the active robust-edge-1 engine and edge-quality-1 criteria.

Startup settings come from config/mtf/default_mtf_mask.json.
Use **Save JSON…** and **Load JSON…** for named masks. Retain personal presets
when updating the application, and check sampling against the captured images.
Existing Explorer MTF mask JSON files remain compatible.

## Package checks

VERSION identifies the application version. BUILD_INFO.json records source and
dependency versions. SHA256SUMS.txt covers the packaged files; the separate
.zip.sha256 file covers the ZIP.

For an explicit check on another Windows PC, run from a writable folder:

~~~powershell
Start-Process -FilePath '.\MtfTool.exe' `
    -ArgumentList '--self-test', '.\package-check.json' -WindowStyle Hidden -Wait
Get-Content '.\package-check.json'
~~~

This writes a report, synthetic TIFFs and MTF exports, then closes automatically.
Keep the full package and its external configuration together.
