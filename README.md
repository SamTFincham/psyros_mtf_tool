# Psyros MTF Tool

MTF Tool is a Windows desktop application for inspecting grayscale TIFF stacks
and calculating slanted-edge MTF on the original slices. It includes mask
alignment, measurement-quality reporting, MTF curves, Best MTF and Best Z views,
PNG/CSV analysis exports and selected-slice TIFF saving.

The application uses psyros-algorithms v1.8.0 for TIFF and metadata I/O.
OpenCV supports image display. It does not generate stitched images.

## Environment and launch

Source development requires Windows x64, Conda under
%USERPROFILE%\anaconda3, and Git access to the psyros-algorithms repository.
Create the dedicated environment from the repository root:

~~~powershell
& "$env:USERPROFILE\anaconda3\Scripts\conda.exe" env create `
    --prefix ".\environments\codex-psyros_mtf_tool" `
    --file ".\environments\environment.yml"
~~~

Launch with tools/launch_mtf_tool.bat, or:

~~~powershell
& ".\environments\codex-psyros_mtf_tool\python.exe" app.py
~~~

The environment definition pins Python and the application dependencies.
Use that interpreter explicitly for all checks and builds.

## Usage

1. Choose **Import Image/Stack** for a TIFF image or multi-page stack, or
   **Import Slice Folder** for a folder containing one TIFF per slice.
2. Inspect **stack** and **file_details**. Slice indices are zero-based.
3. Open **MTF Mask** to set calibration, generate the mask and align it to the
   edges. Existing Explorer MTF mask JSON files remain compatible.
4. Select **Calculate MTF**, then inspect **MTF Results**, **MTF Image**,
   **Best MTF** and **Best Z**. Change the object-plane frequency to resample
   the retained curves.
5. Use **Export square plots…** or **Export analysis CSVs…** in MTF Results.
   Use **Save Slice** to save the currently selected original image and metadata.

Input must be grayscale uint8 TIFF data with matching slice shapes. RGB,
16-bit, floating-point and malformed inputs are rejected without conversion.
Import failure retains the previous stack, mask and analysis results.

See the [application guide](docs/guides/mtf_tool_user_guide.md) for input ordering,
metadata and Save Slice, the [MTF guide](docs/guides/mtf_user_guide.md) for masks,
views and analysis exports, and [MTF fitting and measurement quality](docs/guides/mtf_robust_calculation.md)
for the active robust-edge-1 calculation and edge-quality-1 criteria.
The [documentation index](docs/README.md) identifies the historical calculation
examples and isolated reference engines.

## Configuration

Startup MTF settings are in config/mtf/default_mtf_mask.json. **Save JSON…**
and **Load JSON…** store or restore mask geometry, calibration and placement.
Named presets do not change startup defaults; save to the default file to
change the next launch. The optional lab_prototype_mtf_mask.json preset is
provided for explicit loading; confirm its calibration for the input images.

The mask file format retains the z-stack-explorer-mtf-mask identifier for
compatibility. MTF Tool writes its own slice export context under mtf_tool_export
and reads earlier z_stack_explorer_export context.

## Checks

Run from the repository root:

~~~powershell
& ".\environments\codex-psyros_mtf_tool\python.exe" -m pip check
& ".\environments\codex-psyros_mtf_tool\python.exe" -B -m pytest
& ".\environments\codex-psyros_mtf_tool\python.exe" -m compileall -q app.py support tests tools
~~~

The pytest configuration restricts collection to tests/mtf_tool. The suite uses
synthetic inputs and retained MTF reference fixtures; it does not open GUI windows.

These separate checks open and close Tk windows in an interactive desktop
session. They create synthetic inputs and reports in the specified folders:

~~~powershell
& ".\environments\codex-psyros_mtf_tool\python.exe" -m tests.mtf_tool.smoke_startup
& ".\environments\codex-psyros_mtf_tool\python.exe" -m tests.mtf_tool.smoke_stack_navigation
& ".\environments\codex-psyros_mtf_tool\python.exe" -m tests.mtf_tool.smoke_mtf_mask --out .agent-output/mask-desktop
& ".\environments\codex-psyros_mtf_tool\python.exe" -m tests.mtf_tool.smoke_mtf_calculation --out .agent-output/calculation-desktop
& ".\environments\codex-psyros_mtf_tool\python.exe" -m tests.mtf_tool.smoke_mtf_plots --out .agent-output/plots-desktop
~~~

The checks cover both import routes, alignment, small windows, slice navigation,
frequency changes, quality-aware Best MTF/Best Z, cancellation and PNG/CSV exports.

## Portable package build

Version 0.1.0 is the initial development version. A portable release must be
built from a clean committed checkout whose HEAD matches its `v<version>` tag.
The build helper deliberately rejects uncommitted or mismatched source.

Run tools/build_mtf_tool.bat to build with the dedicated environment. The helper
creates unique folders under build/pyinstaller and build/releases, retaining
earlier outputs. It checks native DLL resolution, excludes the stitching module,
and exercises the relocated executable with a minimal Windows PATH.

The ZIP contains an `MtfTool-v<version>-Windows-x64` folder with MtfTool.exe,
config/mtf/default_mtf_mask.json, the packaged README, the application and MTF
guides, VERSION, BUILD_INFO.json and SHA256SUMS.txt. A separate .zip.sha256
records the archive checksum. Only the default mask is included; personal
presets and input data are not release assets.

The package self-test verifies external MTF defaults, LZW TIFF pixels, selected
V4 page metadata, GUI startup, MTF calculation and PNG/CSV exports. An invalid
external mask must produce a failed self-test. Before distributing a release,
also test it on a Windows PC without the development environment. Move completed
release archives and their checksums directly to the user's Downloads folder.

## Repository layout

- app.py: application workflow and GUI entry point
- support/: image display, import metadata, MTF calculation and views
- config/mtf/: editable mask configurations
- tests/mtf_tool/: headless tests, fixtures and explicit GUI checks
- tools/: launch/build helpers and isolated MTF reference tools
- environments/environment.yml: pinned environment definition
- docs/: application guides, calculation explanations and reference-engine notes
