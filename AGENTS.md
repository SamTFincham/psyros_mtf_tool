# Psyros MTF Tool guidance

This project is a Windows desktop application for inspecting grayscale TIFF
stacks and measuring slanted-edge MTF.

- Preserve source pixels, recorded slice order, per-slice metadata and original
  page identity. Reject unsupported image types rather than silently converting
  them.
- Keep mask configuration, MTF calculation, quality reporting, Best MTF and
  Best Z behaviour consistent across the views and analysis exports.
- Support MTF PNG/CSV exports and selected-slice TIFF saving. Image stitching,
  stitcher settings and stitched-image generation/export are outside the scope
  of this application.
- Read README.md when present and the local STATUS.md before work. Maintain a
  compact recovery snapshot in STATUS.md and keep it untracked and locally
  ignored.
- Use environments/codex-psyros_mtf_tool/python.exe. Create it with Conda from
  environments/environment.yml; keep the pinned image I/O and numerical versions.
- Launch with tools/launch_mtf_tool.bat or the project interpreter and app.py.
  Headless checks are python -m pytest and python -m pip check with that
  interpreter. pytest.ini limits collection to tests/mtf_tool.
- The source entry point is app.py; MTF code is in support/mtf*.py. OpenCV is
  required for the viewport. psyros-algorithms supplies TIFF/filename/metadata
  I/O; do not import its image_stitching module.
- Preserve the existing mask JSON format identifier and legacy slice-export
  metadata compatibility. Retain historical input metadata when saving a slice.
- GUI smoke checks are separate from headless tests. The release helper is
  tools/build_mtf_tool.bat and requires a clean matching version tag.
