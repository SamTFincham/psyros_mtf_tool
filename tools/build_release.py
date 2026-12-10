"""Build and check a portable Windows package using the project environment.

Each run uses new directories and retains previous releases and build logs.
The application config is copied beside the executable, never embedded in it.

Author: Sam Fincham
Created: 2026-09-14
Last Modified: 2026-12-10
"""

from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import uuid
from zipfile import ZIP_DEFLATED, ZipFile


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ENV = REPO_ROOT / "environments" / "codex-psyros_mtf_tool"
RELEASE_CONFIG_FILES = (
    "mtf/default_mtf_mask.json",
)


def check_environment():
    """Reject the legacy Conda OpenCV build that embeds machine-local paths."""

    if Path(sys.prefix).resolve() != PROJECT_ENV.resolve():
        raise RuntimeError(
            f"Build with the Python interpreter in {PROJECT_ENV}"
        )
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError("A Windows x64 Python environment is required.")
    if metadata.version("opencv-python") != "4.10.0.84":
        raise RuntimeError(
            "Restore opencv-python==4.10.0.84 from environment.yml."
        )
    for record in (PROJECT_ENV / "conda-meta").glob("*.json"):
        package = json.loads(record.read_text(encoding="utf-8"))
        if package["name"] in {"opencv", "py-opencv", "libopencv"}:
            raise RuntimeError(
                "Conda OpenCV is unsupported; use the pinned wheel."
            )
        if package["name"] == "libblas" and "openblas" not in package["build"]:
            raise RuntimeError(
                "Restore the OpenBLAS variant from environment.yml."
            )
    import cv2

    native = Path(cv2._native.__file__).resolve()
    if native.parent != Path(cv2.__file__).resolve().parent:
        raise RuntimeError(
            f"Unexpected OpenCV native extension layout: {native}"
        )
    subprocess.run([sys.executable, "-I", "-m", "pip", "check"], check=True)


def check_archive(executable: Path):
    """Inspect the executable and OpenCV's embedded loader paths."""

    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(str(executable))
    modules = archive.open_embedded_archive("PYZ.pyz").toc
    if any(name.startswith("psyros_algorithms.image_stitching") for name in modules):
        raise RuntimeError("The executable must not bundle the stitching modules.")
    names = {name.replace("\\", "/"): name for name in archive.toc}
    for required in ("cv2/cv2.pyd", "cv2/config.py", "cv2/config-3.py"):
        if required not in names:
            raise RuntimeError(f"Missing bundled dependency: {required}")
    if any(name.startswith("config/") for name in names):
        raise RuntimeError("Application configuration must remain external.")
    for name in ("cv2/config.py", "cv2/config-3.py"):
        source = archive.extract(names[name]).decode("utf-8")
        if re.search(r"[A-Za-z]:[/\\]", source):
            raise RuntimeError(f"Machine-local OpenCV path embedded in {name}")


def check_relocated_package(package: Path, work: Path):
    """Run the executable in another folder with a minimal environment."""

    relocated = work / "relocated application"
    shutil.copytree(package, relocated)
    checks = work / "checks"
    checks.mkdir()
    environment = {
        key: value for key, value in os.environ.items()
        if key.upper() in {
            "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE",
            "USERPROFILE", "APPDATA", "LOCALAPPDATA",
        }
    }
    system_root = Path(os.environ["SystemRoot"])
    environment["PATH"] = os.pathsep.join(
        [str(system_root / "System32"), str(system_root)]
    )
    temp = checks / "temp"
    temp.mkdir()
    environment.update(TEMP=str(temp), TMP=str(temp), MPLCONFIGDIR=str(checks))
    config = relocated / "config" / "mtf" / "default_mtf_mask.json"
    expected_config = json.loads(config.read_text(encoding="utf-8"))
    expected_config["settings"]["sampling_um"] = 0.13
    config.write_text(
        json.dumps(expected_config, indent=2), encoding="utf-8"
    )
    executable = relocated / "MtfTool.exe"
    report_path = checks / "smoke.json"
    result = subprocess.run(
        [str(executable), "--self-test", str(report_path)],
        cwd=checks, env=environment, timeout=120,
        capture_output=True, text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if not report_path.is_file():
        raise RuntimeError(
            f"Packaged check did not write a report: {result.stderr}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if result.returncode or not report.get("passed"):
        raise RuntimeError(f"Packaged check failed: {report}")
    if report["mask_settings"] != expected_config["settings"]:
        raise RuntimeError("Packaged application ignored the external config.")

    # An invalid external default must be reported, not silently replaced by
    # an embedded copy. This also confirms the check propagates failures.
    config.write_text("invalid json", encoding="utf-8")
    failure_report = checks / "invalid-config.json"
    result = subprocess.run(
        [str(executable), "--self-test", str(failure_report)],
        cwd=checks, env=environment, timeout=120,
        capture_output=True, text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    failure = json.loads(failure_report.read_text(encoding="utf-8"))
    if result.returncode == 0 or failure.get("passed"):
        raise RuntimeError("Invalid external configuration was not rejected.")
    if "JSONDecodeError" not in failure.get("error", ""):
        raise RuntimeError(f"Unexpected invalid-config failure: {failure}")
    print(f"Relocated package checks passed. Reports: {checks}", flush=True)


def write_hashes(package: Path):
    """Record checksums for every delivered file except the checksum list."""

    lines = []
    for path in sorted(package.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(package).as_posix()}")
    (package / "SHA256SUMS.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    """Only publish a new local ZIP after the executable passes its checks."""

    check_environment()
    version_file = REPO_ROOT / "support" / "version.py"
    version = runpy.run_path(str(version_file))["__version__"]
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Build a release from a committed checkout with a matching version tag."
        ) from exc
    source_dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
    ).strip())
    if source_dirty:
        raise RuntimeError("Build a release from a clean tagged checkout.")
    try:
        tagged_commit = subprocess.check_output(
            ["git", "rev-parse", f"refs/tags/v{version}^{{}}"],
            cwd=REPO_ROOT, text=True, stderr=subprocess.PIPE,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"The release tag v{version} is missing.") from exc
    if tagged_commit != source_commit:
        raise RuntimeError(f"HEAD must match the release tag v{version}.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    build_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
    work = REPO_ROOT / "build" / "pyinstaller" / build_id
    work.mkdir(parents=True)
    package_name = f"MtfTool-v{version}-Windows-x64"
    package = work / "dist" / package_name
    config_dir = package / "config"
    config_dir.mkdir(parents=True)
    for filename in RELEASE_CONFIG_FILES:
        destination = config_dir / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "config" / filename, destination)
    command = [
        sys.executable, "-I", "-m", "PyInstaller",
        "--noconfirm", "--onefile", "--windowed", "--noupx",
        "--name", "MtfTool", "--paths", str(REPO_ROOT),
        "--distpath", str(package), "--workpath", str(work / "work"),
        "--specpath", str(work), "--hidden-import", "cv2",
        "--collect-submodules", "cv2",
        # TIFF codecs load their native extensions dynamically.
        "--collect-submodules", "imagecodecs",
        "--copy-metadata", "psyros-algorithms",
        "--exclude-module", "psyros_algorithms.image_stitching",
        str(REPO_ROOT / "tools" / "frozen_entrypoint.py"),
    ]
    log_path = work / "build.log"
    environment = dict(os.environ)
    environment["PYINSTALLER_CONFIG_DIR"] = str(work / "cache")
    environment["MPLCONFIGDIR"] = str(work / "matplotlib")
    print(f"Building executable. Log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command, cwd=REPO_ROOT, env=environment, stdout=log, stderr=log
        )
    if result.returncode:
        raise RuntimeError(
            f"PyInstaller failed ({result.returncode}). See {log_path}"
        )
    log = log_path.read_text(encoding="utf-8")
    if "Library not found:" in log:
        raise RuntimeError(f"Unresolved native dependencies. See {log_path}")
    check_archive(package / "MtfTool.exe")
    shutil.copy2(
        REPO_ROOT / "docs" / "release" / "README.md", package / "README.md"
    )
    for name in (
        "mtf_tool_user_guide.md",
        "mtf_user_guide.md",
        "mtf_robust_calculation.md",
        "mtf_calculation_explained.md",
        "mtf_calculation_explained.docx",
    ):
        guide = Path("docs/guides") / name
        (package / guide.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / guide, package / guide)
    (package / "VERSION").write_text(version + "\n", encoding="utf-8")
    build_info = {
        "application_version": version, "source_commit": source_commit,
        "source_dirty": source_dirty, "built_at_utc": stamp,
        "included_config_files": RELEASE_CONFIG_FILES,
        "python": sys.version, "packages": {
            name: metadata.version(name) for name in (
                "opencv-python", "numpy", "pyinstaller",
                "pyinstaller-hooks-contrib", "psyros-algorithms",
            )
        },
    }
    (package / "BUILD_INFO.json").write_text(
        json.dumps(build_info, indent=2), encoding="utf-8"
    )
    check_relocated_package(package, work)
    write_hashes(package)
    releases = REPO_ROOT / "build" / "releases" / build_id
    releases.mkdir(parents=True)
    delivered = releases / package_name
    shutil.copytree(package, delivered)
    archive = releases / f"{package_name}.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as zipped:
        for path in sorted(delivered.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(releases))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="utf-8"
    )
    print(f"Build complete: {archive}", flush=True)


if __name__ == "__main__":
    main()
