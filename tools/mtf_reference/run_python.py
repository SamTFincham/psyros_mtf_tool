"""Run the pinned author Python RC headlessly, without installing dependencies.

Run as a separate process. The optional trace observes function returns; it
does not replace numerical functions. This runner never produces MATLAB data.
"""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import types
import warnings

import numpy as np

from .common import (FIXTURES, HERE, PROFILE, load_inputs, pack_array,
                     pixels_sha256, sample_curve, sha256, verify_sources, write_json)


def load_reference(cache_directory):
    verify_sources()
    os.environ["MPLCONFIGDIR"] = str(Path(cache_directory).resolve())
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import tkinter as tk

    blocked = []

    def forbidden(*args, **kwargs):
        blocked.append("GUI or spreadsheet export")
        raise RuntimeError("GUI and spreadsheet export are disabled in the reference runner.")

    # Upstream imports Excel export eagerly, but never calls it with io=1.
    # Use an explicit failing guard instead of adding an openpyxl dependency.
    exporter = types.ModuleType("results5")
    exporter.results5 = forbidden
    sys.modules["results5"] = exporter
    plt.figure = forbidden
    tk.Tk = forbidden
    sys.path.insert(0, str(HERE / "vendor/python"))
    import sfrmat5
    return sfrmat5, blocked, matplotlib.__version__


def observer(trace):
    """Capture selected upstream intermediates without changing execution."""
    source = (HERE / "vendor/python").resolve()
    observed_names = {"findedge2", "project2", "cent", "sfrmat5"}

    def profile(frame, event, result):
        if event != "return" or result is None:
            return
        if frame.f_code.co_name not in observed_names:
            return
        if Path(frame.f_code.co_filename).parent.resolve() != source:
            return
        name, values = frame.f_code.co_name, frame.f_locals
        if name == "findedge2":
            trace.setdefault("fits", []).append({
                "order": int(values["nn"]), "centroids": pack_array(values["cent"]),
                "coefficients": pack_array(result[0])})
        elif name == "project2":
            start, length = values["start_idx"], values["nn"]
            trace["projection"] = {
                "esf_before_zero_value_interpolation": pack_array(result[0]),
                "counts_after_empty_bin_repair": pack_array(values["barray"][0, start:start + length]),
                "sums_after_empty_bin_repair": pack_array(values["barray"][1, start:start + length]),
                "empty_bins_repaired": int(values["nz"])}
        elif name == "cent" and frame.f_back.f_code.co_name == "sfrmat5":
            trace["lsf_centring"] = {
                "before": pack_array(values["a"]), "after": pack_array(result),
                "input_centre": pack_array(values["center"])}
        elif name == "sfrmat5":
            trace["final"] = {
                "reference_rotated_after_mask_orientation": bool(values["rflag"]),
                "cropped_shape": list(values["a"].shape),
                "linear_fit": pack_array(values["fitme1"]),
                "window": pack_array(values["win"]),
                "windowed_lsf_after_upstream_scale": pack_array(values["c"]),
                "fft_magnitude": pack_array(values["temp"]),
                "derivative_correction": pack_array(values["dcorr"]),
                "fft_dc": pack_array(values["dc"]),
                "zero_dc_replaced_by_zero_curve": not bool(values["dc"] > 1e-15)}

    return profile


def run_case(module, case, pixels, *, capture_trace=True):
    original = pixels_sha256(pixels)
    canonical = pixels if case["edge_is_vertical"] else pixels.T
    record = {
        "id": case["id"], "pixels_sha256": original,
        "reference_input_sha256": pixels_sha256(canonical),
        "mask_transposed_input": not case["edge_is_vertical"],
        "trace": {}, "flags": [],
    }
    log = io.StringIO()
    previous_profile = sys.getprofile()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(log):
        warnings.simplefilter("always")
        try:
            if capture_trace:
                sys.setprofile(observer(record["trace"]))
            result = module.sfrmat5(a=canonical, **PROFILE)
            status, dat, efficiency, sfr50, fitme, esf, nbin, del2 = result
            record.update(outcome="returned", status=int(status), dat=pack_array(dat),
                          efficiency=pack_array(efficiency), sfr50=pack_array(sfr50),
                          fit=pack_array(fitme), esf=pack_array(esf), nbin=int(nbin),
                          del2=pack_array(del2))
            record["sample_1000_lpmm"] = sample_curve(
                dat, case["frequency_lpmm"] * case["sampling_um"] / 1000)
            if not np.isfinite(dat).all():
                record["flags"].append("nonfinite_curve_samples")
        except Exception as exc:
            record.update(outcome="exception", error_type=type(exc).__name__, error=str(exc),
                          sample_1000_lpmm=None)
        finally:
            sys.setprofile(previous_profile)
        record["warnings"] = sorted(set(f"{w.category.__name__}: {w.message}" for w in caught))
    record["stdout"] = log.getvalue()
    final = record["trace"].get("final", {})
    if final.get("reference_rotated_after_mask_orientation"):
        record["flags"].append("orientation_disagrees_with_mask")
    if final.get("zero_dc_replaced_by_zero_curve"):
        record["flags"].append("upstream_undefined_response_replaced_by_zeros")
    if pixels_sha256(pixels) != original:
        raise RuntimeError(f"Reference changed the input pixels for {case['id']}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--case", action="append", dest="cases")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a fresh path to preserve the baseline.")
    lock = verify_sources()
    _, cases = load_inputs(args.fixtures)
    if args.cases:
        unknown = set(args.cases) - {case["id"] for case, _ in cases}
        if unknown:
            parser.error(f"Unknown cases: {sorted(unknown)}")
        cases = [(case, pixels) for case, pixels in cases if case["id"] in args.cases]
    module, blocked, matplotlib_version = load_reference(args.output.parent / "matplotlib-cache")
    records = []
    for case, pixels in cases:
        records.append(run_case(module, case, pixels, capture_trace=not args.no_trace))
        if blocked:
            raise RuntimeError("Reference attempted a forbidden GUI/export operation.")
        print(f"{case['id']}: {records[-1]['outcome']}", flush=True)
    bundle = {
        "schema_version": 1, "reference_kind": "author_python_release_candidate",
        "matlab_executed": False, "matlab_parity_verified": False,
        "source_archive_sha256": lock["references"]["python"]["archive_sha256"],
        "inputs_manifest_sha256": sha256(args.fixtures / "inputs.json"),
        "runner_sha256": sha256(__file__),
        "profile": PROFILE, "trace_enabled": not args.no_trace,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "matplotlib": matplotlib_version, "system": platform.system(),
                    "machine": platform.machine()},
        "io_adapter": "results5 Excel exporter replaced by a raising guard; no numerical replacements",
        "blocked_io_calls": blocked, "cases": records,
    }
    write_json(args.output, bundle)
    print(json.dumps({"cases": len(records), "returned": sum(r["outcome"] == "returned" for r in records),
                      "exceptions": sum(r["outcome"] == "exception" for r in records),
                      "output": str(args.output), "matlab_parity_verified": False}))


if __name__ == "__main__":
    main()
