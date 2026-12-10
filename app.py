# -*- coding: utf-8 -*-
"""
MTF Tool

Inspect original TIFF slices and calculate slanted-edge MTF across a stack.

Author: Sam Fincham
Created: Unknown
Last Modified: 2026-12-10
"""

from __future__ import annotations

from copy import deepcopy
from importlib import metadata
import subprocess
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

if getattr(sys, "frozen", False):
    APP_DIR = Path(sys.executable).resolve().parent
else:
    APP_DIR = Path(__file__).resolve().parent

from psyros_algorithms.image_io import (
    IMAGE_ROLE_STACK_SLICE,
    ImageIoException,
    load_tiff_stack,
    save_tiff_image,
)
from support.slice_folder import load_slice_folder
from support.mtf_mask_gui import MtfMaskView
from support.mtf_analysis import AnalysisInput
from support.mtf_results_gui import MtfResultsView
from support.mtf_image_gui import MtfImageView
from support.mtf_best_gui import MtfBestView
from support.image_view import ViewportImage
from support.export_metadata import (
    attach_export_context, detail_fields,
    file_slice_records, format_measurement, measurement,
)

# User settings travel with the executable, outside its temporary bundle.
CONFIG_DIR = APP_DIR / "config"
MTF_CONFIG_DIR = CONFIG_DIR / "mtf"
GRAYSCALE_DISPLAY_MIN = 0
GRAYSCALE_DISPLAY_MAX = 255


def _load_app_version() -> str:
    try:
        from support.version import __version__

        return __version__
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--always", "--dirty"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _load_algorithm_version() -> str:
    try:
        import psyros_algorithms

        version = getattr(psyros_algorithms, "__version__", None)
        if version:
            return str(version)
    except Exception:
        pass

    try:
        return metadata.version("psyros-algorithms")
    except Exception:
        return "unknown"


def _format_display_version(version: str) -> str:
    if version == "unknown" or version.startswith("v"):
        return version
    return f"v{version}"


APP_VERSION = _load_app_version()
ALGORITHM_VERSION = _load_algorithm_version()
ROOT_TITLE = (
    f"MTF Tool {_format_display_version(APP_VERSION)} "
    f"(psyros-algorithms {_format_display_version(ALGORITHM_VERSION)})"
)


def _load_stack_result(file_path: Path):
    """Load one TIFF image or stack with shared image I/O validation."""

    try:
        return load_tiff_stack(file_path)
    except ImageIoException as exc:
        raise ValueError(str(exc)) from exc


def _load_stack(file_path: Path) -> list[np.ndarray]:
    """Return validated stack images for tests and non-GUI helpers."""

    return list(_load_stack_result(file_path).images)


class MtfToolApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title(ROOT_TITLE)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.stack_images = []
        self.stack_index = 0
        self.last_file_path = None
        self.source_kind = "file"
        self.slice_metadata = ()
        self.stack_metadata = {}
        self.stack_file_name = None
        self.stack_file_path = None
        self.stack_shape = None
        self.stack_dtype = None

        self._build_ui()

    def _build_ui(self):
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.grid(row=0, column=0, sticky="nsew", padx=6, pady=(6, 0))

        self._build_stack_tab()
        self._build_details_tab()

        self.mtf_mask_view = MtfMaskView(
            self.notebook, on_index=self._set_stack_index,
            index_var=self.stack_index_var, total_var=self.stack_total_var,
            details_var=self.slice_details_var,
            config_dir=MTF_CONFIG_DIR, check_export_path=self._check_export_path,
            on_change=self._invalidate_mtf_results, on_calculate=self._calculate_mtf,
        )
        self.notebook.add(self.mtf_mask_view, text="MTF Mask")
        self.mtf_results_view = MtfResultsView(
            self.notebook, get_input=self._mtf_analysis_input, get_index=lambda: self.stack_index,
            on_index=self._set_stack_index,
            index_var=self.stack_index_var, total_var=self.stack_total_var,
            details_var=self.slice_details_var,
            on_change=self._mtf_presentation_changed,
        )
        self.notebook.add(self.mtf_results_view, text="MTF Results")
        self.mtf_image_view = MtfImageView(
            self.notebook, results=self.mtf_results_view, get_index=lambda: self.stack_index,
            on_index=self._set_stack_index, index_var=self.stack_index_var,
            total_var=self.stack_total_var, details_var=self.slice_details_var,
        )
        self.notebook.add(self.mtf_image_view, text="MTF Image")
        self.mtf_best_view = MtfBestView(
            self.notebook, results=self.mtf_results_view, metric="mtf",
            on_index=self._set_stack_index, details_var=self.slice_details_var,
        )
        self.notebook.add(self.mtf_best_view, text="Best MTF")
        self.mtf_best_z_view = MtfBestView(
            self.notebook, results=self.mtf_results_view, metric="z",
            on_index=self._set_stack_index, details_var=self.slice_details_var,
        )
        self.notebook.add(self.mtf_best_z_view, text="Best Z")
        self._dirty_slice_tabs = set()
        self._slice_refresh_id = None
        self.notebook.bind("<<NotebookTabChanged>>", self._queue_slice_refresh)

        button_row = tk.Frame(self.root)
        button_row.grid(row=1, column=0, sticky="ew", padx=6, pady=(4, 2))

        btn_import = tk.Button(button_row, text="Import Image/Stack", command=self.import_stack)
        btn_import_folder = tk.Button(
            button_row,
            text="Import Slice Folder",
            command=self.import_slice_folder,
        )
        btn_save_slice = tk.Button(button_row, text="Save Slice", command=self.save_slice)
        btn_clear = tk.Button(button_row, text="Clear", command=self.clear_display)

        btn_import.pack(side=tk.LEFT, padx=(0, 6))
        btn_import_folder.pack(side=tk.LEFT, padx=(0, 6))
        btn_save_slice.pack(side=tk.LEFT, padx=(0, 6))
        btn_clear.pack(side=tk.LEFT, padx=(0, 6))
        self.status_label = tk.Label(self.root, text="No image loaded.", anchor="w")
        self.status_label.grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 4))

        self.progressbar = ttk.Progressbar(
            self.root, orient="horizontal", mode="determinate", length=100
        )
        self.progressbar.grid(row=3, column=0, sticky="ew", padx=6, pady=(0, 6))


    def _build_stack_tab(self):
        tab = ttk.Frame(self.notebook)
        self.stack_tab = tab
        self.notebook.add(tab, text="stack")
        # Only the image area shrinks when the window is resized. Reserving
        # separate rows keeps the toolbar and slice controls visible.
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=1)

        fig = Figure(figsize=(6, 5))
        self.stack_ax = fig.add_subplot(1, 1, 1)
        self.stack_ax.axis("off")
        self.stack_fig = fig
        self.stack_image_artist = None

        self.stack_canvas = FigureCanvasTkAgg(fig, master=tab)
        self.stack_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.stack_toolbar = NavigationToolbar2Tk(
            self.stack_canvas, tab, pack_toolbar=False
        )
        self.stack_toolbar.grid(row=1, column=0, sticky="ew")

        nav = tk.Frame(tab)
        nav.grid(row=2, column=0, sticky="ew", padx=6, pady=(4, 6))
        nav.columnconfigure(0, weight=1)
        nav.columnconfigure(2, weight=1)

        controls = tk.Frame(nav)
        controls.grid(row=0, column=1)

        tk.Button(controls, text="<<", width=4, command=lambda: self._set_stack_index(0)).pack(side=tk.LEFT)
        tk.Button(controls, text="<", width=4, command=lambda: self._step_stack(-1)).pack(side=tk.LEFT, padx=(4, 8))

        self.stack_index_var = tk.StringVar(value="0")
        self.stack_total_var = tk.StringVar(value="0")

        tk.Label(controls, text="Index").pack(side=tk.LEFT)
        self.stack_index_entry = tk.Entry(controls, width=6, textvariable=self.stack_index_var, justify="center")
        self.stack_index_entry.pack(side=tk.LEFT, padx=4)
        tk.Label(controls, text="/").pack(side=tk.LEFT)
        tk.Label(controls, textvariable=self.stack_total_var, width=4).pack(side=tk.LEFT)

        tk.Button(controls, text=">", width=4, command=lambda: self._step_stack(1)).pack(side=tk.LEFT, padx=(8, 4))
        tk.Button(controls, text=">>", width=4, command=lambda: self._set_stack_index(self._stack_count() - 1)).pack(side=tk.LEFT)

        self.stack_index_entry.bind("<Return>", lambda _e: self._jump_to_stack())
        self.stack_index_entry.bind("<FocusOut>", lambda _e: self._jump_to_stack())

        self.slice_details_var = tk.StringVar(value="No slice loaded.")
        details_label = tk.Label(nav, textvariable=self.slice_details_var,
                                wraplength=520, justify=tk.LEFT)
        details_label.grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(4, 0)
        )
        nav.bind("<Configure>", lambda event: details_label.configure(
            wraplength=max(100, event.width - 12)
        ))


    def _build_details_tab(self):
        tab = ttk.Frame(self.notebook)
        self.details_tab = tab
        self.notebook.add(tab, text="file_details")

        table_tree = ttk.Treeview(tab, columns=("Key", "Value"), show="headings")
        table_tree.heading("Key", text="Key")
        table_tree.heading("Value", text="Value")
        table_tree.pack(fill="both", expand=True)

        self.details_tree = table_tree

    def import_stack(self):
        file_path = filedialog.askopenfilename(
            title="Import TIFF Image or Stack",
            filetypes=[("TIFF files", "*.tif;*.tiff")],
        )
        if not file_path:
            return

        self._import_stack_from_path(file_path)

    def import_slice_folder(self):
        """Select one folder containing an image per slice."""

        folder_path = filedialog.askdirectory(
            title="Import TIFF Slice Folder (commissioning: select stack)",
            mustexist=True,
        )
        if folder_path:
            self._import_stack_from_path(
                folder_path, source_kind="slice_folder"
            )

    def _output_stem(self):
        """Give commissioning exports a segment name instead of just stack."""

        path = Path(self.last_file_path)
        if self.source_kind == "slice_folder":
            if path.name.casefold() == "stack":
                return path.parent.name
            return path.name
        return path.stem


    def save_slice(self):
        if not self.stack_images:
            messagebox.showinfo("Save Slice", "No slice image to save.")
            return

        slice_idx = self.stack_index
        initial_name = f"slice_{slice_idx:03d}.tif"
        if self.last_file_path:
            stem = self._output_stem()
            initial_name = f"{stem}_slice_{slice_idx:03d}.tif"

        save_path = filedialog.asksaveasfilename(
            title="Save Current Slice",
            defaultextension=".tif",
            initialfile=initial_name,
            confirmoverwrite=True,
            filetypes=[("TIFF files", "*.tif;*.tiff")],
        )
        if not save_path:
            return

        try:
            self._check_export_path(save_path)
            save_tiff_image(
                self.stack_images[self.stack_index],
                save_path,
                metadata=self._build_slice_metadata(slice_idx),
            )
            self.status_label.config(
                text=f"Saved slice index {slice_idx} to {Path(save_path).name}"
            )
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def _check_export_path(self, save_path):
        """Protect loaded sources, including aliases and hard links."""

        destination = Path(save_path).resolve()
        sources = [record["source_file_path"] for record in self.slice_metadata]
        if self.source_kind == "file" and self.last_file_path:
            sources.append(self.last_file_path)
        for source in sources:
            source = Path(source).resolve()
            if destination == source or (
                destination.exists() and source.exists() and destination.samefile(source)
            ):
                raise ValueError("Choose an export path different from the loaded source files.")

    def _import_stack_from_path(self, file_path: str, *, source_kind: str = "file"):
        """Load either source without processing pixels; retain state on failure."""
        if not file_path:
            return False

        previous_status = self.status_label.cget("text")
        try:
            self._show_loading(True)
            if source_kind == "slice_folder":
                stack_result = load_slice_folder(Path(file_path))
            elif source_kind == "file":
                stack_result = _load_stack_result(Path(file_path))
            else:
                raise ValueError(f"Unsupported source kind: {source_kind}")
            stack = list(stack_result.images)
            records = (deepcopy(stack_result.slice_metadata)
                       if source_kind == "slice_folder"
                       else file_slice_records(stack_result))
            metadata = dict(stack_result.metadata or {})
            if not stack:
                raise ValueError("The source contains no images.")
        except Exception as exc:
            self.status_label.config(text=previous_status)
            messagebox.showerror("Import Error", str(exc))
            return False
        finally:
            self._show_loading(False)

        # Commit the complete validated source together. Failed reads must not
        # clear the previous stack, its mask, or its calculated MTF results.
        self.stack_images = stack
        self.stack_index = 0
        self.stack_image_artist = None
        self.last_file_path = file_path
        self.source_kind = source_kind
        self.slice_metadata = records
        self.stack_metadata = metadata
        self.stack_file_name = stack_result.file_name
        self.stack_file_path = stack_result.file_path
        self.stack_shape = stack[0].shape
        self.stack_dtype = stack[0].dtype
        self._invalidate_mtf_results("Source reloaded. Calculate MTF for the loaded pixels.")
        self._update_stack_view()
        self._update_details_tab()
        self.status_label.config(
            text=f"Loaded {Path(file_path).name} | {len(stack)} slices"
        )
        return True

    def _base_output_metadata(self):
        """Return metadata common to MTF Tool saved outputs."""

        metadata = {
            "source_file_name": self.stack_file_name
            or (Path(self.last_file_path).name if self.last_file_path else None),
            "source_metadata": dict(self.stack_metadata or {}),
            "stack_size": len(self.stack_images),
            "application_name": "MTF Tool",
            "mtf_tool_version": APP_VERSION,
            "psyros_algorithms_version": ALGORITHM_VERSION,
        }
        if self.source_kind == "slice_folder":
            metadata.pop("source_file_name")
            metadata.update(
                source_kind="slice_folder",
                source_folder_name=self.stack_file_name,
                source_folder_path=self.stack_file_path,
            )
        return metadata


    def _export_software(self):
        return {
            "application_name": "MTF Tool",
            "application_version": APP_VERSION,
            "psyros_algorithms_version": ALGORITHM_VERSION,
        }

    def _build_slice_metadata(self, slice_index: int):
        """Return metadata for a saved stack slice export."""

        record = deepcopy(self.slice_metadata[slice_index])
        source = record["source_metadata"]
        if source.get("metadata_schema_version") == 4:
            context = {key: value for key, value in record.items() if key != "source_metadata"}
            context.update(
                operation_type="mtf_slice_export", slice_index=int(slice_index),
                stack_size=len(self.stack_images), software=self._export_software(),
            )
            return attach_export_context(source, context)
        metadata = self._base_output_metadata()
        # Legacy metadata remains usable without decoding the derivative name.
        metadata = {**source, **metadata, **record}
        if self.source_kind == "file":
            metadata["source_stack_metadata"] = deepcopy(self.stack_metadata)
        if self.source_kind == "slice_folder":
            metadata["source_scan_metadata"] = dict(self.stack_metadata)
        metadata.update(
            {
                "image_role": IMAGE_ROLE_STACK_SLICE,
                "operation_type": "mtf_slice_export",
                "slice_index": int(slice_index),
                "stack_index": int(slice_index),
            }
        )
        return metadata


    def _update_stack_view(self):
        self._sync_stack_index_ui()
        self._update_slice_details()
        if not hasattr(self, "notebook"):
            self._draw_stack_slice()
            self._update_mtf_mask_view()
            return
        self._dirty_slice_tabs.update(("stack", "mask", "details", "mtf", "mtf_image"))
        self._queue_slice_refresh()

    def _queue_slice_refresh(self, _event=None):
        if self._slice_refresh_id is None:
            self._slice_refresh_id = self.root.after_idle(self._refresh_visible_slice_tab)

    def _refresh_visible_slice_tab(self):
        self._slice_refresh_id = None
        selected = self.notebook.select()
        for key, widget, refresh in (
            ("stack", self.stack_tab, self._draw_stack_slice),
            ("mask", self.mtf_mask_view, self._update_mtf_mask_view),
            ("details", self.details_tab, self._draw_details_tab),
            ("mtf", getattr(self, "mtf_results_view", None), self._update_mtf_results_view),
            ("mtf_image", getattr(self, "mtf_image_view", None), self._update_mtf_image_view),
            ("mtf_best", getattr(self, "mtf_best_view", None), self._update_mtf_best_view),
            ("mtf_best_z", getattr(self, "mtf_best_z_view", None), self._update_mtf_best_z_view),
        ):
            if selected == str(widget) and key in self._dirty_slice_tabs:
                refresh()
                self._dirty_slice_tabs.discard(key)
                break

    def _draw_stack_slice(self):
        if self.stack_images:
            img = self.stack_images[self.stack_index]
            if self.stack_image_artist is None:
                self.stack_ax.clear()
                self.stack_image_artist = ViewportImage(self.stack_ax)
                self.stack_image_artist.set_source(img)
                self.stack_image_artist.fit()
                if hasattr(self, "stack_toolbar"):
                    self.stack_toolbar.update()
            else:
                self.stack_image_artist.set_source(img)
        else:
            self.stack_ax.clear()
            self.stack_ax.axis("off")
            self.stack_image_artist = None
        self.stack_canvas.draw_idle()

    def _update_mtf_mask_view(self):
        """Keep mask placement bound to a source, not to its selected slice."""
        view = getattr(self, "mtf_mask_view", None)
        if view is None:
            return
        if self.stack_images:
            key = (self.source_kind, str(Path(self.last_file_path).resolve()),
                   len(self.stack_images))
            view.show_slice(self.stack_images[self.stack_index], key)
        else:
            view.show_slice(None, None)

    def _invalidate_mtf_results(self, reason="Mask changed. Calculate again to update results."):
        view = getattr(self, "mtf_results_view", None)
        if view is not None:
            view.invalidate(reason)

    def _update_mtf_results_view(self):
        view = getattr(self, "mtf_results_view", None)
        if view is not None:
            view.show_slice(self.stack_index)

    def _mtf_presentation_changed(self):
        if hasattr(self, "_dirty_slice_tabs"):
            self._dirty_slice_tabs.update(("mtf", "mtf_image", "mtf_best", "mtf_best_z"))
            self._queue_slice_refresh()

    def _update_mtf_image_view(self):
        self._show_mtf_image(getattr(self, "mtf_image_view", None))

    def _update_mtf_best_view(self):
        view = getattr(self, "mtf_best_view", None)
        if view is not None:
            view.refresh()

    def _update_mtf_best_z_view(self):
        view = getattr(self, "mtf_best_z_view", None)
        if view is not None:
            view.refresh()

    def _show_mtf_image(self, view):
        if view is None:
            return
        if self.stack_images:
            key = (self.source_kind, str(Path(self.last_file_path).resolve()), len(self.stack_images))
            view.show_slice(self.stack_images[self.stack_index], key, self.stack_index)
        else:
            view.show_slice(None, None, self.stack_index)

    def _mtf_analysis_input(self):
        if not self.stack_images:
            raise ValueError("Import a stack, then generate and align its mask first.")
        # Bind the mask even if its tab has not yet rendered this source, and
        # apply any visible entry still awaiting its deferred update.
        self._update_mtf_mask_view()
        mask = self.mtf_mask_view
        if mask.mask_state.settings is None:
            raise ValueError("Generate and align the mask in MTF Mask first.")
        if not mask.apply():
            raise ValueError(mask.message.get())
        return AnalysisInput.capture(mask.mask_state.source_key, self.stack_images,
                                     self.slice_metadata, mask.mask_state)

    def _calculate_mtf(self):
        self.notebook.select(self.mtf_results_view)
        self.mtf_results_view.calculate()

    def _update_slice_details(self):
        """Show the current coordinate without inventing one for plain TIFFs."""

        if not self.stack_images:
            self.slice_details_var.set("No slice loaded.")
            return
        record = (
            self.slice_metadata[self.stack_index] if self.slice_metadata else {}
        )
        coordinate = "Z: " + format_measurement(measurement(record, "z"), "µm")
        details = f"Slice {self.stack_index} | {coordinate}"
        exposure = measurement(record, "exposure")
        if exposure is not None:
            details += " | Exposure: " + format_measurement(exposure, "ms")
        if record.get("source_file_name"):
            details += f" | {record['source_file_name']}"
        self.slice_details_var.set(details)

    def _stack_count(self):
        return len(self.stack_images)

    def _sync_stack_index_ui(self):
        count = self._stack_count()
        if count == 0:
            self.stack_index_var.set("0")
            self.stack_total_var.set("0")
        else:
            self.stack_index_var.set(str(self.stack_index))
            self.stack_total_var.set(str(count - 1))

    def _set_stack_index(self, index: int):
        count = self._stack_count()
        if count == 0:
            return
        index = max(0, min(count - 1, int(index)))
        if index == self.stack_index:
            if hasattr(self, "stack_index_var"):
                self._sync_stack_index_ui()
            return
        self.stack_index = index
        self._update_stack_view()
        self._update_details_tab()

    def _step_stack(self, delta: int):
        self._set_stack_index(self.stack_index + delta)

    def _jump_to_stack(self):
        count = self._stack_count()
        if count == 0:
            return
        try:
            value = int(self.stack_index_var.get())
        except Exception:
            self._sync_stack_index_ui()
            return
        self._set_stack_index(value)


    def clear_display(self):
        self.stack_images = []
        self.stack_index = 0
        self.last_file_path = None
        self.source_kind = "file"
        self.slice_metadata = ()
        self.stack_metadata = {}
        self.stack_file_name = None
        self.stack_file_path = None
        self.stack_shape = None
        self.stack_dtype = None
        self.stack_image_artist = None
        self._invalidate_mtf_results("Source cleared. Import a stack and align its mask.")
        self.status_label.config(text="No image loaded.")
        self._update_stack_view()
        self._update_details_tab()

    def on_close(self):
        if getattr(self, "_slice_refresh_id", None) is not None:
            self.root.after_cancel(self._slice_refresh_id)
        self.mtf_mask_view._cancel_pending()
        self.mtf_results_view.close()
        self.root.quit()
        self.root.destroy()

    def run(self):
        self.root.mainloop()

    def _show_loading(self, show: bool, total: int | None = None):
        if show:
            if total is not None:
                self.progressbar.config(mode="determinate", maximum=max(1, int(total)))
                self.progressbar["value"] = 0
            else:
                self.progressbar.config(mode="indeterminate")
                self.progressbar.start(10)
        else:
            self.progressbar.stop()
            self.progressbar.config(mode="determinate")
            self.progressbar["value"] = 0
        self.root.update_idletasks()


    def _update_details_tab(self):
        if hasattr(self, "notebook"):
            self._dirty_slice_tabs.add("details")
            self._queue_slice_refresh()
        else:
            self._draw_details_tab()

    def _draw_details_tab(self):
        for item in self.details_tree.get_children():
            self.details_tree.delete(item)

        def _ins(k, v):
            try:
                self.details_tree.insert("", "end", values=(k, v))
            except Exception:
                self.details_tree.insert("", "end", values=(k, str(v)))

        if not self.last_file_path:
            return

        if self.source_kind == "slice_folder":
            _ins("source_type", "TIFF slice folder")
            _ins("folder_name", self.stack_file_name)
            _ins("folder_path", self.stack_file_path)
            segment = self.stack_metadata.get("segment")
            if isinstance(segment, dict):
                _ins("scan_segment_name", segment.get("name", ""))
        else:
            _ins("file_name", Path(self.last_file_path).name)
            _ins("file_path", self.last_file_path)
        _ins("slice_count", len(self.stack_images))
        _ins("slice_shape", self.stack_shape)
        _ins("slice_dtype", self.stack_dtype)
        if self.slice_metadata:
            _ins("slice_index", self.stack_index)
            record = self.slice_metadata[self.stack_index]
            _ins("metadata_fields", len(record["source_metadata"]))
            for key, value in detail_fields(record).items():
                _ins(key, value)
            for key in (
                "source_file_name", "source_file_path", "source_frame_index",
                "source_page_index", "z_position_um", "exposure_ms",
            ):
                if key in record:
                    _ins(key, record[key])


def run_app():
    app = MtfToolApp()
    app.run()


if __name__ == "__main__":
    run_app()
