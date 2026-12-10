"""MTF mask setup and native-pixel overlay, sharing the app's slice selection."""

import math
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle
import matplotlib.patheffects as pe

from support.mtf_mask import MaskSettings, MaskState
from support.mtf_mask_config import DEFAULT_MASK_FILE, config_document, load_mask_config, save_mask_config
from support.image_view import ViewportImage
from support.overlay_cache import OverlayCache


class MaskOverlay:
    """Update artists without changing image pixels or the current zoom."""

    def __init__(self, ax):
        self.ax = ax
        self.outlines, self.rectangles, self.labels = [], [], []
        self.cache = OverlayCache(ax, lambda: self.outlines + self.rectangles + self.labels)
        self._squares = None
        self._show_labels = None

    def clear(self):
        for artist in self.outlines + self.rectangles + self.labels:
            artist.remove()
        self.outlines, self.rectangles, self.labels = [], [], []
        self._squares = None
        self.cache.invalidate()

    def draw(self, squares, show_labels=True):
        if squares is self._squares and show_labels == self._show_labels:
            return
        if len(self.outlines) != len(squares):
            self.clear()
            for square in squares:
                patch = Polygon(square.vertices, closed=True, fill=False,
                                edgecolor="white", linewidth=0.7, alpha=0.7)
                self.ax.add_patch(patch)
                self.outlines.append(patch)
                for region in square.regions:
                    rect = Rectangle((0, 0), 1, 1, fill=False, linewidth=1.1)
                    self.ax.add_patch(rect)
                    self.rectangles.append(rect)
                    label = self.ax.text(
                        0, 0, region.identifier, fontsize=7, clip_on=True,
                        path_effects=[pe.withStroke(linewidth=2, foreground="black")],
                    )
                    self.labels.append(label)
            for artist in self.outlines + self.rectangles + self.labels:
                artist.set_animated(True)
        k = 0
        for outline, square in zip(self.outlines, squares):
            outline.set_xy(square.vertices)
            for region in square.regions:
                x0, y0, x1, y1 = region.bounds
                color = "#3ee3e8"
                self.rectangles[k].set_bounds(x0 - 0.5, y0 - 0.5, x1 - x0, y1 - y0)
                self.rectangles[k].set_edgecolor(color)
                self.rectangles[k].set_linestyle("-")
                self.labels[k].set_position((x0, y0 - 2))
                self.labels[k].set_text(region.identifier)
                self.labels[k].set_color(color)
                self.labels[k].set_visible(show_labels)
                k += 1
        self._squares, self._show_labels = squares, show_labels
        self.cache.invalidate()


class MtfMaskView(ttk.Frame):
    FIELDS = (
        ("sampling_um", "Sampling (µm/pixel)", ""),
        ("rows", "Rows", "1"),
        ("columns", "Columns", "1"),
        ("side_um", "Square side (µm)", ""),
        ("pitch_um", "Grid pitch (µm)", ""),
        ("angle_deg", "Angle (° clockwise)", "5"),
        ("coverage", "Edge coverage (%)", "70"),
        ("region_width_px", "Region width (px)", "50"),
        ("x", "First centre X (px)", "0"),
        ("y", "First centre Y (px)", "0"),
    )

    def __init__(self, parent, *, on_index, index_var, total_var, details_var,
                 config_dir, check_export_path, on_change=None, on_calculate=None):
        super().__init__(parent)
        self.on_index = on_index
        self.index_var, self.total_var = index_var, total_var
        self.config_dir = Path(config_dir)
        self.check_export_path = check_export_path
        self.on_change = on_change
        self._rendered_mask_state = None
        self.mask_state = MaskState()
        self.image_artist = None
        self._last_index = 0
        self._editing = False
        self._apply_after = None
        self._drag_start = None
        self._placing = False
        self._preserve_position_next_source = False
        self.fields = {}
        self.entries = {}
        self.message = tk.StringVar(value="Enter the target dimensions and sampling, then generate a mask.")
        self.summary = tk.StringVar(value="Import an image or stack to set up its mask.")
        self.drag_enabled = tk.BooleanVar(value=True)
        self.labels_visible = tk.BooleanVar(value=True)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

        left = ttk.Frame(self, padding=(6, 4))
        left.grid(row=0, column=0, sticky="ns")
        left.rowconfigure(0, weight=1)
        self.controls_canvas = tk.Canvas(left, width=235, height=160, highlightthickness=0)
        self.controls_canvas.grid(row=0, column=0, sticky="ns")
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=self.controls_canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.controls_canvas.configure(yscrollcommand=scrollbar.set)
        form = ttk.Frame(self.controls_canvas, padding=(0, 0, 5, 5))
        form_id = self.controls_canvas.create_window((0, 0), window=form, anchor="nw")
        form.bind("<Configure>", lambda _e: self.controls_canvas.configure(
            scrollregion=self.controls_canvas.bbox("all")))
        self.controls_canvas.bind("<Configure>", lambda e: self.controls_canvas.itemconfigure(
            form_id, width=e.width))
        ttk.Label(form, text="Target and regions", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 5))
        for row, (key, label, initial) in enumerate(self.FIELDS, start=1):
            var = tk.StringVar(value=initial)
            self.fields[key] = var
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=3)
            entry = ttk.Entry(form, textvariable=var, width=8)
            entry.grid(row=row, column=1, sticky="ew", pady=3)
            self.entries[key] = entry
            entry.bind("<Return>", lambda _e: self.apply())
            var.trace_add("write", self._field_changed)
        r = len(self.FIELDS) + 1
        ttk.Label(form, text="Pitch is centre-to-centre in both axes.\nX increases right; Y increases down.",
                  wraplength=225, justify="left").grid(row=r, column=0, columnspan=2, sticky="w", pady=6)
        self.place_button = ttk.Button(form, text="Place first centre…", command=self.start_placing)
        self.place_button.grid(row=r + 1, column=0, columnspan=2, sticky="ew", pady=3)
        ttk.Checkbutton(form, text="Drag whole mask", variable=self.drag_enabled).grid(
            row=r + 2, column=0, columnspan=2, sticky="w")
        nudges = ttk.Frame(form)
        nudges.grid(row=r + 3, column=0, columnspan=2, pady=5)
        self.nudge_buttons = {}
        for i, (label, dx, dy) in enumerate((("←", -1, 0), ("↑", 0, -1), ("↓", 0, 1), ("→", 1, 0))):
            button = ttk.Button(nudges, text=label, width=4, command=lambda x=dx, y=dy: self.nudge(x, y))
            button.grid(row=0, column=i, padx=1)
            self.nudge_buttons[label] = button
        ttk.Label(form, text="Nudge by 1 image pixel").grid(row=r + 4, column=0, columnspan=2)
        ttk.Checkbutton(form, text="Show region labels", variable=self.labels_visible,
                        command=self._render).grid(row=r + 5, column=0, columnspan=2, sticky="w", pady=6)
        # Scroll only this panel, without binding wheel events across the app.
        def wheel(event):
            self.controls_canvas.yview_scroll(-int(event.delta / 120), "units")
            return "break"
        def bind_wheel(widget):
            widget.bind("<MouseWheel>", wheel)
            for child in widget.winfo_children():
                bind_wheel(child)
        bind_wheel(form)
        self.controls_canvas.bind("<MouseWheel>", wheel)
        self.generate_button = ttk.Button(left, text="Generate / update mask", command=self.apply)
        self.generate_button.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 4))
        self.calculate_button = ttk.Button(left, text="Calculate MTF", command=on_calculate)
        self.calculate_button.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        configs = ttk.Frame(left)
        configs.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        configs.columnconfigure((0, 1), weight=1)
        self.load_button = ttk.Button(configs, text="Load JSON…", command=self.load_config)
        self.load_button.grid(row=0, column=0, sticky="ew", padx=(0, 2))
        self.save_button = ttk.Button(configs, text="Save JSON…", command=self.save_config)
        self.save_button.grid(row=0, column=1, sticky="ew", padx=(2, 0))
        ttk.Label(left, textvariable=self.message, wraplength=235, justify="left").grid(
            row=4, column=0, columnspan=2, sticky="ew")

        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        fig = Figure(figsize=(4.8, 3.4))
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
        self.ax = fig.add_subplot()
        self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(fig, master=right)
        self.canvas.get_tk_widget().configure(width=1, height=1)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.overlay = MaskOverlay(self.ax)
        self.toolbar = NavigationToolbar2Tk(self.canvas, right, pack_toolbar=False)
        self.toolbar.grid(row=1, column=0, sticky="ew")
        nav = ttk.Frame(right)
        nav.grid(row=2, column=0, sticky="ew", pady=3)
        nav.columnconfigure(0, weight=1)
        nav.columnconfigure(2, weight=1)
        buttons = ttk.Frame(nav)
        buttons.grid(row=0, column=1)
        for i, (label, command) in enumerate((
            ("<<", lambda: on_index(0)),
            ("<", lambda: self._step(-1)),
        )):
            ttk.Button(buttons, text=label, width=3, command=command).grid(row=0, column=i, padx=1)
        ttk.Label(buttons, text="Slice").grid(row=0, column=2, padx=3)
        self.index_entry = ttk.Entry(buttons, textvariable=index_var, width=5, justify="center")
        self.index_entry.grid(row=0, column=3)
        self.index_entry.bind("<Return>", lambda _e: self._jump())
        self.index_entry.bind("<FocusOut>", lambda _e: self._jump())
        ttk.Label(buttons, text="/").grid(row=0, column=4, padx=3)
        ttk.Label(buttons, textvariable=total_var, width=4).grid(row=0, column=5)
        ttk.Button(buttons, text=">", width=3, command=lambda: self._step(1)).grid(row=0, column=6, padx=1)
        ttk.Button(buttons, text=">>", width=3, command=lambda: on_index(int(total_var.get()))).grid(
            row=0, column=7, padx=1)
        self.details_label = ttk.Label(right, textvariable=details_var, wraplength=350, justify="left")
        self.details_label.grid(row=3, column=0, sticky="ew", padx=4, pady=2)
        self.summary_label = ttk.Label(right, textvariable=self.summary, wraplength=350, justify="left")
        self.summary_label.grid(row=4, column=0, sticky="ew", padx=4, pady=(2, 5))
        right.bind("<Configure>", lambda e: self._wrap_labels(e.width))
        for event, callback in (
            ("button_press_event", self._on_press),
            ("motion_notify_event", self._on_motion),
            ("button_release_event", self._on_release),
        ):
            self.canvas.mpl_connect(event, callback)
        self.load_startup_config()

    def _install_settings(self, settings):
        config_document(settings)
        if self.mask_state.image_shape is not None:
            self.mask_state.apply(settings)
        self._cancel_pending()
        self._drag_start = None
        self._placing = False
        self._editing = True
        try:
            for key, _label, _initial in self.FIELDS:
                value = getattr(settings, key)
                self.fields[key].set(str(value * 100 if key == "coverage" else value))
        finally:
            self._editing = False
        self._preserve_position_next_source = self.mask_state.image_shape is None
        self._render()

    def load_startup_config(self):
        path = self.config_dir / DEFAULT_MASK_FILE
        try:
            self._install_settings(load_mask_config(path))
            self.message.set("Startup mask defaults loaded.\nImport a stack to align the mask.")
        except (OSError, ValueError) as exc:
            self.message.set(f"Could not load {DEFAULT_MASK_FILE}: {exc}\nUse Load JSON or enter settings.")

    def load_config(self):
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), initialdir=self.config_dir,
                                         title="Load MTF Mask", filetypes=[("JSON files", "*.json")])
        if not path:
            return
        try:
            self._install_settings(load_mask_config(path))
            self.message.set(f"Loaded {Path(path).name}." +
                             ("\nImport a stack to apply it." if self.mask_state.image_shape is None else ""))
        except (OSError, ValueError) as exc:
            messagebox.showerror("Load Mask Error", str(exc), parent=self.winfo_toplevel())

    def save_config(self):
        try:
            settings = self._read_settings()
            config_document(settings)
        except ValueError as exc:
            messagebox.showerror("Save Mask Error", str(exc), parent=self.winfo_toplevel())
            return
        path = filedialog.asksaveasfilename(
            parent=self.winfo_toplevel(), initialdir=self.config_dir, title="Save MTF Mask",
            initialfile="mtf_mask.json", defaultextension=".json", confirmoverwrite=True,
            filetypes=[("JSON files", "*.json")],
        )
        if not path:
            return
        try:
            self.check_export_path(path)
            save_mask_config(path, settings)
            self.message.set(f"Saved {Path(path).name}.")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Save Mask Error", str(exc), parent=self.winfo_toplevel())

    def _wrap_labels(self, width):
        self.details_label.configure(wraplength=max(150, width - 10))
        self.summary_label.configure(wraplength=max(150, width - 10))

    def _jump(self):
        try:
            index = int(self.index_var.get())
        except ValueError:
            self.index_var.set(str(self._last_index))
            return
        self.on_index(index)

    def _step(self, delta):
        try:
            index = int(self.index_var.get())
        except ValueError:
            index = self._last_index
        self.on_index(index + delta)

    def _cancel_pending(self):
        if self._apply_after is not None:
            self.after_cancel(self._apply_after)
            self._apply_after = None

    def _field_changed(self, *_args):
        if not self._editing and self.mask_state.settings is not None:
            self._notify_change()
            self._cancel_pending()
            self._apply_after = self.after(250, self.apply)

    def _read_settings(self):
        values = {}
        for key, label, _initial in self.FIELDS:
            text = self.fields[key].get().strip()
            try:
                values[key] = int(text) if key in ("rows", "columns") else float(text)
            except ValueError:
                raise ValueError(f"Enter a number for {label}.") from None
        values["coverage"] /= 100
        return MaskSettings(**values)

    def apply(self):
        self._cancel_pending()
        try:
            self.mask_state.apply(self._read_settings())
        except ValueError as exc:
            self.message.set(str(exc) + ("\nLast valid mask retained." if self.mask_state.settings else ""))
            return False
        self.message.set("Drag the mask or edit X/Y.\nCalculate MTF when alignment is ready.")
        self._render()
        return True

    def _write_position(self, x, y):
        self._editing = True
        try:
            # Keep enough precision so a field round-trip never changes a crop.
            self.fields["x"].set(format(x, ".15g"))
            self.fields["y"].set(format(y, ".15g"))
        finally:
            self._editing = False

    def start_placing(self):
        if self.mask_state.image_shape is None:
            self.message.set("Import an image or stack first.")
            return
        self._drag_start = None
        self._placing = True
        self.message.set("Click the first square's centre.\nTurn off toolbar Pan/Zoom first.")

    def nudge(self, dx, dy):
        if self.apply():
            current = self.mask_state.settings
            self.mask_state.move_to(current.x + dx, current.y + dy)
            self._write_position(self.mask_state.settings.x, self.mask_state.settings.y)
            self._render()

    def _can_interact(self, event):
        return (
            not self.toolbar.mode and event.inaxes is self.ax
            and event.xdata is not None and event.ydata is not None
            and math.isfinite(event.xdata) and math.isfinite(event.ydata)
            and self.mask_state.image_shape is not None
        )

    def _on_press(self, event):
        if event.button != 1 or not self._can_interact(event):
            return
        if self._placing:
            self._write_position(event.xdata, event.ydata)
            if self.apply():
                self._placing = False
            return
        if self.drag_enabled.get() and self.mask_state.settings is not None and self.apply():
            current = self.mask_state.settings
            self._drag_start = event.xdata, event.ydata, current.x, current.y

    def _on_motion(self, event):
        if self._drag_start is None:
            return
        if self.toolbar.mode or not self.drag_enabled.get():
            self._drag_start = None
            return
        if not self._can_interact(event):
            return
        px, py, x, y = self._drag_start
        self.mask_state.move_to(x + event.xdata - px, y + event.ydata - py)
        self._write_position(self.mask_state.settings.x, self.mask_state.settings.y)
        self._render()

    def _on_release(self, _event):
        self._drag_start = None

    def _render(self):
        state = (self.mask_state.source_key, self.mask_state.image_shape, self.mask_state.settings)
        if state != getattr(self, "_rendered_mask_state", None):
            self._rendered_mask_state = state
            self._notify_change()
        self.overlay.draw(self.mask_state.squares, self.labels_visible.get())
        regions = [r for square in self.mask_state.squares for r in square.regions]
        if regions:
            self.summary.set(f"{len(regions)} regions | Every region is calculated on every slice.")
        else:
            self.summary.set("Set target geometry and generate a mask. Position applies to every slice.")
        self.canvas.draw_idle()

    def _notify_change(self):
        callback = getattr(self, "on_change", None)
        if callback is not None:
            callback()

    def show_slice(self, image, source_key):
        self._last_index = int(self.index_var.get())
        shape = tuple(image.shape) if image is not None else None
        changed = self.mask_state.bind_source(source_key, shape)
        if changed:
            self._cancel_pending()
            self._drag_start = None
            self._placing = False
            self.overlay.clear()
            if self.image_artist is not None:
                self.image_artist.remove()
                self.image_artist = None
            if shape is not None:
                if getattr(self, "_preserve_position_next_source", False):
                    self._preserve_position_next_source = False
                    self.apply()
                else:
                    self._write_position((shape[1] - 1) / 2, (shape[0] - 1) / 2)
                    self.message.set("Target settings retained.\nGenerate a mask for this stack.")
        if image is None:
            if self.image_artist is not None:
                self.image_artist.remove()
                self.image_artist = None
            self.summary.set("Import an image or stack to set up its mask.")
            self.canvas.draw_idle()
            return
        if self.image_artist is None:
            self.image_artist = ViewportImage(self.ax)
            self.image_artist.set_source(image)
            self.image_artist.fit()
            self.toolbar.update()
        else:
            self.image_artist.set_source(image)
        if changed:
            self._render()
        else:
            self.canvas.draw_idle()
