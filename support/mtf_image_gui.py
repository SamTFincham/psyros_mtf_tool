"""Original stack images with sampled per-edge MTF values and shared selection."""

import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from support.image_view import ViewportImage
from support.mtf_plot import MtfValueOverlay


class MtfImageView(ttk.Frame):
    def __init__(self, parent, *, results, get_index, on_index, index_var, total_var, details_var):
        super().__init__(parent, padding=6)
        self.results = results
        self.get_index, self.on_index = get_index, on_index
        self.index_var = index_var
        self._source_key = None
        self._press = None
        self.summary = tk.StringVar(value=self._summary(results.presentation))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        frequency_row = ttk.Frame(self)
        frequency_row.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        ttk.Label(frequency_row, text="Object-plane frequency (lp/mm)").pack(side="left", padx=(0, 6))
        self.frequency_entry = ttk.Entry(frequency_row, textvariable=results.frequency_var, width=10)
        self.frequency_entry.pack(side="left")
        self.frequency_entry.bind("<Return>", lambda _event: results.apply_frequency())
        self.frequency_button = ttk.Button(frequency_row, text="Update values", command=results.apply_frequency)
        self.frequency_button.pack(side="left", padx=6)
        self.message_label = ttk.Label(self, textvariable=results.message, wraplength=500, justify="left")
        self.message_label.grid(row=1, column=0, sticky="ew", pady=(0, 3))

        figure = Figure(figsize=(5, 3.5))
        figure.subplots_adjust(left=.02, right=.98, bottom=.02, top=.98)
        self.ax = figure.add_subplot()
        self.canvas = FigureCanvasTkAgg(figure, master=self)
        self.canvas.get_tk_widget().configure(width=1, height=1)
        self.canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew")
        self.image_artist = ViewportImage(self.ax)
        self.overlay = self._create_overlay()
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.grid(row=3, column=0, sticky="ew")
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("button_release_event", self._on_release)

        nav = ttk.Frame(self)
        nav.grid(row=4, column=0, pady=5)
        for column, (label, command) in enumerate((
            ("<<", lambda: on_index(0)), ("<", lambda: self._step(-1)),
        )):
            ttk.Button(nav, text=label, width=3, command=command).grid(row=0, column=column, padx=1)
        ttk.Label(nav, text="Slice").grid(row=0, column=2, padx=4)
        self.index_entry = ttk.Entry(nav, textvariable=index_var, width=6, justify="center")
        self.index_entry.grid(row=0, column=3)
        self.index_entry.bind("<Return>", lambda _event: self._jump())
        self.index_entry.bind("<FocusOut>", lambda _event: self._jump())
        ttk.Label(nav, text="/").grid(row=0, column=4, padx=4)
        ttk.Label(nav, textvariable=total_var, width=4).grid(row=0, column=5)
        ttk.Button(nav, text=">", width=3, command=lambda: self._step(1)).grid(row=0, column=6, padx=1)
        ttk.Button(nav, text=">>", width=3, command=lambda: on_index(int(total_var.get()))).grid(
            row=0, column=7, padx=1)
        self.details_label = ttk.Label(self, textvariable=details_var, wraplength=500, justify="left")
        self.details_label.grid(row=5, column=0, sticky="ew")
        self.summary_label = ttk.Label(self, textvariable=self.summary, wraplength=500, justify="left")
        self.summary_label.grid(row=6, column=0, sticky="ew", pady=(3, 0))
        self.bind("<Configure>", self._resize)

    def _resize(self, event):
        for label in (self.message_label, self.details_label, self.summary_label):
            label.configure(wraplength=max(200, event.width - 12))

    def _create_overlay(self):
        return MtfValueOverlay(self.ax)

    def _summary(self, presentation):
        if presentation.result is None:
            return "Calculate MTF in MTF Mask or MTF Results to show edge values."
        return (f"MTF ratio at {presentation.frequency_lpmm:g} object-plane lp/mm · "
                f"{len(presentation.selected)} edges selected. * = unreliable; excluded from Best Z. "
                "Click an edge region to toggle its plot.")

    def _step(self, delta):
        self.on_index(self.get_index() + delta)

    def _jump(self):
        try:
            index = int(self.index_var.get())
        except ValueError:
            self.index_var.set(str(self.get_index()))
            return
        self.on_index(index)

    def show_slice(self, image, source_key, index):
        old = self.image_artist.source
        reset = source_key != self._source_key or old is None or (image is not None and old.shape != image.shape)
        self.image_artist.set_source(image)
        self._source_key = source_key
        if image is not None and reset:
            self.image_artist.fit()
            self.toolbar.update()
        presentation = self.results.presentation
        if image is None:
            self.overlay.clear()
        else:
            self.overlay.draw(presentation, index, image.shape)
        self.summary.set(self._summary(presentation))
        self.canvas.draw_idle()

    def _on_press(self, event):
        self._press = None
        if event.button == 1 and event.inaxes is self.ax and not self.toolbar.mode:
            self._press = (event.x, event.y)

    def _on_release(self, event):
        press, self._press = self._press, None
        if (press is None or event.button != 1 or event.inaxes is not self.ax or self.toolbar.mode
                or (event.x - press[0]) ** 2 + (event.y - press[1]) ** 2 > 25):
            return
        identifier = self.results.presentation.region_at(event.xdata, event.ydata)
        if identifier is not None:
            self._select_region(identifier)

    def _select_region(self, identifier):
        self.results.toggle_edge(identifier)
