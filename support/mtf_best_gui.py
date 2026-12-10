"""Best MTF / Best Z tabs with four side grids and shared frequency controls."""

import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from support.mtf_best_plot import MtfBestPlot


class MtfBestView(ttk.Frame):
    def __init__(self, parent, *, results, metric, on_index, details_var):
        super().__init__(parent, padding=6)
        self.results, self.metric = results, metric
        self.summary = tk.StringVar()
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

        figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvasTkAgg(figure, master=self)
        self.canvas.get_tk_widget().configure(width=1, height=1)
        self.canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew")
        self.plot = MtfBestPlot(figure, metric, on_index, lambda: bool(self.toolbar.mode))
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.grid(row=3, column=0, sticky="ew")
        self.canvas.mpl_connect("resize_event", self._reset_navigation)
        self.details_label = ttk.Label(self, textvariable=details_var, wraplength=500, justify="left")
        self.details_label.grid(row=4, column=0, sticky="ew", pady=(3, 0))
        self.summary_label = ttk.Label(self, textvariable=self.summary, wraplength=500, justify="left")
        self.summary_label.grid(row=5, column=0, sticky="ew", pady=(3, 0))
        self.bind("<Configure>", self._resize)
        self.refresh()

    def _resize(self, event):
        for label in (self.message_label, self.details_label, self.summary_label):
            label.configure(wraplength=max(200, event.width - 12))

    def _reset_navigation(self, _event=None):
        # History includes axes positions. Retaining it across a resize could
        # undo the plot's spacing for the new canvas size when Home is pressed.
        self.toolbar.update()

    def refresh(self):
        presentation = self.results.presentation
        if self.plot.render(presentation):
            # Old field dimensions and colour-scale limits must not survive in
            # the toolbar's history after frequency changes or recalculation.
            self._reset_navigation()
            self.canvas.draw_idle()
        self.summary.set(self._summary(presentation))

    def _summary(self, presentation):
        if presentation.result is None:
            return "Calculate MTF in MTF Mask or MTF Results to show peaks across the stack."
        available = int((presentation.peaks.slice_indices >= 0).sum())
        note = f"{presentation.axis.note} " if self.metric == "z" else ""
        return (f"{available}/{len(presentation.edge_ids)} edges across all slices. "
                f"{note}Usable measurements only. Grey — = no reliable result at this frequency. "
                "Click a cell to select its best slice.")
