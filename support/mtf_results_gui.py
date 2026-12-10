"""MTF calculation, multi-edge plots and a table sharing stack navigation."""

import math
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from support.mtf import frequency_in_pixels
from support.mtf_analysis import AnalysisJob
from support.mtf_export import MtfExport
from support.mtf_plot import MtfZPlot
from support.mtf_presentation import MtfPresentation, edge_style


class MtfResultsView(ttk.Frame):
    def __init__(self, parent, *, get_input, get_index, on_index, index_var, total_var, details_var,
                 on_change=None):
        super().__init__(parent, padding=6)
        self.get_input = get_input
        self.get_index = get_index
        self.on_index = on_index
        self.on_change = on_change
        self.presentation = MtfPresentation()
        self._selector_ids = ()
        self.index_var, self.total_var = index_var, total_var
        self.frequency_var = tk.StringVar(value="1000")
        self.frequency_lpmm = 1000.0
        self.message = tk.StringVar(value="Align the mask, then calculate every region on every slice.")
        self.job = None
        self.export_job = None
        self._export_after = None
        self.result = None
        self._generation = 0
        self._job_generation = 0
        self._poll_after = None
        self._closed = False
        self._last_index = 0
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)

        frequency_row = ttk.Frame(self)
        frequency_row.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        ttk.Label(frequency_row, text="Object-plane frequency (lp/mm)").pack(side="left", padx=(0, 6))
        self.frequency_entry = ttk.Entry(frequency_row, textvariable=self.frequency_var, width=10)
        self.frequency_entry.pack(side="left")
        self.frequency_entry.bind("<Return>", lambda _event: self.apply_frequency())
        self.frequency_button = ttk.Button(frequency_row, text="Update values", command=self.apply_frequency)
        self.frequency_button.pack(side="left", padx=6)

        buttons = ttk.Frame(self)
        buttons.grid(row=1, column=0, sticky="ew", pady=(0, 5))
        self.calculate_button = ttk.Button(buttons, text="Calculate MTF", command=self.calculate)
        self.calculate_button.pack(side="left", padx=(0, 6))
        self.cancel_button = ttk.Button(buttons, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left")
        self.export_plots_button = ttk.Button(buttons, text="Export square plots…", state="disabled",
                                              command=lambda: self.export("plots"))
        self.export_plots_button.pack(side="left", padx=(12, 6))
        self.export_csv_button = ttk.Button(buttons, text="Export analysis CSVs…", state="disabled",
                                            command=lambda: self.export("csv"))
        self.export_csv_button.pack(side="left")
        self.progress = ttk.Progressbar(self, mode="determinate")
        self.progress.grid(row=2, column=0, sticky="ew")
        self.message_label = ttk.Label(self, textvariable=self.message, wraplength=500, justify="left")
        self.message_label.grid(row=3, column=0, sticky="ew", pady=5)

        self.view_tabs = ttk.Notebook(self)
        self.view_tabs.grid(row=4, column=0, sticky="nsew")
        plot_frame = ttk.Frame(self.view_tabs)
        self.view_tabs.add(plot_frame, text="MTF vs Z")
        self._build_plot(plot_frame)
        self.table_frame = table = ttk.Frame(self.view_tabs)
        self.view_tabs.add(table, text="Table")
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(table, columns=("region", "mtf", "status"), show="headings", height=6)
        self.tree.heading("region", text="Region")
        self.tree.heading("mtf", text="MTF @ 1000 lp/mm")
        self.tree.heading("status", text="Quality / calculation")
        self.tree.column("region", width=130, minwidth=100, stretch=False)
        self.tree.column("mtf", width=150, minwidth=130, anchor="e", stretch=False)
        self.tree.column("status", width=300, minwidth=180)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)

        nav = ttk.Frame(self)
        nav.grid(row=5, column=0, pady=6)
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
        self.details_label.grid(row=6, column=0, sticky="ew")
        self.bind("<Configure>", self._resize)
        self.view_tabs.bind("<<NotebookTabChanged>>", lambda _event: self._notify_views())

    def _build_plot(self, frame):
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        selector = ttk.Frame(frame, padding=(3, 3, 6, 0))
        selector.grid(row=0, column=0, sticky="ns")
        selector.rowconfigure(1, weight=1)
        ttk.Label(selector, text="Edges to plot").grid(row=0, column=0, sticky="w")
        self.edge_list = tk.Listbox(selector, selectmode=tk.MULTIPLE, exportselection=False,
                                   width=15, height=3, activestyle="none", selectbackground="#e6eef5")
        self.edge_list.grid(row=1, column=0, sticky="ns")
        scroll = ttk.Scrollbar(selector, orient="vertical", command=self.edge_list.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.edge_list.configure(yscrollcommand=scroll.set)
        self.edge_list.bind("<<ListboxSelect>>", self._selection_changed)
        buttons = ttk.Frame(selector)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=3)
        ttk.Button(buttons, text="All", width=5, command=self.select_all).pack(side="left")
        ttk.Button(buttons, text="Clear", width=5, command=self.clear_selection).pack(side="left", padx=3)
        self.axis_note = tk.StringVar(value="Calculate MTF first.")
        ttk.Label(selector, textvariable=self.axis_note, wraplength=120, justify="left").grid(
            row=3, column=0, columnspan=2, sticky="w")
        chart = ttk.Frame(frame)
        chart.grid(row=0, column=1, sticky="nsew")
        chart.rowconfigure(0, weight=1)
        chart.columnconfigure(0, weight=1)
        figure = Figure(figsize=(5, 3))
        figure.subplots_adjust(left=.16, right=.98, bottom=.22, top=.88)
        self.plot_ax = figure.add_subplot()
        self.plot_canvas = FigureCanvasTkAgg(figure, master=chart)
        self.plot_canvas.get_tk_widget().configure(width=1, height=1)
        self.plot_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.plot_toolbar = NavigationToolbar2Tk(self.plot_canvas, chart, pack_toolbar=False)
        self.plot_toolbar.grid(row=1, column=0, sticky="ew")
        self.plot = MtfZPlot(self.plot_ax, self.on_index, lambda: bool(self.plot_toolbar.mode))

    def _notify_views(self):
        if self.on_change is not None:
            self.on_change()
        else:
            self.show_slice(self.get_index())

    def _sync_selector(self):
        p = self.presentation
        if self._selector_ids != p.edge_ids:
            self.edge_list.delete(0, tk.END)
            for column, identifier in enumerate(p.edge_ids):
                self.edge_list.insert(tk.END, identifier)
                colour = edge_style(column)[0]
                self.edge_list.itemconfigure(column, foreground=colour, selectforeground=colour)
            self._selector_ids = p.edge_ids
        self.edge_list.selection_clear(0, tk.END)
        for column, identifier in enumerate(p.edge_ids):
            if identifier in p.selected:
                self.edge_list.selection_set(column)
        self.axis_note.set(p.axis.note + " × = unreliable; excluded from Best Z."
                           if p.result is not None else "Calculate MTF first.")

    def _selection_changed(self, _event=None):
        identifiers = [self.presentation.edge_ids[i] for i in self.edge_list.curselection()]
        if self.presentation.select(identifiers):
            self._notify_views()

    def toggle_edge(self, identifier):
        if self.presentation.toggle(identifier):
            self._notify_views()

    def select_all(self):
        if self.presentation.select(self.presentation.edge_ids):
            self._notify_views()

    def clear_selection(self):
        if self.presentation.select(()):
            self._notify_views()

    def _resize(self, event):
        self.message_label.configure(wraplength=max(200, event.width - 12))
        self.details_label.configure(wraplength=max(200, event.width - 12))

    def _jump(self):
        try:
            index = int(self.index_var.get())
        except ValueError:
            self.index_var.set(str(self.get_index()))
            return
        self.on_index(index)

    def _step(self, delta):
        self.on_index(self.get_index() + delta)

    def apply_frequency(self):
        try:
            frequency = float(self.frequency_var.get())
            frequency_in_pixels(frequency, 1.0)
        except (ValueError, OverflowError) as exc:
            self.message.set(str(exc) if isinstance(exc, ValueError) and "Frequency" in str(exc)
                             else "Enter a finite, non-negative frequency in lp/mm.")
            return False
        self.frequency_lpmm = frequency
        self.presentation.set_frequency(frequency)
        self.tree.heading("mtf", text=f"MTF @ {frequency:g} lp/mm")
        self._notify_views()
        if self.result is not None and self.job is None:
            self.message.set(f"Values at {frequency:g} object-plane lp/mm. Full curves retained.")
        return True

    def calculate(self):
        if self._closed or self.job is not None or self.export_job is not None or not self.apply_frequency():
            return
        try:
            snapshot = self.get_input()
        except ValueError as exc:
            self.message.set(str(exc))
            return
        self.result = None
        self.presentation.set_result(None)
        self._clear_rows()
        self._notify_views()
        self._job_generation = self._generation
        self.job = AnalysisJob(snapshot)
        self._update_export_buttons()
        self.progress.configure(maximum=self.job.total, value=0)
        self.calculate_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.message.set(f"Calculating 0 / {self.job.total} regions…")
        try:
            self.job.start()
        except RuntimeError as exc:
            self.job = None
            self.calculate_button.configure(state="normal")
            self.cancel_button.configure(state="disabled")
            self._update_export_buttons()
            self.message.set(f"Could not start calculation: {exc}")
            return
        self._poll_after = self.after(50, self._poll)

    def cancel(self):
        if self.export_job is not None:
            self.export_job.cancel()
            self._finish_export()
            return
        if self.job is not None:
            self.job.cancel()
            self.cancel_button.configure(state="disabled")
            self.message.set("Cancelling after the current region…")

    def invalidate(self, reason="Mask changed. Calculate again to update results."):
        self._generation += 1
        if self.export_job is not None:
            self.cancel()
        if self.job is not None:
            self.job.cancel()
            self.cancel_button.configure(state="disabled")
        had_results = self.result is not None or self.job is not None
        self.result = None
        self.presentation.set_result(None, reset_selection=True)
        self._update_export_buttons()
        self._notify_views()
        if had_results:
            self._clear_rows()
            self.message.set(reason)

    def _poll(self):
        self._poll_after = None
        if self._closed or self.job is None:
            return
        job = self.job
        self.progress.configure(value=job.completed)
        current = self._job_generation == self._generation
        if not job.finished.is_set():
            if current and not job.cancel_requested.is_set():
                self.message.set(f"Calculating {job.completed} / {job.total} regions…")
            self._poll_after = self.after(50, self._poll)
            return
        self.job = None
        self.calculate_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self._update_export_buttons()
        if not current:
            return
        if job.cancel_requested.is_set():
            self.message.set(f"Cancelled after {job.completed} / {job.total} regions. Calculate again to restart.")
        elif job.error:
            self.message.set(f"Calculation stopped: {job.error}")
        else:
            self.result = job.result
            self.presentation.set_result(self.result)
            self._update_export_buttons()
            failures = sum(row.curve is None for rows in self.result.slices for row in rows)
            unreliable = sum(row.quality_status == "unreliable" for rows in self.result.slices for row in rows)
            self.message.set(f"Completed {job.total} regions across {len(self.result.slices)} slices. "
                             f"{unreliable} unreliable; {failures} calculations returned no result.")
            self._notify_views()

    def _update_export_buttons(self):
        available = (not self._closed and self.result is not None and self.job is None
                     and self.export_job is None)
        for button in (self.export_plots_button, self.export_csv_button):
            button.configure(state="normal" if available else "disabled")

    def export(self, kind):
        if (self._closed or self.result is None or self.job is not None
                or self.export_job is not None or not self.apply_frequency()):
            return
        generation = self._generation
        retained = self.result
        folder = filedialog.askdirectory(parent=self, title="Choose an MTF export folder", mustexist=True)
        # A dialog runs a nested event loop: do not export invalidated results.
        if (not folder or self._closed or generation != self._generation or self.result is not retained
                or self.job is not None or self.export_job is not None):
            return
        try:
            self.export_job = MtfExport(folder, self.presentation, kind)
        except (OSError, ValueError) as exc:
            self.message.set(f"Could not start export: {exc}")
            return
        self.calculate_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self._update_export_buttons()
        self.progress.configure(maximum=max(1, self.export_job.total), value=0)
        self.message.set("Exporting all squares…" if kind == "plots" else "Exporting analysis CSVs…")
        self._export_after = self.after(1, self._export_step)

    def _export_step(self):
        self._export_after = None
        if self._closed or self.export_job is None:
            return
        job = self.export_job
        job.step()
        self.progress.configure(value=job.completed)
        if job.state == "running":
            unit = "plots" if job.kind == "plots" else "rows"
            self.message.set(f"Exporting {job.completed} / {job.total} {unit} "
                             f"at {job.snapshot.frequency_lpmm:g} lp/mm…")
            self._export_after = self.after(1, self._export_step)
        else:
            self._finish_export()

    def _finish_export(self):
        job = self.export_job
        self.export_job = None
        if self._export_after is not None:
            self.after_cancel(self._export_after)
            self._export_after = None
        if self._closed:
            return
        self.calculate_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self._update_export_buttons()
        if job.state == "complete":
            self.message.set(f"Exported {len(job.files)} files at {job.snapshot.frequency_lpmm:g} lp/mm "
                             f"to {job.folder.name}")
        else:
            detail = f": {job.error}" if job.error else ""
            self.message.set(f"Export {job.state}{detail}. Incomplete files remain in {job.folder}")

    def _clear_rows(self):
        rows = self.tree.get_children()
        if rows:
            self.tree.delete(*rows)

    def show_slice(self, index):
        self._last_index = index
        if hasattr(self, "view_tabs"):
            self._sync_selector()
            if self.view_tabs.select() != str(self.table_frame):
                if self.plot.render(self.presentation, index):
                    # Old toolbar limits belong to the previous curves/axis.
                    self.plot_toolbar.update()
                self.plot_canvas.draw_idle()
                return
        self._clear_rows()
        if self.result is None:
            return
        if not 0 <= index < len(self.result.slices):
            return
        for column, row in enumerate(self.result.slices[index]):
            value = self.presentation.values[index, column]
            status = ("Failed: " + (row.error or "No curve") if row.curve is None else
                      "Usable" if row.usable else "Unreliable: " + row.quality_reason)
            if row.curve is not None and not math.isfinite(value):
                status += "; Frequency unavailable in curve"
            self.tree.insert("", "end", iid=row.region_id,
                             values=(row.region_id, f"{value:.5f}" if math.isfinite(value) else "—", status))

    def close(self):
        self._closed = True
        if self.export_job is not None:
            self.export_job.cancel()
            self._finish_export()
        if self.job is not None:
            self.job.cancel()
        if self._poll_after is not None:
            self.after_cancel(self._poll_after)
            self._poll_after = None
