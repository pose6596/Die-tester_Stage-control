"""
XYScanGUI.py

GUI for running 1D scans along X and Y axes on either or both fiber stages.
Each scan uses a backlash-compensated, single-direction sweep (see
AutoAlignController.x_scan_verbose / y_scan_verbose) and finds the optimum
position via a power-weighted centroid rather than a parametric fit -- this
is far more repeatable on noisy, flat-topped, or slightly non-monotonic scan
data than a Gaussian/parabola fit.

Each scan is centred at the current stage position and sweeps +/- a range the
operator sets in the GUI.  Elapsed time is shown after every scan.

Usage:
    xyscan_gui = XYScanGUI(aligner)
    xyscan_gui.display()
"""

import time
import numpy as np
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display

class XYScanGUI:
    """
    Four-panel GUI: X scan (left) and Y scan (right), each with controls on
    top and an interactive plot below.  A fifth panel beneath both runs X then
    Y scans on BOTH fiber stages sequentially and reports total elapsed time.

    Requires the switch route + DAQ channel to already be set before scanning,
    same as the existing ScanGUI usage:
        aligner.switch_route('1', '2'); aligner.set_channel('ai1')
    """

    # Default range presets (half-width, microns)
    DEFAULT_X_RANGE_UM = 5.0
    DEFAULT_Y_RANGE_UM = 5.0
    DEFAULT_BACKLASH_OVERSHOOT_UM = 2.0

    def __init__(self, aligner):
        self.aligner = aligner
        self.stg = aligner.stg

        # Cached results — set after each scan, consumed by Move buttons.
        self._x_result = None   # {'stage': .., 'x_opt': ..}
        self._y_result = None   # {'stage': .., 'y_opt': ..}

        self.status_label = widgets.Label(value="Ready.")
        self._run_buttons = []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def display(self):
        """Build and show the GUI. Does not return the widget."""
        x_controls, x_output = self._build_axis_panel('X')
        y_controls, y_output = self._build_axis_panel('Y')
        both_panel = self._build_both_panel()

        layout = widgets.VBox([
            widgets.HBox([x_controls, y_controls]),
            widgets.HBox([x_output,   y_output]),
            both_panel,
            self.status_label,
        ])
        display(layout)

    # ------------------------------------------------------------------
    # Panel builders
    # ------------------------------------------------------------------
    def _build_both_panel(self):
        """Panel that runs X then Y scan on both l and r stages sequentially."""
        title = widgets.HTML(
            "<b>Run X + Y Scan on Both Fibers</b> &nbsp;"
            "<span style='font-weight:normal;font-size:0.9em'>"
            "(uses the ranges set in the X and Y panels above)</span>"
        )
        run_button = widgets.Button(
            description="Run All (l + r, X + Y)",
            button_style='warning',
            layout=widgets.Layout(width='220px'),
        )
        move_button = widgets.Button(
            description="Move Both to Maxima",
            button_style='success', disabled=True,
            layout=widgets.Layout(width='220px'),
        )
        time_label  = widgets.Label(value="")
        result_label = widgets.Label(value="No scan yet.")
        output = widgets.Output(
            layout=widgets.Layout(border='1px solid lightgray', width='980px'),
        )

        # Store references so move callback can use the cached results.
        self._both_move_button = move_button

        run_button.on_click(lambda b: self._on_run_both(
            run_button, move_button, time_label, result_label, output,
        ))
        move_button.on_click(lambda b: self._on_move_both(result_label))

        self._run_buttons.append(run_button)

        return widgets.VBox([
            title,
            widgets.HBox([run_button, move_button]),
            time_label,
            result_label,
            output,
        ], layout=widgets.Layout(
            border='1px solid gray', padding='6px', margin='4px', width='990px',
        ))

    # ------------------------------------------------------------------
    # Scan execution helpers
    # ------------------------------------------------------------------
    def _check_flc_ready(self):
        if self.aligner.flc is None:
            raise RuntimeError(
                "No DAQ channel/route selected. Call aligner.switch_route(...) "
                "and aligner.set_channel(...) first."
            )

    def _set_run_buttons_enabled(self, enabled: bool):
        for b in self._run_buttons:
            b.disabled = not enabled

    def _parse_range(self, entry: widgets.Text, label: str) -> float:
        try:
            v = float(entry.value)
            if v <= 0:
                raise ValueError("Range must be positive.")
            return v
        except ValueError as e:
            raise ValueError(f"Invalid {label} range '{entry.value}': {e}")

    def _run_scan(self, stage: str, axis: str, scan_range: float, backlash_overshoot: float = 2.0):
        """Call the appropriate scan method and return its result dict."""
        if axis == 'X':
            return self.aligner.x_scan_verbose(stage, scan_range, backlash_overshoot=backlash_overshoot)
        elif axis == 'Y':
            return self.aligner.y_scan_verbose(stage, scan_range, backlash_overshoot=backlash_overshoot)
        else:
            raise ValueError(f"Unknown axis '{axis}'.")

    def _make_figure(self, stage: str, axis: str, scan_range: float,
                     tun, P_tun, opt: float, in_range: bool, threshold_frac: float) -> go.Figure:
        """
        Build the plotly figure for a 1D axis scan: raw data, the points used
        for the weighted centroid highlighted, and the centroid position marked.
        """
        tun = np.asarray(tun)
        P_tun = np.asarray(P_tun)
        p_min, p_max = np.min(P_tun), np.max(P_tun)
        threshold = p_min + threshold_frac * (p_max - p_min)
        mask = P_tun >= threshold

        marker_label = 'Centroid' if in_range else 'Centroid (edge — not confirmed)'
        marker_color = 'red' if in_range else 'orange'

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=tun[~mask], y=P_tun[~mask], mode='markers', name='Data (below threshold)',
            marker=dict(color='rgba(99,110,250,0.4)', size=5),
        ))
        fig.add_trace(go.Scatter(
            x=tun[mask], y=P_tun[mask], mode='markers',
            name=f'Data (top {int((1 - threshold_frac) * 100)}%, used for centroid)',
            marker=dict(color='rgba(99,110,250,1.0)', size=6),
        ))
        fig.add_trace(go.Scatter(
            x=[opt], y=[np.interp(opt, tun, P_tun)], mode='markers',
            marker=dict(size=12, color=marker_color, symbol='diamond'),
            name=marker_label,
        ))
        title_suffix = "" if in_range else "  \u26a0 peak outside scan range"
        fig.update_layout(
            title_text=(
                f"{axis} Scan \u2014 stage '{stage}' "
                f"(\u00b1{scan_range:g} \u03bcm){title_suffix}"
            ),
            xaxis_title=f"{axis} (\u03bcm)",
            yaxis_title="Power (a.u.)",
            width=460, height=400,
        )
        return fig

    # ------------------------------------------------------------------
    # Single-axis run callback
    # ------------------------------------------------------------------
    def _on_run_axis(self, axis, stage_toggle, range_entry, overshoot_entry,
                     run_button, move_button, time_label, result_label, output):
        stage = stage_toggle.value

        try:
            scan_range = self._parse_range(
                range_entry, f"{axis} range"
            )
            backlash_overshoot = float(overshoot_entry.value)
            if backlash_overshoot < 0:
                raise ValueError("Overshoot must be >= 0.")
        except ValueError as e:
            self.status_label.value = str(e)
            return

        self._set_run_buttons_enabled(False)
        self.status_label.value = (
            f"Running {axis} scan on stage '{stage}', \u00b1{scan_range:g} \u03bcm ..."
        )
        time_label.value = ""

        try:
            self._check_flc_ready()
            t0 = time.perf_counter()
            result = self._run_scan(stage, axis, scan_range, backlash_overshoot)
            elapsed = time.perf_counter() - t0

            tun            = result[f'{axis.lower()}_tun']
            P_tun          = result[f'P{axis.lower()}_tun']
            opt            = result[f'{axis.lower()}_opt']
            in_range       = result['in_range']
            threshold_frac = result['threshold_frac']

            fig = self._make_figure(stage, axis, scan_range, tun, P_tun,
                                    opt, in_range, threshold_frac)

            # Cache result for Move button
            if axis == 'X':
                self._x_result = {'stage': stage, 'x_opt': opt, 'in_range': in_range}
            else:
                self._y_result = {'stage': stage, 'y_opt': opt, 'in_range': in_range}

            with output:
                output.clear_output(wait=True)
                print(
                    f"{axis} scan (stage '{stage}', \u00b1{scan_range:g} \u03bcm): "
                    f"centroid {axis} = {opt:.4f} \u03bcm "
                    f"({'confirmed peak' if in_range else 'edge -- NOT a confirmed peak'})"
                )
                if not in_range:
                    print(f"  \u26a0 Consider widening the {axis} range and re-running.")
                fig.show()

            warn = "" if in_range else "  \u26a0 not confirmed — widen range"
            result_label.value = f"Centroid max at {axis} = {opt:.4f} \u03bcm{warn}"
            time_label.value   = f"\u23f1 Elapsed: {elapsed:.1f} s"
            move_button.disabled = False
            self.status_label.value = f"Done: {axis} scan on '{stage}'."

        except Exception as e:
            self.status_label.value = f"ERROR: {e}"
            result_label.value = "Scan failed — see status."
        finally:
            self._set_run_buttons_enabled(True)

    # ------------------------------------------------------------------
    # Single-axis move callback
    # ------------------------------------------------------------------
    def _on_move_axis(self, axis: str, result_label):
        result = self._x_result if axis == 'X' else self._y_result
        if result is None:
            return

        stage = result['stage']
        opt   = result[f'{axis.lower()}_opt']

        self._set_run_buttons_enabled(False)
        self.status_label.value = (
            f"Moving stage '{stage}' {axis} by {opt:+.4f} \u03bcm ..."
        )
        try:
            # X and Y moves are never toward the chip — no fence check needed.
            self.stg.move_relative(stage, axis, opt, wait=True)
            result_label.value = (
                f"Moved '{stage}' {axis} by {opt:+.4f} \u03bcm to maximum."
            )
            self.status_label.value = f"Done: moved '{stage}' {axis}."
        except Exception as e:
            self.status_label.value = f"ERROR during move: {e}"
        finally:
            self._set_run_buttons_enabled(True)

    # ------------------------------------------------------------------
    # Both-fibers run callback
    # ------------------------------------------------------------------
    def _on_run_both(self, run_button, move_button, time_label, result_label, output):
        """Run X then Y scan on both 'l' and 'r' stages sequentially."""

        # Read live values from the single-axis panels (ranges + overshoot),
        # so the operator can adjust them there and this batch run picks it up.
        x_range = self._x_range_um
        y_range = self._y_range_um
        x_overshoot = self._x_overshoot_um
        y_overshoot = self._y_overshoot_um

        self._set_run_buttons_enabled(False)
        move_button.disabled = True
        self.status_label.value = "Running X + Y scan on both fibers ..."
        time_label.value = ""

        results = {}  # {'l': {'x_opt': .., 'y_opt': ..}, 'r': {...}}

        try:
            self._check_flc_ready()
            t0 = time.perf_counter()

            with output:
                output.clear_output(wait=True)

                for stage in ('l', 'r'):
                    label = "Input (l)" if stage == 'l' else "Output (r)"
                    results[stage] = {}

                    for axis, scan_range, overshoot in [
                        ('X', x_range, x_overshoot), ('Y', y_range, y_overshoot),
                    ]:
                        print(f"\n--- {label}: {axis} scan (\u00b1{scan_range:g} \u03bcm) ---")
                        t_scan = time.perf_counter()
                        result = self._run_scan(stage, axis, scan_range, overshoot)
                        elapsed_scan = time.perf_counter() - t_scan

                        tun            = result[f'{axis.lower()}_tun']
                        P_tun          = result[f'P{axis.lower()}_tun']
                        opt            = result[f'{axis.lower()}_opt']
                        in_range       = result['in_range']
                        threshold_frac = result['threshold_frac']

                        results[stage][f'{axis.lower()}_opt'] = opt
                        results[stage][f'{axis.lower()}_in_range'] = in_range

                        fig = self._make_figure(stage, axis, scan_range,
                                                tun, P_tun, opt, in_range, threshold_frac)
                        warn = "" if in_range else "  \u26a0 edge, not confirmed peak"
                        print(
                            f"  Centroid: {axis} = {opt:.4f} \u03bcm{warn}  "
                            f"(\u23f1 {elapsed_scan:.1f} s)"
                        )
                        fig.show()

            elapsed_total = time.perf_counter() - t0

            # Cache for Move button
            self._both_results = results
            self._x_result = {'stage': 'l', 'x_opt': results['l']['x_opt']}
            self._y_result = {'stage': 'l', 'y_opt': results['l']['y_opt']}

            summary_lines = []
            any_warning = False
            for stage in ('l', 'r'):
                label = "Input (l)" if stage == 'l' else "Output (r)"
                xo = results[stage].get('x_opt', float('nan'))
                yo = results[stage].get('y_opt', float('nan'))
                x_ok = results[stage].get('x_in_range', True)
                y_ok = results[stage].get('y_in_range', True)
                x_flag = "" if x_ok else "\u26a0"
                y_flag = "" if y_ok else "\u26a0"
                any_warning = any_warning or not x_ok or not y_ok
                summary_lines.append(
                    f"{label}: X={xo:+.4f}{x_flag} \u03bcm, Y={yo:+.4f}{y_flag} \u03bcm"
                )
            if any_warning:
                summary_lines.append("\u26a0 = peak not confirmed within scan range")
            result_label.value = "  |  ".join(summary_lines)
            time_label.value   = f"\u23f1 Total elapsed: {elapsed_total:.1f} s"
            move_button.disabled = False
            self.status_label.value = "Done: X + Y scans on both fibers."

        except Exception as e:
            self.status_label.value = f"ERROR: {e}"
            result_label.value = "Scan failed — see status."
        finally:
            self._set_run_buttons_enabled(True)

    # ------------------------------------------------------------------
    # Both-fibers move callback
    # ------------------------------------------------------------------
    def _on_move_both(self, result_label):
        """Move both fiber stages to their fitted X and Y maxima."""
        if not hasattr(self, '_both_results') or self._both_results is None:
            return

        self._set_run_buttons_enabled(False)
        self.status_label.value = "Moving both fibers to X + Y maxima ..."

        try:
            for stage in ('l', 'r'):
                label = "Input (l)" if stage == 'l' else "Output (r)"
                x_opt = self._both_results[stage].get('x_opt')
                y_opt = self._both_results[stage].get('y_opt')
                if x_opt is not None:
                    self.stg.move_relative(stage, 'X', x_opt, wait=True)
                if y_opt is not None:
                    self.stg.move_relative(stage, 'Y', y_opt, wait=True)
                print(
                    f"{label}: moved X by {x_opt:+.4f} \u03bcm, "
                    f"Y by {y_opt:+.4f} \u03bcm"
                )

            result_label.value = "Both fibers moved to X + Y maxima."
            self.status_label.value = "Done: moved both fibers."

        except Exception as e:
            self.status_label.value = f"ERROR during move: {e}"
        finally:
            self._set_run_buttons_enabled(True)

    # ------------------------------------------------------------------
    # Override _build_axis_panel to store range entry references
    # ------------------------------------------------------------------
    def _build_axis_panel(self, axis: str):
        """Build controls + output widget for a single axis (X or Y)."""
        default_range = self.DEFAULT_X_RANGE_UM if axis == 'X' else self.DEFAULT_Y_RANGE_UM

        title = widgets.HTML(f"<b>{axis} Scan</b>")
        stage_toggle = widgets.ToggleButtons(
            options=[('Left (l)', 'l'), ('Right (r)', 'r')],
            description='Stage:',
        )
        range_entry = widgets.Text(
            value=str(default_range),
            description=f'\u00b1 range (\u03bcm):',
            layout=widgets.Layout(width='200px'),
        )
        overshoot_entry = widgets.Text(
            value=str(self.DEFAULT_BACKLASH_OVERSHOOT_UM),
            description='Overshoot (\u03bcm):',
            layout=widgets.Layout(width='200px'),
        )

        # Keep references so the "both" panel can read the current values.
        if axis == 'X':
            self._x_range_entry = range_entry
            self._x_overshoot_entry = overshoot_entry
        else:
            self._y_range_entry = range_entry
            self._y_overshoot_entry = overshoot_entry

        run_button = widgets.Button(
            description=f"Run {axis} Scan", button_style='primary',
        )
        move_button = widgets.Button(
            description=f"Move to {axis} Maximum",
            button_style='success', disabled=True,
        )
        time_label   = widgets.Label(value="")
        result_label = widgets.Label(value="No scan yet.")
        output = widgets.Output(
            layout=widgets.Layout(border='1px solid lightgray', width='480px'),
        )

        run_button.on_click(lambda b: self._on_run_axis(
            axis, stage_toggle, range_entry, overshoot_entry, run_button, move_button,
            time_label, result_label, output,
        ))
        move_button.on_click(lambda b: self._on_move_axis(axis, result_label))
        self._run_buttons.append(run_button)

        controls = widgets.VBox([
            title, stage_toggle, range_entry, overshoot_entry,
            widgets.HBox([run_button, move_button]),
            time_label,
            result_label,
        ], layout=widgets.Layout(
            border='1px solid gray', padding='6px', margin='4px', width='480px',
        ))

        return controls, output

    # ------------------------------------------------------------------
    # Property shims so _on_run_both can read the live widget values
    # ------------------------------------------------------------------
    @property
    def _x_range_um(self) -> float:
        try:
            return float(self._x_range_entry.value)
        except (AttributeError, ValueError):
            return self.DEFAULT_X_RANGE_UM

    @property
    def _y_range_um(self) -> float:
        try:
            return float(self._y_range_entry.value)
        except (AttributeError, ValueError):
            return self.DEFAULT_Y_RANGE_UM

    @property
    def _x_overshoot_um(self) -> float:
        try:
            return float(self._x_overshoot_entry.value)
        except (AttributeError, ValueError):
            return self.DEFAULT_BACKLASH_OVERSHOOT_UM

    @property
    def _y_overshoot_um(self) -> float:
        try:
            return float(self._y_overshoot_entry.value)
        except (AttributeError, ValueError):
            return self.DEFAULT_BACKLASH_OVERSHOOT_UM
