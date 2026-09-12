import threading
import numpy as np
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display


class ScanControlGUI:
    """
    Interactive raster-scan / Z-scan / combined-3D-scan panel: raster scan controls +
    plot on the left, Z-scan controls + plot on the right, and a combined 3D Archimedean
    spiral scan (XY spiral + Z) below both.

    Each panel: pick stage ('l' or 'r') and scan parameters, click Run. Once a scan
    finishes, the interactive plot renders below its controls with the fit marked --
    the gaussian center for the raster scan, the parabola maximum for the Z scan, the 3D
    gaussian center for the combined scan -- and a separate "Move to ..." button lights
    up to actually move the stage there (all three axes at once, for the 3D scan).

    Requires the switch route + DAQ channel to already be set for the detector you want
    to scan on (same as the manual scan cells elsewhere in the notebook), e.g.:
        aligner.switch_route('1', '1'); aligner.set_channel('ai0')   # broad, femto detector
        aligner.switch_route('1', '2'); aligner.set_channel('ai1')   # narrow, log detector

    Usage:
        scan_gui = ScanControlGUI(aligner)
        scan_gui.display()
    """

    def __init__(self, aligner):
        self.aligner = aligner
        self.stg = aligner.stg
        # Serializes scans/moves -- the 'l'/'r' stages share a Z-axis device, and only one
        # scan or move should be in flight on the powermeter/stage hardware at a time.
        self._move_lock = threading.Lock()
        self._run_buttons = []
        self.status_label = widgets.Label(value="Ready.")

        self._raster_result = None    # {'stage': .., 'x0': .., 'y0': ..}
        self._z_result = None         # {'stage': .., 'z_opt': ..}
        self._spiral_result = None    # {'stage': .., 'x0': .., 'y0': .., 'z0': ..}

    # ------------------------------------------------------------------
    def display(self):
        """
        Build and display the panel. Does not return the widget (see StageControlGUI for
        why: returning it causes Jupyter to auto-display it a second time).
        """
        raster_controls, raster_output = self._build_raster_panel()
        z_controls, z_output = self._build_z_panel()
        spiral_controls, spiral_output = self._build_spiral_panel()

        layout = widgets.VBox([
            widgets.HBox([raster_controls, z_controls]),
            widgets.HBox([raster_output, z_output]),
            spiral_controls,
            spiral_output,
            self.status_label,
        ])
        display(layout)

    # ------------------------------------------------------------------
    # Panel construction
    # ------------------------------------------------------------------
    def _build_raster_panel(self):
        title = widgets.HTML("<b>Raster Scan (XY)</b>")
        stage_toggle = widgets.ToggleButtons(
            options=[('Left (l)', 'l'), ('Right (r)', 'r')], description='Stage:',
        )
        range_toggle = widgets.ToggleButtons(
            options=[
                ('Narrow (5\u03bcm)', self.aligner.RASTER_NARROW_UM),
                ('Broad (20\u03bcm)', self.aligner.RASTER_BROAD_UM),
                ('Extra Broad (40\u03bcm)', self.aligner.RASTER_EXTRA_BROAD_UM),
                ('Custom', 'Custom'),
            ],
            description='Range:',
        )
        custom_range_entry = widgets.Text(
            value="10", description='Custom (\u03bcm):',
            layout=widgets.Layout(width='170px'), disabled=True,
        )

        def on_range_toggle_change(change):
            custom_range_entry.disabled = (change['new'] != 'Custom')

        range_toggle.observe(on_range_toggle_change, names='value')

        run_button = widgets.Button(description="Run Raster Scan", button_style='primary')
        move_button = widgets.Button(
            description="Move to Gaussian Center", button_style='success', disabled=True,
        )
        result_label = widgets.Label(value="No scan yet.")
        output = widgets.Output(layout=widgets.Layout(border='1px solid lightgray', width='480px'))

        run_button.on_click(
            lambda b: self._on_run_raster(
                stage_toggle, range_toggle, custom_range_entry, move_button, result_label, output,
            )
        )
        move_button.on_click(lambda b: self._on_move_raster(result_label))

        self._run_buttons.append(run_button)

        controls = widgets.VBox([
            title, stage_toggle, range_toggle, custom_range_entry,
            widgets.HBox([run_button, move_button]),
            result_label,
        ], layout=widgets.Layout(border='1px solid gray', padding='6px', margin='4px', width='480px'))

        return controls, output

    def _build_z_panel(self):
        title = widgets.HTML("<b>Z Scan</b>")
        stage_toggle = widgets.ToggleButtons(
            options=[('Left (l)', 'l'), ('Right (r)', 'r')], description='Stage:',
        )
        range_toggle = widgets.ToggleButtons(
            options=[
                ('Narrow (2\u03bcm)', self.aligner.Z_NARROW_BACK_UM),
                ('Broad (5\u03bcm)', self.aligner.Z_BROAD_BACK_UM),
                ('Custom', 'Custom'),
            ],
            value=self.aligner.Z_BROAD_BACK_UM,  # default: 1um forward, 5um back
            description='Range:',
        )
        custom_forward_entry = widgets.Text(
            value=str(self.aligner.Z_DEFAULT_FORWARD_UM), description='Custom fwd (\u03bcm):',
            layout=widgets.Layout(width='170px'), disabled=True,
        )
        custom_backward_entry = widgets.Text(
            value=str(self.aligner.Z_BROAD_BACK_UM), description='Custom back (\u03bcm):',
            layout=widgets.Layout(width='170px'), disabled=True,
        )

        def on_range_toggle_change(change):
            is_custom = (change['new'] == 'Custom')
            custom_forward_entry.disabled = not is_custom
            custom_backward_entry.disabled = not is_custom

        range_toggle.observe(on_range_toggle_change, names='value')

        run_button = widgets.Button(description="Run Z Scan", button_style='primary')
        move_button = widgets.Button(
            description="Move to Maxima", button_style='success', disabled=True,
        )
        result_label = widgets.Label(value="No scan yet.")
        output = widgets.Output(layout=widgets.Layout(border='1px solid lightgray', width='480px'))

        run_button.on_click(
            lambda b: self._on_run_zscan(
                stage_toggle, range_toggle, custom_forward_entry, custom_backward_entry,
                move_button, result_label, output,
            )
        )
        move_button.on_click(lambda b: self._on_move_zscan(result_label))

        self._run_buttons.append(run_button)

        controls = widgets.VBox([
            title, stage_toggle, range_toggle,
            widgets.HBox([custom_forward_entry, custom_backward_entry]),
            widgets.HBox([run_button, move_button]),
            result_label,
        ], layout=widgets.Layout(border='1px solid gray', padding='6px', margin='4px', width='480px'))

        return controls, output

    def _build_spiral_panel(self):
        title = widgets.HTML("<b>Combined 3D Scan (Archimedean XY Spiral + Z)</b>")
        stage_toggle = widgets.ToggleButtons(
            options=[('Left (l)', 'l'), ('Right (r)', 'r')], description='Stage:',
        )
        xy_radius_entry = widgets.Text(
            value="10", description='XY radius (\u03bcm):', layout=widgets.Layout(width='190px'),
        )
        z_backward_entry = widgets.Text(
            value="5", description='Z back (\u03bcm):', layout=widgets.Layout(width='190px'),
        )
        num_turns_entry = widgets.Text(
            value="3", description='Turns:', layout=widgets.Layout(width='190px'),
        )
        points_per_turn_entry = widgets.Text(
            value="24", description='Pts/turn:', layout=widgets.Layout(width='190px'),
        )
        run_button = widgets.Button(description="Run 3D Spiral Scan", button_style='primary')
        move_button = widgets.Button(
            description="Move to 3D Maximum", button_style='success', disabled=True,
        )
        result_label = widgets.Label(value="No scan yet.")
        output = widgets.Output(layout=widgets.Layout(border='1px solid lightgray', width='600px'))

        run_button.on_click(lambda b: self._on_run_spiral(
            stage_toggle, xy_radius_entry, z_backward_entry, num_turns_entry,
            points_per_turn_entry, move_button, result_label, output,
        ))
        move_button.on_click(lambda b: self._on_move_spiral(result_label))

        self._run_buttons.append(run_button)

        controls = widgets.VBox([
            title, stage_toggle,
            widgets.HBox([xy_radius_entry, z_backward_entry]),
            widgets.HBox([num_turns_entry, points_per_turn_entry]),
            widgets.HBox([run_button, move_button]),
            result_label,
        ], layout=widgets.Layout(border='1px solid gray', padding='6px', margin='4px', width='620px'))

        return controls, output

    # ------------------------------------------------------------------
    # Move/scan execution (threaded + serialized)
    # ------------------------------------------------------------------
    def _set_run_buttons_enabled(self, enabled):
        for b in self._run_buttons:
            b.disabled = not enabled

    def _run_async(self, description, fn):
        """
        Run a scan/move. Runs synchronously on the calling (kernel) thread -- NOT on a
        background thread. A scan builds a plotly figure and displays it inside an
        ipywidgets.Output(); that capture relies on IPython's display machinery, which is
        not reliably thread-safe, so building/displaying the figure from a background
        thread leaves the plot silently missing from the panel. Blocking the kernel while
        a scan runs matches how the rest of this codebase already works (scan_path, move_relative,
        etc. all block synchronously too).
        """
        if not self._move_lock.acquire(blocking=False):
            self.status_label.value = "Busy - a scan/move is already in progress. Please wait."
            return

        self._set_run_buttons_enabled(False)
        self.status_label.value = f"Running: {description} ..."

        try:
            fn()
            self.status_label.value = f"Done: {description}."
        except Exception as e:
            self.status_label.value = f"ERROR during {description}: {e}"
        finally:
            self._move_lock.release()
            self._set_run_buttons_enabled(True)

    def _check_flc_ready(self):
        if self.aligner.flc is None:
            raise RuntimeError(
                "No DAQ channel/route selected yet. Call aligner.switch_route(...) and "
                "aligner.set_channel(...) first (same as the manual scan cells)."
            )

    # ------------------------------------------------------------------
    # Raster scan callbacks
    # ------------------------------------------------------------------
    def _on_run_raster(self, stage_toggle, range_toggle, custom_range_entry, move_button, result_label, output):
        stage = stage_toggle.value

        if range_toggle.value == 'Custom':
            try:
                scan_range = float(custom_range_entry.value)
            except ValueError:
                self.status_label.value = f"Invalid custom raster range: '{custom_range_entry.value}'"
                return
        else:
            scan_range = range_toggle.value

        def fn():
            self._check_flc_ready()
            datapoints = self.aligner.raster_scan(stage, scan_range)
            x0, y0 = self.aligner.raster_fit(datapoints)

            peak_idx = np.argmax(datapoints[:, 2])
            peak_z = datapoints[peak_idx, 2]

            fig = self.aligner.flc.visualize_points(
                datapoints, xaxis_title='X (\u03bcm)', yaxis_title='Y (\u03bcm)',
            )
            fig.add_trace(go.Scatter3d(
                x=[x0], y=[y0], z=[peak_z],
                mode='markers',
                marker=dict(size=8, color='red', symbol='diamond'),
                name='Gaussian center',
            ))
            fig.update_layout(title_text=f"Raster Scan - stage '{stage}'")

            self._raster_result = {'stage': stage, 'x0': x0, 'y0': y0}

            with output:
                output.clear_output(wait=True)
                print(f"Gaussian fit center (stage '{stage}'): X = {x0:.3f} \u03bcm, Y = {y0:.3f} \u03bcm")
                fig.show()

            result_label.value = f"Center: X={x0:.3f} \u03bcm, Y={y0:.3f} \u03bcm"
            move_button.disabled = False

        self._run_async(f"raster scan '{stage}'", fn)

    def _on_move_raster(self, result_label):
        if self._raster_result is None:
            return
        stage = self._raster_result['stage']
        x0 = self._raster_result['x0']
        y0 = self._raster_result['y0']

        def fn():
            self.stg.move_relative(stage, 'X', x0, wait=True)
            self.stg.move_relative(stage, 'Y', y0, wait=True)
            result_label.value = f"Moved '{stage}' to X={x0:.3f}, Y={y0:.3f} \u03bcm"

        self._run_async(f"move '{stage}' to gaussian center", fn)

    # ------------------------------------------------------------------
    # Z scan callbacks
    # ------------------------------------------------------------------
    def _on_run_zscan(self, stage_toggle, range_toggle, custom_forward_entry, custom_backward_entry,
                       move_button, result_label, output):
        stage = stage_toggle.value

        if range_toggle.value == 'Custom':
            try:
                z_forward = float(custom_forward_entry.value)
                z_backward = float(custom_backward_entry.value)
            except ValueError:
                self.status_label.value = (
                    f"Invalid custom Z-scan range: forward='{custom_forward_entry.value}', "
                    f"backward='{custom_backward_entry.value}'"
                )
                return
        else:
            z_forward = self.aligner.Z_DEFAULT_FORWARD_UM
            z_backward = range_toggle.value

        def fn():
            self._check_flc_ready()
            result = self.aligner.z_scan_verbose(stage, z_backward, z_forward)
            z_tun = result['z_tun']
            Pz_tun = result['Pz_tun']
            fitparams = result['fitparams']
            z_opt = result['z_opt']

            z_fit_curve = np.linspace(np.min(z_tun), np.max(z_tun), 200)
            P_fit_curve = self.aligner.parabola(z_fit_curve, *fitparams)
            P_at_opt = self.aligner.parabola(z_opt, *fitparams)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=z_tun, y=Pz_tun, mode='markers', name='Data'))
            fig.add_trace(go.Scatter(x=z_fit_curve, y=P_fit_curve, mode='lines', name='Parabola fit'))
            fig.add_trace(go.Scatter(
                x=[z_opt], y=[P_at_opt], mode='markers',
                marker=dict(size=12, color='red', symbol='diamond'), name='Maximum',
            ))
            fig.update_layout(
                title_text=f"Z Scan - stage '{stage}' ({z_forward:+g} um fwd, {-z_backward:+g} um back)",
                xaxis_title='Z (\u03bcm)', yaxis_title='Power (a.u.)',
                width=460, height=460,
            )

            self._z_result = {'stage': stage, 'z_opt': z_opt}

            with output:
                output.clear_output(wait=True)
                print(f"Parabola fit maximum (stage '{stage}', {z_forward:g}um fwd / "
                      f"{z_backward:g}um back): Z = {z_opt:.3f} \u03bcm "
                      f"(fitted power = {P_at_opt:.4g})")
                fig.show()

            result_label.value = f"Maximum at Z={z_opt:.3f} \u03bcm"
            move_button.disabled = False

        self._run_async(f"z scan '{stage}'", fn)

    def _on_move_zscan(self, result_label):
        if self._z_result is None:
            return
        stage = self._z_result['stage']
        z_opt = self._z_result['z_opt']

        def fn():
            self.stg.move_relative(stage, 'Z', z_opt, wait=True)
            result_label.value = f"Moved '{stage}' to Z={z_opt:.3f} \u03bcm"

        self._run_async(f"move '{stage}' to Z maximum", fn)

    # ------------------------------------------------------------------
    # Combined 3D spiral scan callbacks
    # ------------------------------------------------------------------
    def _on_run_spiral(self, stage_toggle, xy_radius_entry, z_backward_entry,
                        num_turns_entry, points_per_turn_entry, move_button, result_label, output):
        stage = stage_toggle.value

        try:
            xy_radius = float(xy_radius_entry.value)
            z_backward = float(z_backward_entry.value)
            num_turns = float(num_turns_entry.value)
            points_per_turn = int(float(points_per_turn_entry.value))
        except ValueError:
            self.status_label.value = "Invalid number in one of the 3D spiral scan fields."
            return

        def fn():
            self._check_flc_ready()
            datapoints = self.aligner.spiral_scan_3d(
                stage, xy_radius, z_backward, num_turns=num_turns, points_per_turn=points_per_turn,
            )
            x0, y0, z0 = self.aligner.raster_fit_3d(datapoints)

            fig = go.Figure()
            fig.add_trace(go.Scatter3d(
                x=datapoints[:, 0], y=datapoints[:, 1], z=datapoints[:, 2],
                mode='markers',
                marker=dict(size=2, color=datapoints[:, 3], colorscale='Viridis',
                             opacity=0.8, colorbar=dict(title='Power')),
                name='Datapoints',
            ))
            fig.add_trace(go.Scatter3d(
                x=[x0], y=[y0], z=[z0],
                mode='markers',
                marker=dict(size=8, color='red', symbol='diamond'),
                name='3D Gaussian center',
            ))
            fig.update_layout(
                title_text=f"3D Spiral Scan - stage '{stage}'",
                width=580, height=580,
                scene=dict(
                    aspectmode='cube',
                    xaxis_title='X (\u03bcm)', yaxis_title='Y (\u03bcm)', zaxis_title='Z (\u03bcm)',
                ),
            )

            self._spiral_result = {'stage': stage, 'x0': x0, 'y0': y0, 'z0': z0}

            with output:
                output.clear_output(wait=True)
                print(f"3D gaussian fit center (stage '{stage}'): "
                      f"X = {x0:.3f} \u03bcm, Y = {y0:.3f} \u03bcm, Z = {z0:.3f} \u03bcm")
                fig.show()

            result_label.value = f"Center: X={x0:.3f}, Y={y0:.3f}, Z={z0:.3f} \u03bcm"
            move_button.disabled = False

        self._run_async(f"3D spiral scan '{stage}'", fn)

    def _on_move_spiral(self, result_label):
        if self._spiral_result is None:
            return
        stage = self._spiral_result['stage']
        x0 = self._spiral_result['x0']
        y0 = self._spiral_result['y0']
        z0 = self._spiral_result['z0']

        def fn():
            self.stg.move_relative(stage, 'X', x0, wait=True)
            self.stg.move_relative(stage, 'Y', y0, wait=True)
            self.stg.move_relative(stage, 'Z', z0, wait=True)
            result_label.value = f"Moved '{stage}' to X={x0:.3f}, Y={y0:.3f}, Z={z0:.3f} \u03bcm"

        self._run_async(f"move '{stage}' to 3D maximum", fn)
