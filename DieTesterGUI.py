"""
DieTesterGUI.py

Standalone desktop GUI (NOT a notebook) consolidating everything currently spread
across main_v5.ipynb into one tabbed PyQt5 application.

Tabs
----
1. Connect & Initialize  - bring up camera, Suruga stages, Santec laser, optical
                            switch, and the alignment controller; shows a live
                            camera feed to confirm the camera connected.
2. Chip Alignment        - select the 4-corner template (as in main_v5), set
                            mainX/calX, run the angle calibration, and rotate the
                            chip mount to the calculated angle.
3. Stage Controls        - manual jog for input/output fiber (X/Y/Z), chip ('m'),
                            and camera ('c') stages.
4. Line Scan (X/Y)       - 1D X and Y line scans for the left/right fibers.
5. Raster & Z-Scan       - 2D raster scan + Z-scan for left/right fibers, with
                            switch-route / DAQ-channel selection (route '1'->ai0,
                            '2'->ai1, matching align_waveguide's own convention).
6. Run / Save            - choose/create the save folder, then run coupling
                            optimization for one waveguide or the whole chip,
                            exactly as align_waveguide / run_all_waveguides do in
                            main_v5 (prints device_no + insertion loss, saves
                            transfer-function plots + CSVs).
7. Disconnect            - close every connected device cleanly.

Run with:   python DieTesterGUI.py
Requires:   PyQt5, matplotlib, numpy, pyvisa, nidaqmx, and the existing src/
            modules already used by main_v5.ipynb.

Every device/class this GUI depends on has now been confirmed against your actual
source files:
  - RealtimeVideoCapture(name, resolution=(w, h)) -- `name` is passed straight to
    cv.VideoCapture(name) (usually an int index).
  - NIDAQPowermeter.PowermeterSystem(device_name, sample_rate, ai_channel) --
    used by WaveguideAlignmentController.set_channel() for alignment scans. This
    is a different class from the one below, used only for the transfer-function
    sweep.
  - The optical switch is 'USB0::0x0957::0x3718::MY51350815::INSTR' (a USB-
    connected Keysight-style instrument), opened as a plain pyvisa resource --
    now the default in Tab 1's switch field.
  - src.NIDAQ.USB6363() is the zero-arg DAQ class run_all_waveguides needs for
    daq_factory; it builds and assigns its own ai_task internally, so the bare
    class (no wrapper) is passed straight through.
Tab 6's "Run All Waveguides" is now fully wired, not a placeholder.

Tab 6 also has a transfer-function detector gain check (NewFocus 2051 on ai4):
if a sweep saturates (>= threshold, default 4.95 V) the user is prompted to step
the gain down (3e4 -> 3e3 -> ...) and the sweep is repeated, then prompted to
restore the normal gain. All sweeps are kept (device_no_<n>.csv,
device_no_<n>_gain3e3.csv, ...) and logged to gain_log.csv. 'Unattended mode'
skips the prompts and only logs saturation.

One thing worth flagging, found while wiring this up (in YOUR NIDAQ.py, not this
file): USB6363.close() checks for self.device/self.rm, neither of which the class
ever sets -- so it's a silent no-op and never actually calls self.ai_task.close().
Since run_all_waveguides creates a fresh nidaqmx.Task() per successfully-aligned
waveguide and calls daq.close() after each one, this could leak NI-DAQmx tasks
across a long full-chip run and eventually cause "resource already reserved"
errors. Not fixed here since it's in your NIDAQ.py, not this GUI -- ask if you'd
like that patched too.
"""

import sys
import os
import csv
import time
import traceback
import contextlib

import numpy as np
import pyvisa
import nidaqmx
from nidaqmx.constants import Edge

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 -- registers the 3d projection

from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal

# --- Project modules (same ones main_v5.ipynb imports) ---
from src.DieTesterInstrument import DieTesterStage
from src.FirstLightController import FirstLightController
from src.AutoAlignController import WaveguideAlignmentController, CHIP_LAYOUTS, DEFAULT_CHIP_LAYOUT
from src.ChipAlignmentController import ChipAlignmentController
from src.SoftwareFence import SoftwareFence
from src.NIDAQPowermeter import PowermeterSystem
from NIDAQ import USB6363  # NIDAQ.py lives alongside this script, not in src/
from SantecTunableLaser import TSL  # also lives alongside this script, not in src/

try:
    from src.RealtimeVideoCapture import RealtimeVideoCapture
except ImportError:
    RealtimeVideoCapture = None  # Tab 1 will report this clearly if it's missing.


# =============================================================================
# Small reusable helpers
# =============================================================================

def numpy_image_to_qpixmap(img: np.ndarray) -> QtGui.QPixmap:
    """Convert a grayscale or BGR/RGB numpy image to a QPixmap for display in a QLabel."""
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        h, w = img.shape
        qimg = QtGui.QImage(img.data, w, h, w, QtGui.QImage.Format_Grayscale8)
    else:
        h, w, ch = img.shape
        bytes_per_line = ch * w
        fmt = QtGui.QImage.Format_RGB888
        qimg = QtGui.QImage(img.data, w, h, bytes_per_line, fmt)
    return QtGui.QPixmap.fromImage(qimg.copy())  # .copy() so it owns its own buffer


class MplPointSelector(QtWidgets.QWidget):
    """
    Minimal replacement for the notebook's MultiImagePointSelector: shows one
    image in an embedded matplotlib canvas and lets the user click exactly
    `points_per_image` points on it. Call `.get_points()` once `.done` fires
    (connect to the `points_selected` signal, or just poll `.is_done()`).
    """
    points_selected = pyqtSignal(list)

    def __init__(self, title="Click the requested points", points_per_image=4, parent=None):
        super().__init__(parent)
        self.points_per_image = points_per_image
        self._points = []

        layout = QtWidgets.QVBoxLayout(self)
        self.label = QtWidgets.QLabel(title)
        layout.addWidget(self.label)

        self.figure = Figure(figsize=(5, 4))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        layout.addWidget(self.canvas)

        self.reset_button = QtWidgets.QPushButton("Reset points")
        self.reset_button.clicked.connect(self.reset_points)
        layout.addWidget(self.reset_button)

        self.canvas.mpl_connect('button_press_event', self._on_click)
        self._img = None

    def set_image(self, img: np.ndarray):
        self._points = []
        self._img = img
        self.ax.clear()
        self.ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
        self.ax.set_title(f"Click {self.points_per_image} point(s)  (0/{self.points_per_image})")
        self.canvas.draw()

    def reset_points(self):
        self._points = []
        if self._img is not None:
            self.set_image(self._img)

    def _on_click(self, event):
        if event.inaxes != self.ax or self._img is None:
            return
        if event.xdata is None or event.ydata is None:
            return  # click landed outside the image's data coordinates
        if len(self._points) >= self.points_per_image:
            return
        # Store as (row, col) -- matching the real MultiImagePointSelector's
        # convention (InteractivePlots.py: x, y = event.ydata, event.xdata),
        # NOT matplotlib's native (xdata, ydata) = (col, row). generate_template
        # and other ChipAlignmentController/SoftwareFence methods index points
        # as [row, col], so storing them the other way silently sliced the
        # wrong axes (producing a garbled, wrong-shaped template). Plotting the
        # marker still needs (col, row) for correct on-image placement.
        col_px, row_px = int(round(event.xdata)), int(round(event.ydata))
        self._points.append((row_px, col_px))
        self.ax.plot(col_px, row_px, 'r+', markersize=12, markeredgewidth=2)
        self.ax.set_title(f"Click {self.points_per_image} point(s)  "
                           f"({len(self._points)}/{self.points_per_image})")
        self.canvas.draw()
        if len(self._points) == self.points_per_image:
            self.points_selected.emit(self._points)

    def is_done(self):
        return len(self._points) == self.points_per_image

    def get_points(self):
        return list(self._points)


class _PrintCapture(QtCore.QObject):
    """
    A file-like object that emits a Qt signal for every write() call, so
    print() statements inside library code (align_waveguide, run_all_waveguides
    both print device_no/insertion-loss progress) can be captured and shown
    live in the GUI instead of going to the console and being lost. Emitted
    from the Worker thread; Qt auto-queues delivery to the slot's own thread
    (the GUI thread here), so connecting it normally is thread-safe.
    """
    text_written = pyqtSignal(str)

    def write(self, text):
        if text:
            self.text_written.emit(text)

    def flush(self):
        pass


class Worker(QThread):
    """Runs a blocking callable off the GUI thread so the app never freezes
    during a hardware operation (connect, scan, full-chip run, etc.)."""
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.finished_ok.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class FencedDieTesterStage:
    """
    Thin transparent wrapper around a real DieTesterStage. Every attribute
    access (query_position, set_speed, dev1..dev5, allocation, close, stop,
    initialize, ...) passes straight through to the real stage via
    __getattr__, EXCEPT move_relative and move_absolute, which clamp against
    the owning DieTesterGUI's Z fence before delegating the actual move.

    Deliberately clamps rather than raises: a move that would exceed the
    fence ceiling is shortened to go only as far as the ceiling allows (never
    extended, never reversed) -- it is NOT blocked outright and does NOT raise
    an exception. This matters specifically for run_all_waveguides: an
    exception there would propagate up and abort the entire multi-waveguide
    loop, stopping alignment on every remaining waveguide, which is the
    opposite of what the fence is for. Clamping keeps the fiber from ever
    going past the ceiling while letting the calling code (a Z-scan, an
    automated alignment loop, a manual jog) continue normally with whatever
    position it actually ended up at.

    Confirmed from FirstLightController.scan_path: both legs of every Z-scan
    (the forward safety tick and the backward sweep) call
    self.stg.move_relative(stage, axis, d, wait=False) directly -- the same
    top-level API as a manual jog -- so wrapping just these two methods here
    is sufficient to cover Z-scans, 'Move to Maximum', manual jogs, and
    align_waveguide/run_all_waveguides uniformly, with no changes needed to
    AutoAlignController.py or FirstLightController.py.
    """

    def __init__(self, real_stage, gui_ref):
        object.__setattr__(self, '_real_stage', real_stage)
        object.__setattr__(self, '_gui_ref', gui_ref)

    def __getattr__(self, name):
        return getattr(self._real_stage, name)

    def move_relative(self, stage, axis, distance, wait=False):
        if axis.upper() == 'Z' and stage.lower() in ('l', 'r'):
            current_z = self._real_stage.query_position(stage)[2]
            distance = self._gui_ref._clamp_z_distance(stage, current_z, distance)
        return self._real_stage.move_relative(stage, axis, distance, wait=wait)

    def move_absolute(self, stage, x=None, y=None, z=None, r=None, wait=False):
        if z is not None and stage.lower() in ('l', 'r'):
            current_z = self._real_stage.query_position(stage)[2]
            z = current_z + self._gui_ref._clamp_z_distance(stage, current_z, z - current_z)
        return self._real_stage.move_absolute(stage, x=x, y=y, z=z, r=r, wait=wait)


def embed_figure(layout: QtWidgets.QLayout, figsize=(5, 4)):
    """Create a matplotlib Figure + FigureCanvas, add it to `layout`, and return (fig, ax, canvas)."""
    fig = Figure(figsize=figsize)
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)
    layout.addWidget(canvas)
    return fig, ax, canvas


# =============================================================================
# Main window
# =============================================================================

class DieTesterGUI(QtWidgets.QMainWindow):

    # Matches align_waveguide's own convention: route '1' -> femto (ai0), '2' -> log (ai1).
    # Route '3' is reserved for the transfer-function path (handled in Tab 6, not here).
    ROUTE_TO_CHANNEL = {'1': 'ai0', '2': 'ai1'}

    # Emitted from _clamp_z_distance, which runs on background worker threads
    # (any Z move, including everything inside run_all_waveguides); Qt
    # auto-queues delivery to the GUI thread, so connecting it to a normal
    # status-bar update is thread-safe without any extra locking.
    z_fence_warning_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Die Tester Control Panel")
        self.resize(1400, 900)
        self.z_fence_warning_signal.connect(self.statusBar().showMessage)

        # Device handles -- all None until Tab 1's Connect buttons are used.
        self.stg = None
        self.cap = None
        self.tsl = None
        self.switch = None
        self.aligner = None       # WaveguideAlignmentController

        # Z-fence (crash protection): absolute Z ceiling (um) per stage, None =
        # not set / not enforced. +Z moves toward the sample (confirmed in
        # DieTesterInstrument.allocation()'s docstring), so a move is blocked
        # if it would push Z ABOVE this ceiling. Set via Tab 6's "Set Z Fence
        # Here" buttons, which read the current Z and add Z_FENCE_MARGIN_UM --
        # i.e. the fence allows getting up to that much CLOSER than the
        # position it was set at, but never closer than that.
        self.z_fence_ceiling = {'l': None, 'r': None}

        # Set True by "Stop After Current Waveguide" (Tab 6); checked by
        # run_all_waveguides between iterations via its stop_check callback, so
        # the loop finishes whatever waveguide is already in progress and then
        # stops cleanly, rather than aborting mid-alignment.
        self._stop_all_waveguides_requested = False
        self.chip_ctrl = None     # ChipAlignmentController
        self.fence = None         # SoftwareFence
        self.folder_path = None
        self.csv_file_path = None

        self._camera_timer = QTimer()
        self._camera_timer.timeout.connect(self._update_camera_frame)

        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)

        self.tabs.addTab(self._build_tab_connect(), "1. Connect")
        self.tabs.addTab(self._build_tab_chip_alignment(), "2. Chip Alignment")
        self.tabs.addTab(self._build_tab_stage_controls(), "3. Stage Controls")
        self.tabs.addTab(self._build_tab_line_scan(), "4. Line Scan (X/Y)")
        self.tabs.addTab(self._build_tab_raster_zscan(), "5. Raster && Z-Scan")
        self.tabs.addTab(self._build_tab_run_save(), "6. Run / Save")
        self.tabs.addTab(self._build_tab_disconnect(), "7. Disconnect")

        self.statusBar().showMessage("Ready.")

    # -------------------------------------------------------------------
    # Small shared helpers
    # -------------------------------------------------------------------
    def _run_async(self, fn, on_ok=None, on_err=None, busy_message="Working..."):
        """Fire `fn` on a Worker thread; keep a reference so it isn't garbage-collected."""
        self.statusBar().showMessage(busy_message)
        worker = Worker(fn)
        worker.finished_ok.connect(lambda result: self._async_done(result, on_ok))
        worker.failed.connect(lambda tb: self._async_failed(tb, on_err))
        self._active_worker = worker  # keep alive
        worker.start()

    def _async_done(self, result, on_ok):
        self.statusBar().showMessage("Done.")
        if on_ok is not None:
            on_ok(result)

    def _async_failed(self, tb, on_err):
        self.statusBar().showMessage("ERROR -- see dialog.")
        QtWidgets.QMessageBox.critical(self, "Error", tb)
        if on_err is not None:
            on_err(tb)

    def _require_aligner(self):
        if self.aligner is None:
            QtWidgets.QMessageBox.warning(self, "Not connected",
                                           "Connect devices in Tab 1 first.")
            return False
        return True

    def _clamp_z_distance(self, stage, current_z, requested_distance):
        """
        Return the actual Z distance to move for stage, given the requested
        one: unchanged if it stays within the fence ceiling, otherwise
        shortened to go only as far as the ceiling allows (0 if already at or
        past it). Never raises -- see FencedDieTesterStage's docstring for why
        this must not abort the caller (a Z-scan or an automated multi-
        waveguide loop) just because one move got capped.

        No-op (returns requested_distance unchanged) if no fence is set for
        this stage, or if the move doesn't approach the ceiling at all.
        """
        ceiling = self.z_fence_ceiling.get(stage)
        if ceiling is None:
            return requested_distance

        projected_z = current_z + requested_distance
        if projected_z <= ceiling:
            return requested_distance  # within bounds, nothing to clamp

        clamped_distance = ceiling - current_z  # exactly reach the ceiling, no further
        self.z_fence_warning_signal.emit(
            f"Z-fence: '{stage}' move clamped from {requested_distance:+.4f} to "
            f"{clamped_distance:+.4f} um (ceiling {ceiling:.4f} um) -- continuing."
        )
        return clamped_distance

    def _require_flc_ready(self):
        """
        x_scan_verbose/y_scan_verbose/raster_scan/z_scan_verbose all go through
        self.aligner.flc, which is None until set_channel() has been called at
        least once (it's what builds flc internally). Building the aligner in
        Tab 1 does NOT call set_channel() -- that only happens via Tab 5's
        "Apply Route + Channel" button -- so this must be checked separately
        from _require_aligner(), or the scan raises a confusing AttributeError
        on self.flc.scan_path instead of a clear message.
        """
        if not self._require_aligner():
            return False
        if self.aligner.flc is None:
            QtWidgets.QMessageBox.warning(
                self, "DAQ channel not set",
                "No DAQ channel/route selected yet. Click 'Apply Route + Channel' "
                "(in this tab, or Tab 5) at least once before running a scan."
            )
            return False
        return True

    # =====================================================================
    # TAB 1 -- Connect & Initialize
    # =====================================================================
    def _build_tab_connect(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(w)

        # --- Left column: connection controls ---
        form_box = QtWidgets.QGroupBox("Connections")
        form = QtWidgets.QFormLayout(form_box)

        self.com1_edit = QtWidgets.QLineEdit("17")
        self.com2_edit = QtWidgets.QLineEdit("20")
        self.com3_edit = QtWidgets.QLineEdit("18")
        self.com4_edit = QtWidgets.QLineEdit("19")
        self.com_cam_edit = QtWidgets.QLineEdit("4")
        form.addRow("Stage COM1 (l XY):", self.com1_edit)
        form.addRow("Stage COM2 (r XY):", self.com2_edit)
        form.addRow("Stage COM3 (chip/rot):", self.com3_edit)
        form.addRow("Stage COM4 (Z):", self.com4_edit)
        form.addRow("Camera stage COM (optional):", self.com_cam_edit)
        self.stage_connect_btn = QtWidgets.QPushButton("Connect Suruga Stages")
        self.stage_connect_btn.clicked.connect(self._on_connect_stages)
        form.addRow(self.stage_connect_btn)
        self.stage_status = QtWidgets.QLabel("Not connected.")
        form.addRow("Status:", self.stage_status)

        form.addRow(QtWidgets.QFrame())  # spacer

        # RealtimeVideoCapture(name, resolution=(1920.0, 1080.0)) -- `name` is passed
        # straight to cv.VideoCapture(name), so this is usually just an integer index
        # (0, 1, ...) but can also be a device path/string if yours needs one.
        self.camera_index_edit = QtWidgets.QLineEdit("1")
        form.addRow("Camera index / name:", self.camera_index_edit)
        self.camera_res_w_edit = QtWidgets.QLineEdit("1920")
        self.camera_res_h_edit = QtWidgets.QLineEdit("1080")
        res_row = QtWidgets.QHBoxLayout()
        res_row.addWidget(self.camera_res_w_edit)
        res_row.addWidget(QtWidgets.QLabel("x"))
        res_row.addWidget(self.camera_res_h_edit)
        form.addRow("Resolution (w x h):", res_row)
        self.camera_connect_btn = QtWidgets.QPushButton("Connect Camera")
        self.camera_connect_btn.clicked.connect(self._on_connect_camera)
        form.addRow(self.camera_connect_btn)
        self.camera_status = QtWidgets.QLabel("Not connected.")
        form.addRow("Status:", self.camera_status)

        form.addRow(QtWidgets.QFrame())

        # Connected over LAN (TCPIP/SOCKET), not serial -- confirmed from main_v5:
        #   TSL770 = SantecTunableLaser.TSL('TCPIP0::10.101.0.157::64000::SOCKET')
        self.tsl_address_edit = QtWidgets.QLineEdit("TCPIP0::10.101.0.157::64000::SOCKET")
        form.addRow("Santec TSL770 VISA address:", self.tsl_address_edit)
        self.tsl_connect_btn = QtWidgets.QPushButton("Connect Santec Laser")
        self.tsl_connect_btn.clicked.connect(self._on_connect_tsl)
        form.addRow(self.tsl_connect_btn)
        self.tsl_status = QtWidgets.QLabel("Not connected.")
        form.addRow("Status:", self.tsl_status)

        form.addRow(QtWidgets.QFrame())

        self.switch_addr_edit = QtWidgets.QLineEdit("USB0::0x0957::0x3718::MY51350815::INSTR")
        form.addRow("Optical switch VISA address:", self.switch_addr_edit)
        self.switch_connect_btn = QtWidgets.QPushButton("Connect Switch")
        self.switch_connect_btn.clicked.connect(self._on_connect_switch)
        form.addRow(self.switch_connect_btn)
        self.switch_status = QtWidgets.QLabel("Not connected.")
        form.addRow("Status:", self.switch_status)

        form.addRow(QtWidgets.QFrame())

        self.daq_device_edit = QtWidgets.QLineEdit("Dev1")
        form.addRow("DAQ device name:", self.daq_device_edit)

        # Chip layout: decides every chip-stage move between device numbers (Move to
        # Waveguide #, Run All Waveguides) -- see ChipLayout in AutoAlignController.
        self.chip_layout_combo = QtWidgets.QComboBox()
        self.chip_layout_combo.addItems(list(CHIP_LAYOUTS.keys()))
        self.chip_layout_combo.setCurrentText(DEFAULT_CHIP_LAYOUT)
        self.chip_layout_combo.currentTextChanged.connect(self._on_layout_changed)
        form.addRow("Chip layout:", self.chip_layout_combo)

        # inp_pow is computed from a lookup-table CSV in main_v5, not typed in by
        # hand: tap_data = np.loadtxt(csv, delimiter=',', skiprows=1); find the row
        # whose wavelength column is closest to the target wavelength, +5 rows "to
        # get the correct middle", then inp_pow = tap_data[idx, 2] * 1e3 (W -> mW).
        self.inp_pow_csv_edit = QtWidgets.QLineEdit(
            "characterization_data/lut_aftBOA_aftLensedFiber.csv"
        )
        browse_csv_btn = QtWidgets.QPushButton("Browse...")
        browse_csv_btn.clicked.connect(self._on_browse_inp_pow_csv)
        csv_row = QtWidgets.QHBoxLayout()
        csv_row.addWidget(self.inp_pow_csv_edit)
        csv_row.addWidget(browse_csv_btn)
        form.addRow("Input power lookup CSV:", csv_row)

        self.inp_pow_wavelength_edit = QtWidgets.QLineEdit("1.56e-6")
        form.addRow("Lookup wavelength (m):", self.inp_pow_wavelength_edit)

        compute_inp_pow_btn = QtWidgets.QPushButton("Compute Input Power from CSV")
        compute_inp_pow_btn.clicked.connect(self._on_compute_inp_pow)
        form.addRow(compute_inp_pow_btn)

        self.inp_pow_edit = QtWidgets.QLineEdit("")
        form.addRow("Input power after lensed fiber (mW):", self.inp_pow_edit)
        self.aligner_build_btn = QtWidgets.QPushButton("Build Aligner / Chip-Alignment / Fence")
        self.aligner_build_btn.clicked.connect(self._on_build_aligner)
        form.addRow(self.aligner_build_btn)
        self.aligner_status = QtWidgets.QLabel("Not built.")
        form.addRow("Status:", self.aligner_status)

        layout.addWidget(form_box, 1)

        # --- Right column: live camera feed ---
        cam_box = QtWidgets.QGroupBox("Live Camera Feed")
        cam_layout = QtWidgets.QVBoxLayout(cam_box)
        self.camera_label = QtWidgets.QLabel("No camera feed yet.")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(480, 360)
        self.camera_label.setStyleSheet("background-color: #222; color: white;")
        cam_layout.addWidget(self.camera_label)
        layout.addWidget(cam_box, 1)

        return w

    def _on_connect_stages(self):
        try:
            com1 = int(self.com1_edit.text())
            com2 = int(self.com2_edit.text())
            com3 = int(self.com3_edit.text())
            com4 = int(self.com4_edit.text())
            com_cam_text = self.com_cam_edit.text().strip()
            com_cam = int(com_cam_text) if com_cam_text else None
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "COM ports must be integers.")
            return

        def fn():
            real_stage = DieTesterStage(com1, com2, com3, com4, com_cam=com_cam)
            # Wrap immediately: everything built afterward (aligner, chip_ctrl,
            # fence) gets self.stg, so they transparently inherit Z-fence
            # enforcement without any awareness of the wrapper.
            return FencedDieTesterStage(real_stage, self)

        def on_ok(stg):
            self.stg = stg
            self.stage_status.setText("Connected.")

        self._run_async(fn, on_ok=on_ok, busy_message="Connecting Suruga stages...")

    def _on_connect_camera(self):
        if RealtimeVideoCapture is None:
            QtWidgets.QMessageBox.critical(
                self, "Missing module",
                "src.RealtimeVideoCapture could not be imported -- its source wasn't "
                "available when this GUI was generated. Please check the import path."
            )
            return

        cam_text = self.camera_index_edit.text().strip()
        try:
            # Accept either an integer index (most common) or a literal device string.
            cam_name = int(cam_text)
        except ValueError:
            cam_name = cam_text
        try:
            res_w = float(self.camera_res_w_edit.text())
            res_h = float(self.camera_res_h_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Resolution must be numbers.")
            return

        def fn():
            return RealtimeVideoCapture(cam_name, resolution=(res_w, res_h))

        def on_ok(cap):
            self.cap = cap
            self.camera_status.setText("Connected.")
            self._camera_timer.start(200)  # ~5 fps preview

        self._run_async(fn, on_ok=on_ok, busy_message="Connecting camera...")

    def _update_camera_frame(self):
        if self.cap is None:
            return
        try:
            img = self.cap.mean_capture(1, convert_to_grayscale=False)
            pixmap = numpy_image_to_qpixmap(img)
            self.camera_label.setPixmap(
                pixmap.scaled(self.camera_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        except Exception as e:
            self.camera_label.setText(f"Camera read error: {e}")

    def _on_connect_tsl(self):
        address = self.tsl_address_edit.text().strip()
        if not address:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Enter a VISA address.")
            return

        def fn():
            tsl = TSL(address)
            tsl.timeout = 5000  # matches main_v5's TSL770.timeout = 5000
            return tsl

        def on_ok(tsl):
            self.tsl = tsl
            self.tsl_status.setText("Connected.")

        self._run_async(fn, on_ok=on_ok, busy_message="Connecting Santec laser...")

    def _on_connect_switch(self):
        address = self.switch_addr_edit.text().strip()

        def fn():
            rm = pyvisa.ResourceManager()
            return rm.open_resource(address)

        def on_ok(switch):
            self.switch = switch
            self.switch_status.setText("Connected.")

        self._run_async(fn, on_ok=on_ok, busy_message="Connecting optical switch...")

    def _on_browse_inp_pow_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select input-power lookup CSV",
                                                          "", "CSV files (*.csv)")
        if path:
            self.inp_pow_csv_edit.setText(path)

    def _on_compute_inp_pow(self):
        csv_path = self.inp_pow_csv_edit.text().strip()
        try:
            target_wavelength = float(self.inp_pow_wavelength_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Wavelength must be a number.")
            return
        if not csv_path or not os.path.exists(csv_path):
            QtWidgets.QMessageBox.warning(self, "File not found", f"'{csv_path}' does not exist.")
            return

        try:
            tap_data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
            idx = np.argmin(np.abs(tap_data[:, 0] - target_wavelength))
            idx += 5  # to get the correct middle, matching main_v5
            inp_pow = tap_data[idx, 2] * 1e3  # W -> mW
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error reading CSV", str(e))
            return

        self.inp_pow_edit.setText(f"{inp_pow:.6g}")
        self.statusBar().showMessage(f"Input power computed: {inp_pow:.6g} mW")

    def _on_build_aligner(self):
        if self.stg is None or self.switch is None:
            QtWidgets.QMessageBox.warning(self, "Not ready",
                                           "Connect the stages and the switch first.")
            return

        inp_pow_text = self.inp_pow_edit.text().strip()
        inp_pow = float(inp_pow_text) if inp_pow_text else None
        device_name = self.daq_device_edit.text().strip() or "Dev1"

        try:
            self.aligner = WaveguideAlignmentController(
                self.stg, self.switch, device_name=device_name, sample_rate=5e3, inp_pow=inp_pow,
                layout=self._current_layout(),
            )
            if self.cap is not None:
                self.chip_ctrl = ChipAlignmentController(self.stg, self.cap)
                self.fence = SoftwareFence(self.stg, self.cap)
            self.aligner_status.setText("Built.")
            self.statusBar().showMessage("Aligner / chip-alignment / fence ready.")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", str(e))

    def _current_layout(self):
        return CHIP_LAYOUTS[self.chip_layout_combo.currentText()]

    def _on_layout_changed(self, name):
        """Propagate a new chip layout to the aligner and every layout-dependent widget."""
        layout = CHIP_LAYOUTS[name]
        if self.aligner is not None:
            self.aligner.layout = layout
        if hasattr(self, 'last_device_edit'):
            self.last_device_edit.setText(str(layout.num_devices))
        if hasattr(self, 'broad_raster_edit'):
            self.broad_raster_edit.setText(f"{layout.broad_raster_half_um:g}")
        if hasattr(self, 'chip_step_combo'):
            self._populate_chip_steps(layout)
        for update in getattr(self, '_device_label_updaters', []):
            update()
        self.statusBar().showMessage(f"Chip layout: {name}")

    # =====================================================================
    # TAB 2 -- Chip Alignment
    # =====================================================================
    def _build_tab_chip_alignment(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(w)

        # --- Left: controls + template preview ---
        controls = QtWidgets.QVBoxLayout()

        capture_btn = QtWidgets.QPushButton("Capture Image for Template Selection")
        capture_btn.clicked.connect(self._on_capture_for_template)
        controls.addWidget(capture_btn)

        self.template_selector = MplPointSelector(
            "Click the 4 corners of the calibration patch", points_per_image=4
        )
        controls.addWidget(self.template_selector)

        generate_template_btn = QtWidgets.QPushButton("Generate Template")
        generate_template_btn.clicked.connect(self._on_generate_template)
        controls.addWidget(generate_template_btn)

        # Shows the generated template crop with its center marked, so you can
        # verify the crop looks right before running the angle calibration.
        template_preview_box = QtWidgets.QGroupBox("Generated Template")
        template_preview_layout = QtWidgets.QVBoxLayout(template_preview_box)
        self.template_preview_fig, self.template_preview_ax, self.template_preview_canvas = \
            embed_figure(template_preview_layout, figsize=(3, 3))
        controls.addWidget(template_preview_box)

        form = QtWidgets.QFormLayout()
        self.mainX_edit = QtWidgets.QLineEdit("9300")
        self.calX_edit = QtWidgets.QLineEdit("80")
        form.addRow("mainX (um):", self.mainX_edit)
        form.addRow("calX (um):", self.calX_edit)
        controls.addLayout(form)

        # Matches ChipAlignmentController.run_angle_calibration's camera_focus_prompt:
        # after the mainX move, pause for the user to refocus before capturing the
        # third image, instead of just a fixed time.sleep(pause_time).
        self.camera_focus_prompt_checkbox = QtWidgets.QCheckBox(
            "Prompt to refocus camera after mainX move"
        )
        self.camera_focus_prompt_checkbox.setChecked(True)
        controls.addWidget(self.camera_focus_prompt_checkbox)

        run_calib_btn = QtWidgets.QPushButton("Run Angle Calibration")
        run_calib_btn.clicked.connect(self._on_run_angle_calibration)
        controls.addWidget(run_calib_btn)

        self.calib_result_label = QtWidgets.QLabel("No calibration run yet.")
        self.calib_result_label.setStyleSheet("font-weight: bold; font-size: 13px;")
        controls.addWidget(self.calib_result_label)

        rotate_btn = QtWidgets.QPushButton("Rotate Chip Mount to Calculated Angle")
        rotate_btn.clicked.connect(self._on_rotate_chip)
        controls.addWidget(rotate_btn)

        controls.addStretch(1)
        layout.addLayout(controls, 1)

        # --- Right: the 3 calibration images (Center 0 / After Cal Move / Center 1),
        # embedded directly instead of ChipAlignmentController.run_angle_calibration's
        # own plt.show() popup, plus a text log underneath.
        right_col = QtWidgets.QVBoxLayout()
        calib_fig_box = QtWidgets.QGroupBox("Angle Calibration Images")
        calib_fig_layout = QtWidgets.QVBoxLayout(calib_fig_box)
        self.calib_fig = Figure(figsize=(9, 3))
        self.calib_canvas = FigureCanvas(self.calib_fig)
        self.calib_axes = self.calib_fig.subplots(1, 3)
        calib_fig_layout.addWidget(self.calib_canvas)
        right_col.addWidget(calib_fig_box, 2)

        self.chip_align_output = QtWidgets.QTextEdit()
        self.chip_align_output.setReadOnly(True)
        right_col.addWidget(self.chip_align_output, 1)
        layout.addLayout(right_col, 1)

        self._last_calibration_deg = None
        return w

    def _on_capture_for_template(self):
        if self.chip_ctrl is None:
            QtWidgets.QMessageBox.warning(self, "Not ready", "Build the aligner in Tab 1 first "
                                           "(requires the camera to be connected too).")
            return

        def fn():
            return self.chip_ctrl.capture_image(10)

        def on_ok(img):
            self.template_selector.set_image(img)
            self._template_image = img

        self._run_async(fn, on_ok=on_ok, busy_message="Capturing image...")

    def _on_generate_template(self):
        if self.chip_ctrl is None:
            return
        if not self.template_selector.is_done():
            QtWidgets.QMessageBox.warning(self, "Not ready", "Click all 4 corner points first.")
            return

        # ChipAlignmentController expects a selector object with
        # .are_all_points_selected() / .get_points(); wrap our simple selector.
        class _SelectorShim:
            def __init__(self, points):
                self._points = points
            def are_all_points_selected(self):
                return True
            def get_points(self):
                return [self._points]

        self.chip_ctrl.template_selector = _SelectorShim(self.template_selector.get_points())
        try:
            template_img = self.chip_ctrl.generate_template(self._template_image)
            self.chip_align_output.append("Template generated successfully.")

            # Show the cropped template with its center marked.
            h, w_ = template_img.shape[:2]
            cx, cy = w_ / 2, h / 2
            self.template_preview_ax.clear()
            self.template_preview_ax.imshow(template_img, cmap='gray' if template_img.ndim == 2 else None)
            self.template_preview_ax.plot(cx, cy, 'r+', markersize=14, markeredgewidth=2)
            self.template_preview_ax.set_title("Template + center")
            self.template_preview_canvas.draw()
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", str(e))

    @QtCore.pyqtSlot()
    def _prompt_refocus_blocking(self):
        """
        GUI equivalent of ChipAlignmentController.run_angle_calibration's
        `input("Press enter once you have the camera in focus. ")` -- shown via
        invokeMethod with BlockingQueuedConnection, so the background worker
        thread calling this blocks (same as input() blocking the console) until
        the user clicks OK here on the GUI thread.
        """
        QtWidgets.QMessageBox.information(
            self, "Refocus camera",
            "Stage has moved by mainX. Please refocus the camera, then click OK to continue."
        )

    def _on_run_angle_calibration(self):
        if self.chip_ctrl is None:
            QtWidgets.QMessageBox.warning(self, "Not ready", "Build the aligner in Tab 1 first.")
            return
        try:
            mainX = float(self.mainX_edit.text())
            calX = float(self.calX_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "mainX/calX must be numbers.")
            return
        camera_focus_prompt = self.camera_focus_prompt_checkbox.isChecked()

        def fn():
            # Reimplements ChipAlignmentController.run_angle_calibration's own steps
            # (rather than calling it directly, which calls plt.show() and pops up a
            # separate native window) so the 3 images render in this tab's embedded
            # figure instead.
            ctrl = self.chip_ctrl
            move_calibration = np.array([calX, 0])
            move_main = np.array([mainX, 0])

            img_c0 = ctrl.capture_image(10)
            self.stg.move_relative('m', 'X', move_calibration[0], wait=True)
            time.sleep(0.5)
            img_c0_move = ctrl.capture_image(10)
            self.stg.move_relative('m', 'X', move_main[0] - move_calibration[0], wait=True)
            if camera_focus_prompt:
                QtCore.QMetaObject.invokeMethod(
                    self, "_prompt_refocus_blocking", QtCore.Qt.BlockingQueuedConnection
                )
            else:
                time.sleep(0.5)
            img_c1 = ctrl.capture_image(10)
            self.stg.move_relative('m', 'X', -move_main[0], wait=False)

            c0 = np.array(ctrl.match_pattern_center(img_c0))
            c0_move = np.array(ctrl.match_pattern_center(img_c0_move))
            c1 = np.array(ctrl.match_pattern_center(img_c1))

            deg = ctrl.calculate_rotation(move_calibration, move_main, c0, c0_move, c1)
            return deg, (img_c0, c0), (img_c0_move, c0_move), (img_c1, c1)

        def on_ok(result):
            deg, (img_c0, c0), (img_c0_move, c0_move), (img_c1, c1) = result

            for ax in self.calib_axes:
                ax.clear()
            self.calib_axes[0].imshow(img_c0)
            self.calib_axes[0].scatter(c0[1], c0[0], c='r')
            self.calib_axes[0].set_title("Center 0")
            self.calib_axes[1].imshow(img_c0_move)
            self.calib_axes[1].scatter(c0_move[1], c0_move[0], c='r')
            self.calib_axes[1].set_title("Center 0 After Calibration Move")
            self.calib_axes[2].imshow(img_c1)
            self.calib_axes[2].scatter(c1[1], c1[0], c='r')
            self.calib_axes[2].set_title("Center 1")
            self.calib_fig.tight_layout()
            self.calib_canvas.draw()

            self._last_calibration_deg = deg
            self.calib_result_label.setText(f"Calculated rotation: {deg:.4f} degrees")
            self.chip_align_output.append(f"Angle calibration result: {deg:.4f} degrees")

        self._run_async(fn, on_ok=on_ok, busy_message="Running angle calibration...")

    def _on_rotate_chip(self):
        if self.stg is None:
            return
        if self._last_calibration_deg is None:
            QtWidgets.QMessageBox.warning(self, "Not ready", "Run the angle calibration first.")
            return

        def fn():
            self.stg.move_relative_rotation(self._last_calibration_deg, wait=True)

        def on_ok(_):
            self.chip_align_output.append(
                f"Rotated chip mount by {self._last_calibration_deg:.4f} degrees."
            )

        self._run_async(fn, on_ok=on_ok, busy_message="Rotating chip mount...")

    # =====================================================================
    # TAB 3 -- Stage Controls
    # =====================================================================
    def _build_tab_stage_controls(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(w)

        layout.addWidget(self._build_jog_panel('l', "Input Fiber (l)", ['X', 'Y', 'Z']))
        layout.addWidget(self._build_jog_panel('r', "Output Fiber (r)", ['X', 'Y', 'Z']))
        layout.addWidget(self._build_chip_panel())
        layout.addWidget(self._build_camera_panel())

        return w

    def _build_jog_panel(self, stage, title, axes):
        box = QtWidgets.QGroupBox(title)
        layout = QtWidgets.QVBoxLayout(box)

        entries = {}
        for axis in axes:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel(f"{axis}:"))
            entry = QtWidgets.QLineEdit("0")
            entries[axis] = entry
            row.addWidget(entry)
            move_btn = QtWidgets.QPushButton("Move")
            move_btn.clicked.connect(lambda _, s=stage, a=axis, e=entry: self._on_jog_move(s, a, e))
            row.addWidget(move_btn)
            layout.addLayout(row)

        pos_label = QtWidgets.QLabel("pos: (not read yet)")
        layout.addWidget(pos_label)
        refresh_btn = QtWidgets.QPushButton("Refresh position")
        refresh_btn.clicked.connect(lambda _, s=stage, pl=pos_label: self._on_jog_refresh(s, pl))
        layout.addWidget(refresh_btn)

        layout.addStretch(1)
        return box

    def _build_chip_panel(self):
        """
        Chip ('m') panel: the step options are the current chip layout's
        device-to-device steps plus its set pitch (SCG TFLN 2026: 5, 7, 225, 254;
        previous chip: 8, 246, 254), plus a Custom option with its own distance
        field. Direction (+/-) is separate.
        """
        box = QtWidgets.QGroupBox("Chip ('m')")
        layout = QtWidgets.QVBoxLayout(box)

        step_row = QtWidgets.QHBoxLayout()
        self.chip_step_combo = QtWidgets.QComboBox()
        step_row.addWidget(QtWidgets.QLabel("Step (um):"))
        step_row.addWidget(self.chip_step_combo)
        layout.addLayout(step_row)

        custom_row = QtWidgets.QHBoxLayout()
        self.chip_custom_edit = QtWidgets.QLineEdit("0")
        self.chip_custom_edit.setEnabled(False)
        custom_row.addWidget(QtWidgets.QLabel("Custom (um):"))
        custom_row.addWidget(self.chip_custom_edit)
        layout.addLayout(custom_row)

        def on_step_changed(text):
            self.chip_custom_edit.setEnabled(text == 'Custom')
        self.chip_step_combo.currentTextChanged.connect(on_step_changed)
        self._populate_chip_steps(self._current_layout())

        dir_row = QtWidgets.QHBoxLayout()
        self.chip_dir_combo = QtWidgets.QComboBox()
        self.chip_dir_combo.addItems(['+', '-'])
        dir_row.addWidget(QtWidgets.QLabel("Direction:"))
        dir_row.addWidget(self.chip_dir_combo)
        layout.addLayout(dir_row)

        move_btn = QtWidgets.QPushButton("Move Chip")
        move_btn.clicked.connect(self._on_chip_move)
        layout.addWidget(move_btn)

        self.chip_pos_label = QtWidgets.QLabel("pos: (not read yet)")
        layout.addWidget(self.chip_pos_label)
        refresh_btn = QtWidgets.QPushButton("Refresh position")
        refresh_btn.clicked.connect(lambda: self._on_jog_refresh('m', self.chip_pos_label))
        layout.addWidget(refresh_btn)

        layout.addWidget(self._build_chip_preset_row(
            "Chip Out", "-35000", "chip_out_edit"))
        layout.addWidget(self._build_chip_preset_row(
            "Top Alignment Mark", "31252", "chip_top_mark_edit"))
        layout.addWidget(self._build_chip_preset_row(
            "Move to First Waveguide", "-8628", "chip_first_wvg_edit"))

        layout.addWidget(self._build_waveguide_move_box('wvg_current_edit_stage', 'wvg_target_edit_stage'))

        layout.addStretch(1)
        return box

    def _build_chip_preset_row(self, label, default_value, edit_attr):
        """
        One row: a signed default-distance field (editable) + a button that
        moves the chip stage by exactly that value. Used for the Chip Out, Top
        Alignment Mark, and Move to First Waveguide presets -- each is just a
        fixed, user-editable relative move on 'm'/'X', same speed-setting
        convention as the regular chip Move button.
        """
        row_box = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(row_box)
        row.setContentsMargins(0, 0, 0, 0)
        edit = QtWidgets.QLineEdit(default_value)
        setattr(self, edit_attr, edit)
        btn = QtWidgets.QPushButton(label)
        btn.clicked.connect(lambda _, e=edit, lbl=label: self._on_chip_preset_move(e, lbl))
        row.addWidget(btn)
        row.addWidget(QtWidgets.QLabel("(um):"))
        row.addWidget(edit)
        return row_box

    def _on_chip_preset_move(self, edit, label):
        if self.stg is None:
            QtWidgets.QMessageBox.warning(self, "Not connected", "Connect the stages in Tab 1 first.")
            return
        try:
            distance = float(edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", f"'{edit.text()}' is not a number.")
            return

        def fn():
            self.stg.set_speed('m', 9)
            self.stg.move_relative('m', 'X', distance, wait=True)
            return self.stg.query_position('m')

        def on_ok(pos):
            self.chip_pos_label.setText(f"pos: {pos}")

        self._run_async(fn, on_ok=on_ok, busy_message=f"{label}: moving chip by {distance:+g} um...")

    def _populate_chip_steps(self, layout):
        self.chip_step_combo.blockSignals(True)
        self.chip_step_combo.clear()
        self.chip_step_combo.addItems([f"{d:g}" for d in layout.step_distances()] + ['Custom'])
        self.chip_step_combo.blockSignals(False)
        self.chip_custom_edit.setEnabled(False)

    def compute_waveguide_distance(self, current_no, target_no):
        """
        Chip-stage translation (um) from device `current_no` to `target_no`, using
        the chip layout selected in Tab 1 (ChipLayout.move_distance): computed from
        each device's absolute position, so any current/target pair is exact.

        SCG TFLN 2026: position(n) = 254*((n-1)//6) + [0, 5, 12, 17, 24, 29][(n-1)%6].
        Moving to a HIGHER device number is a NEGATIVE stage move, e.g. 1 -> 13
        (T01 bottom -> P01 bottom) = -508 um, 1 -> 210 = -8665 um.
        """
        return self._current_layout().move_distance(current_no, target_no)

    def _build_waveguide_move_box(self, current_attr='wvg_current_edit', target_attr='wvg_target_edit'):
        """
        'Move to waveguide #' calculator: given the device the chip is
        currently at and the device to move to, computes and applies the
        chip-stage translation via compute_waveguide_distance(). Used
        identically in both the Stage Controls tab and the Run/Save tab;
        current_attr/target_attr let each copy keep its own independent pair
        of widgets rather than colliding on the same self.* attribute names.
        """
        box = QtWidgets.QGroupBox("Move to Waveguide #")
        layout = QtWidgets.QVBoxLayout(box)
        form = QtWidgets.QFormLayout()
        current_edit = QtWidgets.QLineEdit("1")
        target_edit = QtWidgets.QLineEdit("1")
        setattr(self, current_attr, current_edit)
        setattr(self, target_attr, target_edit)
        form.addRow("Current device #:", current_edit)
        form.addRow("Move to device #:", target_edit)
        layout.addLayout(form)

        info_label = QtWidgets.QLabel("")
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        def update_info():
            lay = self._current_layout()
            try:
                c, t = int(current_edit.text()), int(target_edit.text())
            except ValueError:
                info_label.setText("Enter integer device numbers.")
                return
            if not (1 <= c <= lay.num_devices and 1 <= t <= lay.num_devices):
                info_label.setText(f"Device numbers must be 1-{lay.num_devices} for this layout.")
                return
            info_label.setText(f"Now: {c} = {lay.describe(c)}\n"
                               f"Target: {t} = {lay.describe(t)}\n"
                               f"Chip move: {lay.move_distance(c, t):+g} um")

        current_edit.textChanged.connect(lambda _: update_info())
        target_edit.textChanged.connect(lambda _: update_info())
        self._device_label_updaters = getattr(self, '_device_label_updaters', []) + [update_info]
        update_info()
        move_btn = QtWidgets.QPushButton("Move to Device")
        move_btn.clicked.connect(
            lambda _, ce=current_edit, te=target_edit: self._on_move_to_waveguide(ce, te)
        )
        layout.addWidget(move_btn)
        return box

    def _on_move_to_waveguide(self, current_edit, target_edit):
        if self.stg is None:
            QtWidgets.QMessageBox.warning(self, "Not connected", "Connect the stages in Tab 1 first.")
            return
        try:
            current_no = int(current_edit.text())
            target_no = int(target_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Device numbers must be integers.")
            return
        n_max = self._current_layout().num_devices
        if not (1 <= current_no <= n_max and 1 <= target_no <= n_max):
            QtWidgets.QMessageBox.warning(self, "Invalid input",
                                           f"Device numbers must be 1-{n_max} for this chip layout.")
            return

        distance = self.compute_waveguide_distance(current_no, target_no)

        def fn():
            self.stg.set_speed('m', 9)
            self.stg.move_relative('m', 'X', distance, wait=True)
            return self.stg.query_position('m')

        def on_ok(pos):
            if hasattr(self, 'chip_pos_label'):
                self.chip_pos_label.setText(f"pos: {pos}")
            if hasattr(self, 'device_no_edit'):
                self.device_no_edit.setText(str(target_no))  # ready for "Run Current Waveguide"
            self.statusBar().showMessage(
                f"Moved from device {current_no} to {target_no} ({distance:+g} um)."
            )
            current_edit.setText(str(target_no))  # so the next move chains correctly

        self._run_async(fn, on_ok=on_ok,
                        busy_message=f"Moving device {current_no} -> {target_no} ({distance:+g} um)...")

    def _on_chip_move(self):
        if self.stg is None:
            QtWidgets.QMessageBox.warning(self, "Not connected", "Connect the stages in Tab 1 first.")
            return

        step_sel = self.chip_step_combo.currentText()
        if step_sel == 'Custom':
            try:
                step = float(self.chip_custom_edit.text())
            except ValueError:
                QtWidgets.QMessageBox.warning(self, "Invalid input",
                                               f"'{self.chip_custom_edit.text()}' is not a number.")
                return
        else:
            step = float(step_sel)

        sign = 1 if self.chip_dir_combo.currentText() == '+' else -1
        distance = sign * step

        def fn():
            self.stg.set_speed('m', 9)  # matches StageControlGUI.chip_speed
            self.stg.move_relative('m', 'X', distance, wait=True)
            return self.stg.query_position('m')

        def on_ok(pos):
            self.chip_pos_label.setText(f"pos: {pos}")

        self._run_async(fn, on_ok=on_ok, busy_message=f"Moving chip by {distance:+g} um...")

    def _build_camera_panel(self):
        """
        Camera ('c') panel: labeled 'Track (along waveguide)' and 'Focus' rather
        than 'X'/'Y', matching StageControlGUI's camera panel convention --
        Y drives track, X drives focus, per the physical wiring on this unit.
        """
        box = QtWidgets.QGroupBox("Camera ('c')")
        layout = QtWidgets.QVBoxLayout(box)

        camera_axes = [
            ('Y', 'Track (along waveguide)'),
            ('X', 'Focus'),
        ]

        for axis, label in camera_axes:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel(f"{label}:"))
            entry = QtWidgets.QLineEdit("0")
            row.addWidget(entry)
            move_btn = QtWidgets.QPushButton("Move")
            move_btn.clicked.connect(
                lambda _, ax=axis, lbl=label, e=entry: self._on_camera_move(ax, lbl, e)
            )
            row.addWidget(move_btn)
            layout.addLayout(row)

        # Default Track preset: a fixed, editable distance (e.g. matching a
        # known waveguide-to-waveguide camera jump) + direction, separate from
        # the general manual Track entry above.
        preset_row = QtWidgets.QHBoxLayout()
        self.camera_track_preset_edit = QtWidgets.QLineEdit("6200")
        self.camera_track_dir_combo = QtWidgets.QComboBox()
        self.camera_track_dir_combo.addItems(['+', '-'])
        preset_row.addWidget(QtWidgets.QLabel("Track preset (um):"))
        preset_row.addWidget(self.camera_track_preset_edit)
        preset_row.addWidget(self.camera_track_dir_combo)
        preset_move_btn = QtWidgets.QPushButton("Move Track (preset)")
        preset_move_btn.clicked.connect(self._on_camera_track_preset_move)
        preset_row.addWidget(preset_move_btn)
        layout.addLayout(preset_row)

        pos_label = QtWidgets.QLabel("pos: (not read yet)")
        layout.addWidget(pos_label)
        refresh_btn = QtWidgets.QPushButton("Refresh position")
        refresh_btn.clicked.connect(lambda: self._on_jog_refresh('c', pos_label))
        layout.addWidget(refresh_btn)

        layout.addStretch(1)
        return box

    def _on_camera_track_preset_move(self):
        if self.stg is None:
            QtWidgets.QMessageBox.warning(self, "Not connected", "Connect the stages in Tab 1 first.")
            return
        try:
            step = float(self.camera_track_preset_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input",
                                           f"'{self.camera_track_preset_edit.text()}' is not a number.")
            return
        sign = 1 if self.camera_track_dir_combo.currentText() == '+' else -1
        distance = sign * step

        def fn():
            self.stg.move_relative('c', 'Y', distance, wait=True)  # Y = Track (along waveguide)

        self._run_async(fn, busy_message=f"Moving camera track by {distance:+g} um...")

    def _on_camera_move(self, axis, label, entry):
        if self.stg is None:
            QtWidgets.QMessageBox.warning(self, "Not connected", "Connect the stages in Tab 1 first.")
            return
        try:
            distance = float(entry.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", f"'{entry.text()}' is not a number.")
            return

        def fn():
            self.stg.move_relative('c', axis, distance, wait=True)

        self._run_async(fn, busy_message=f"Moving camera {label.lower()} by {distance:+g} um...")

    def _on_jog_move(self, stage, axis, entry):
        if self.stg is None:
            QtWidgets.QMessageBox.warning(self, "Not connected", "Connect the stages in Tab 1 first.")
            return
        try:
            distance = float(entry.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", f"'{entry.text()}' is not a number.")
            return

        def fn():
            self.stg.move_relative(stage, axis, distance, wait=True)

        self._run_async(fn, busy_message=f"Moving stage '{stage}' axis {axis}...")

    def _on_jog_refresh(self, stage, pos_label):
        if self.stg is None:
            return

        def fn():
            return self.stg.query_position(stage)

        def on_ok(pos):
            pos_label.setText(f"pos: {pos}")

        self._run_async(fn, on_ok=on_ok, busy_message=f"Querying '{stage}' position...")

    # =====================================================================
    # TAB 4 -- Line Scan (X/Y)
    # =====================================================================
    def _build_tab_line_scan(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        # --- Switch route / DAQ channel (automatic mapping) ---
        layout.addWidget(self._build_route_channel_box('linescan_route_combo', 'linescan_channel_combo'))

        form = QtWidgets.QHBoxLayout()
        self.linescan_stage_combo = QtWidgets.QComboBox()
        self.linescan_stage_combo.addItems(['l', 'r'])
        self.linescan_axis_combo = QtWidgets.QComboBox()
        self.linescan_axis_combo.addItems(['X', 'Y'])
        self.linescan_range_edit = QtWidgets.QLineEdit("5")
        self.linescan_overshoot_edit = QtWidgets.QLineEdit("2")
        form.addWidget(QtWidgets.QLabel("Stage:"))
        form.addWidget(self.linescan_stage_combo)
        form.addWidget(QtWidgets.QLabel("Axis:"))
        form.addWidget(self.linescan_axis_combo)
        form.addWidget(QtWidgets.QLabel("Range (+-um):"))
        form.addWidget(self.linescan_range_edit)
        form.addWidget(QtWidgets.QLabel("Backlash overshoot (um):"))
        form.addWidget(self.linescan_overshoot_edit)
        run_btn = QtWidgets.QPushButton("Run Line Scan")
        run_btn.clicked.connect(self._on_run_line_scan)
        form.addWidget(run_btn)
        move_btn = QtWidgets.QPushButton("Move to Centroid")
        move_btn.clicked.connect(self._on_move_line_scan_centroid)
        form.addWidget(move_btn)
        layout.addLayout(form)

        self.linescan_fig, self.linescan_ax, self.linescan_canvas = embed_figure(layout, figsize=(7, 5))
        self.linescan_result_label = QtWidgets.QLabel("No scan yet.")
        layout.addWidget(self.linescan_result_label)

        # --- First Light: one-click sequence (see _run_first_light_sequence) ---
        # Deliberately minimal: only the scan-range/threshold parameters are
        # editable here, plus the single button and a log. No intermediate plots
        # or per-step panels -- the sequence itself lives entirely in
        # _run_first_light_sequence(), independent of any UI state.
        fl_box = QtWidgets.QGroupBox("First Light (One-Click Optimization)")
        fl_layout = QtWidgets.QVBoxLayout(fl_box)
        fl_form = QtWidgets.QFormLayout()
        self.fl_y_initial_edit = QtWidgets.QLineEdit("30")
        self.fl_threshold_edit = QtWidgets.QLineEdit("4.9")
        self.fl_y_fine1_edit = QtWidgets.QLineEdit("20")
        self.fl_x_fine_edit = QtWidgets.QLineEdit("5")
        self.fl_y_fine2_edit = QtWidgets.QLineEdit("10")
        fl_form.addRow("Initial Y range (+-um):", self.fl_y_initial_edit)
        fl_form.addRow("Saturation threshold (V):", self.fl_threshold_edit)
        fl_form.addRow("Fine Y range 1 (+-um):", self.fl_y_fine1_edit)
        fl_form.addRow("Fine X range (+-um):", self.fl_x_fine_edit)
        fl_form.addRow("Fine Y range 2 (+-um):", self.fl_y_fine2_edit)
        fl_layout.addLayout(fl_form)

        fl_run_btn = QtWidgets.QPushButton("Run First Light")
        fl_run_btn.clicked.connect(self._on_run_first_light)
        fl_layout.addWidget(fl_run_btn)

        self.fl_output = QtWidgets.QTextEdit()
        self.fl_output.setReadOnly(True)
        self.fl_output.setMaximumHeight(120)
        fl_layout.addWidget(self.fl_output)
        layout.addWidget(fl_box)

        self._linescan_result = None
        return w

    def _run_first_light_sequence(self, y_initial, v_threshold, y_fine1, x_fine, y_fine2, log_fn):
        """
        One-click first-light optimization sequence. X/Y only -- never touches Z.

        1. Y line scan on 'l' (+-y_initial), move to its optimum.
        2. Y line scan on 'r' (+-y_initial), move to its optimum.
        3. Y (+-y_fine1) on 'l' then 'r', X (+-x_fine) on 'l' then 'r', Y
           (+-y_fine2) on 'l' then 'r' -- moving to the optimum after each.

        Detector saturation check: the v_threshold check is evaluated after
        every single scan above, on whichever stage was just scanned -- not a
        single checkpoint. The moment ANY scan's peak reaches v_threshold (the
        ai0/femto detector's approaching-saturation value), the switch is
        changed to route '2' / channel 'ai1' (the finer log-detector path used
        elsewhere for fine alignment, e.g. align_waveguide) immediately, and
        stays there for the rest of the sequence -- it only switches once.

        This check never stops the sequence: all four steps always run
        regardless of whether the threshold is ever reached. It only controls
        whether/when the switch changes mid-sequence.

        "Optimum" is each scan's power-weighted centroid (x_opt/y_opt from
        x_scan_verbose/y_scan_verbose), consistent with how those scans are used
        everywhere else in this codebase.

        log_fn(str) is called after every step so progress can be streamed to
        the GUI; this method itself has no UI dependency.
        """
        state = {'switched': False}

        def maybe_switch(peak):
            if not state['switched'] and peak > v_threshold:
                log_fn(f"  Peak {peak:.4f} V above threshold {v_threshold:g} V -- "
                       f"switching to route '2' / channel 'ai1'.")
                self.aligner.switch_route('1', '2')
                self.aligner.set_channel('ai1')
                state['switched'] = True

        def scan_and_move(stage, axis, rng):
            if axis == 'Y':
                result = self.aligner.y_scan_verbose(stage, rng)
                opt, power = result['y_opt'], result['Py_tun']
            else:
                result = self.aligner.x_scan_verbose(stage, rng)
                opt, power = result['x_opt'], result['Px_tun']
            self.stg.move_relative(stage, axis, opt, wait=True)
            peak = float(np.max(power))
            log_fn(f"  {stage} {axis} scan (+-{rng:g} um): moved {opt:+.4f} um, peak = {peak:.4f} V")
            maybe_switch(peak)  # checked after every single scan, any stage, any step
            return peak

        log_fn(f"Step 1: initial Y scans (+-{y_initial:g} um), one fiber at a time.")
        scan_and_move('l', 'Y', y_initial)
        scan_and_move('r', 'Y', y_initial)

        log_fn(f"Step 2: Y scans (+-{y_fine1:g} um).")
        scan_and_move('l', 'Y', y_fine1)
        scan_and_move('r', 'Y', y_fine1)

        log_fn(f"Step 3: X scans (+-{x_fine:g} um).")
        scan_and_move('l', 'X', x_fine)
        scan_and_move('r', 'X', x_fine)

        log_fn(f"Step 4: Y scans (+-{y_fine2:g} um).")
        scan_and_move('l', 'Y', y_fine2)
        final_peak = scan_and_move('r', 'Y', y_fine2)

        log_fn(f"First light optimization complete. Final output peak: {final_peak:.4f} V, "
               f"switched to route 2 during run: {state['switched']}")
        return {'peak_r': final_peak, 'switched': state['switched']}

    def _on_run_first_light(self):
        if not self._require_flc_ready():
            return
        try:
            y_initial = float(self.fl_y_initial_edit.text())
            v_threshold = float(self.fl_threshold_edit.text())
            y_fine1 = float(self.fl_y_fine1_edit.text())
            x_fine = float(self.fl_x_fine_edit.text())
            y_fine2 = float(self.fl_y_fine2_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "All First Light fields must be numbers.")
            return

        self.fl_output.clear()
        # log_fn is called from the worker thread; QTextEdit isn't thread-safe to
        # touch directly from there, so route through the same signal-based
        # pattern as the stdout capture used elsewhere in this app.
        log_capture = _PrintCapture()
        log_capture.text_written.connect(lambda s: self.fl_output.append(s))

        def fn():
            return self._run_first_light_sequence(
                y_initial, v_threshold, y_fine1, x_fine, y_fine2,
                log_fn=lambda s: log_capture.write(s),
            )

        def on_ok(result):
            switched_msg = "switched to route 2" if result['switched'] else "stayed on route 1"
            self.statusBar().showMessage(
                f"First light complete: final output peak {result['peak_r']:.4f} V ({switched_msg})"
            )

        self._run_async(fn, on_ok=on_ok, busy_message="Running First Light optimization...")

    def _on_run_line_scan(self):
        if not self._require_flc_ready():
            return
        stage = self.linescan_stage_combo.currentText()
        axis = self.linescan_axis_combo.currentText()
        try:
            scan_range = float(self.linescan_range_edit.text())
            overshoot = float(self.linescan_overshoot_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Range/overshoot must be numbers.")
            return

        def fn():
            if axis == 'X':
                return self.aligner.x_scan_verbose(stage, scan_range, backlash_overshoot=overshoot)
            else:
                return self.aligner.y_scan_verbose(stage, scan_range, backlash_overshoot=overshoot)

        def on_ok(result):
            tun = result[f'{axis.lower()}_tun']
            p_tun = result[f'P{axis.lower()}_tun']
            opt = result[f'{axis.lower()}_opt']
            in_range = result['in_range']

            self.linescan_ax.clear()
            self.linescan_ax.plot(tun, p_tun, '.', label='Data')
            self.linescan_ax.axvline(opt, color='r', linestyle='--', label='Centroid')
            self.linescan_ax.set_xlabel(f"{axis} (um)")
            self.linescan_ax.set_ylabel("Power (a.u.)")
            self.linescan_ax.legend()
            self.linescan_canvas.draw()

            warn = "" if in_range else "  (NOT confirmed -- widen range)"
            self.linescan_result_label.setText(f"Centroid {axis} = {opt:.4f} um{warn}")
            self._linescan_result = {'stage': stage, 'axis': axis, 'opt': opt}

        self._run_async(fn, on_ok=on_ok, busy_message=f"Running {axis} line scan on '{stage}'...")

    def _on_move_line_scan_centroid(self):
        if self._linescan_result is None:
            return
        stage = self._linescan_result['stage']
        axis = self._linescan_result['axis']
        opt = self._linescan_result['opt']

        def fn():
            self.stg.move_relative(stage, axis, opt, wait=True)

        self._run_async(fn, busy_message="Moving to centroid...")

    # =====================================================================
    # TAB 5 -- Raster & Z-Scan
    # =====================================================================
    def _build_tab_raster_zscan(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        # --- Switch route / DAQ channel (automatic mapping) ---
        layout.addWidget(self._build_route_channel_box('route_combo', 'channel_combo'))

        # --- Raster + Z-scan controls side by side ---
        scans_row = QtWidgets.QHBoxLayout()

        raster_box = QtWidgets.QGroupBox("Raster Scan")
        raster_form = QtWidgets.QFormLayout(raster_box)
        self.raster_stage_combo = QtWidgets.QComboBox()
        self.raster_stage_combo.addItems(['l', 'r'])
        self.raster_range_combo = QtWidgets.QComboBox()
        self.raster_range_combo.addItems(['Narrow (5)', 'Broad (20)', 'Extra Broad (40)', 'Custom'])
        self.raster_custom_edit = QtWidgets.QLineEdit("10")
        raster_form.addRow("Stage:", self.raster_stage_combo)
        raster_form.addRow("Range:", self.raster_range_combo)
        raster_form.addRow("Custom (um):", self.raster_custom_edit)
        raster_run_btn = QtWidgets.QPushButton("Run Raster Scan")
        raster_run_btn.clicked.connect(self._on_run_raster)
        raster_form.addRow(raster_run_btn)
        raster_move_btn = QtWidgets.QPushButton("Move to Gaussian Center")
        raster_move_btn.clicked.connect(self._on_move_raster)
        raster_form.addRow(raster_move_btn)
        scans_row.addWidget(raster_box)

        zscan_box = QtWidgets.QGroupBox("Z-Scan")
        zscan_form = QtWidgets.QFormLayout(zscan_box)
        self.zscan_stage_combo = QtWidgets.QComboBox()
        self.zscan_stage_combo.addItems(['l', 'r'])
        self.zscan_range_combo = QtWidgets.QComboBox()
        self.zscan_range_combo.addItems(['Narrow (back=2)', 'Broad (back=5)', 'Custom'])
        self.zscan_fwd_edit = QtWidgets.QLineEdit("1")
        self.zscan_back_edit = QtWidgets.QLineEdit("5")
        zscan_form.addRow("Stage:", self.zscan_stage_combo)
        zscan_form.addRow("Range:", self.zscan_range_combo)
        zscan_form.addRow("Custom fwd (um):", self.zscan_fwd_edit)
        zscan_form.addRow("Custom back (um):", self.zscan_back_edit)
        zscan_run_btn = QtWidgets.QPushButton("Run Z-Scan")
        zscan_run_btn.clicked.connect(self._on_run_zscan)
        zscan_form.addRow(zscan_run_btn)
        zscan_move_btn = QtWidgets.QPushButton("Move to Maximum")
        zscan_move_btn.clicked.connect(self._on_move_zscan)
        zscan_form.addRow(zscan_move_btn)
        scans_row.addWidget(zscan_box)

        layout.addLayout(scans_row)

        plots_row = QtWidgets.QHBoxLayout()
        raster_plot_box = QtWidgets.QGroupBox("Raster Plot")
        raster_plot_layout = QtWidgets.QVBoxLayout(raster_plot_box)
        # 3D scatter (X, Y, Power), matching the visual intent of
        # FirstLightController.visualize_points (that one uses plotly; this uses
        # matplotlib's 3D axes so it can be embedded here without adding a
        # QtWebEngine/plotly dependency to the rest of the app).
        self.raster_fig = Figure(figsize=(5, 4))
        self.raster_canvas = FigureCanvas(self.raster_fig)
        self.raster_ax = self.raster_fig.add_subplot(111, projection='3d')
        raster_plot_layout.addWidget(self.raster_canvas)
        self.raster_coords_label = QtWidgets.QLabel("No raster scan yet.")
        self.raster_coords_label.setStyleSheet("font-weight: bold;")
        raster_plot_layout.addWidget(self.raster_coords_label)
        plots_row.addWidget(raster_plot_box)

        zscan_plot_box = QtWidgets.QGroupBox("Z-Scan Plot")
        zscan_plot_layout = QtWidgets.QVBoxLayout(zscan_plot_box)
        self.zscan_fig, self.zscan_ax, self.zscan_canvas = embed_figure(zscan_plot_layout)
        self.zscan_coords_label = QtWidgets.QLabel("No Z-scan yet.")
        self.zscan_coords_label.setStyleSheet("font-weight: bold;")
        zscan_plot_layout.addWidget(self.zscan_coords_label)
        plots_row.addWidget(zscan_plot_box)
        layout.addLayout(plots_row)

        self._raster_result = None
        self._zscan_result = None
        return w

    def _build_route_channel_box(self, route_attr, channel_attr):
        """
        Build a 'Switch Route / DAQ Channel' box. route_attr/channel_attr are the
        attribute names the created combo boxes are stored under on self, so each
        tab using this gets its own independent pair of widgets (e.g. Tab 4's Line
        Scan and Tab 5's Raster/Z-Scan can each apply a route without one
        overwriting the other's selection).
        """
        box = QtWidgets.QGroupBox("Switch Route / DAQ Channel")
        route_layout = QtWidgets.QHBoxLayout(box)

        route_combo = QtWidgets.QComboBox()
        route_combo.addItems(['1', '2', '3'])
        channel_combo = QtWidgets.QComboBox()
        channel_combo.addItems(['ai0', 'ai1', 'ai2', 'ai4'])  # ai4 = NewFocus 2051 input
        setattr(self, route_attr, route_combo)
        setattr(self, channel_attr, channel_combo)

        route_combo.currentTextChanged.connect(
            lambda route, cc=channel_combo: self._on_route_changed(route, cc)
        )

        route_layout.addWidget(QtWidgets.QLabel("Switch output port:"))
        route_layout.addWidget(route_combo)
        route_layout.addWidget(QtWidgets.QLabel("DAQ channel (auto):"))
        route_layout.addWidget(channel_combo)
        apply_route_btn = QtWidgets.QPushButton("Apply Route + Channel")
        apply_route_btn.clicked.connect(
            lambda _, rc=route_combo, cc=channel_combo: self._on_apply_route(rc, cc)
        )
        route_layout.addWidget(apply_route_btn)

        self._on_route_changed('1', channel_combo)  # initialize to ai0
        return box

    def _on_route_changed(self, route, channel_combo):
        channel = self.ROUTE_TO_CHANNEL.get(route)
        if channel is not None:
            idx = channel_combo.findText(channel)
            if idx >= 0:
                channel_combo.setCurrentIndex(idx)
            channel_combo.setEnabled(False)  # auto-set; route 1/2 always map 1:1
        else:
            # Route '3' is the transfer-function path -- handled in Tab 6, not here.
            channel_combo.setEnabled(True)

    def _on_apply_route(self, route_combo, channel_combo):
        if not self._require_aligner():
            return
        route = route_combo.currentText()
        channel = channel_combo.currentText()

        def fn():
            self.aligner.switch_route('1', route)
            self.aligner.set_channel(channel)

        self._run_async(fn, busy_message=f"Routing switch to '{route}' / channel '{channel}'...")

    def _on_run_raster(self):
        if not self._require_flc_ready():
            return
        stage = self.raster_stage_combo.currentText()
        range_sel = self.raster_range_combo.currentText()
        if range_sel.startswith('Narrow'):
            scan_range = self.aligner.RASTER_NARROW_UM
        elif range_sel.startswith('Broad'):
            scan_range = self.aligner.RASTER_BROAD_UM
        elif range_sel.startswith('Extra'):
            scan_range = self.aligner.RASTER_EXTRA_BROAD_UM
        else:
            try:
                scan_range = float(self.raster_custom_edit.text())
            except ValueError:
                QtWidgets.QMessageBox.warning(self, "Invalid input", "Custom range must be a number.")
                return

        def fn():
            raster_data = self.aligner.raster_scan(stage, scan_range)
            # A failed Gaussian fit (curve_fit can't converge) usually means the
            # scanned data doesn't contain a clean peak -- weak/no signal, wrong
            # switch route/channel, too-small or too-large a scan range, or the
            # fiber isn't even roughly aligned yet. Still return the raw data so
            # it can be plotted for diagnosis, instead of losing everything to
            # an unhandled RuntimeError.
            try:
                x0, y0 = self.aligner.raster_fit(raster_data)
                fit_error = None
            except RuntimeError as e:
                x0, y0 = None, None
                fit_error = str(e)
            return raster_data, x0, y0, fit_error

        def on_ok(result):
            raster_data, x0, y0, fit_error = result
            power = raster_data[:, 2]

            self.raster_ax.clear()
            self.raster_ax.scatter(
                raster_data[:, 0], raster_data[:, 1], power,
                c=power, cmap='viridis', s=15,
            )

            if fit_error is None:
                z_marker = float(np.max(power))
                self.raster_ax.scatter([x0], [y0], [z_marker], c='red', marker='D', s=60)
                self.raster_coords_label.setText(f"Gaussian center: X = {x0:.4f} um, Y = {y0:.4f} um")
                self._raster_result = {'stage': stage, 'x0': x0, 'y0': y0}
            else:
                # No usable fit -- report signal level so you can tell whether
                # this is "no signal at all" vs. "signal present but too noisy
                # / flat-topped / off-center for a clean 2D Gaussian fit".
                p_min, p_max = float(np.min(power)), float(np.max(power))
                self.raster_coords_label.setText(
                    f"Fit FAILED (no Gaussian center) -- raw power range: "
                    f"{p_min:.4g} to {p_max:.4g}. Check switch route/channel, "
                    f"scan range, and coarse alignment."
                )
                self._raster_result = None

            self.raster_ax.set_xlabel("X (um)")
            self.raster_ax.set_ylabel("Y (um)")
            self.raster_ax.set_zlabel("Power (a.u.)")
            self.raster_canvas.draw()

        self._run_async(fn, on_ok=on_ok, busy_message=f"Running raster scan on '{stage}'...")

    def _on_move_raster(self):
        if self._raster_result is None:
            return
        stage = self._raster_result['stage']
        x0, y0 = self._raster_result['x0'], self._raster_result['y0']

        def fn():
            self.stg.move_relative(stage, 'X', x0, wait=True)
            self.stg.move_relative(stage, 'Y', y0, wait=True)

        self._run_async(fn, busy_message="Moving to Gaussian center...")

    def _on_run_zscan(self):
        if not self._require_flc_ready():
            return
        stage = self.zscan_stage_combo.currentText()
        range_sel = self.zscan_range_combo.currentText()
        if range_sel.startswith('Narrow'):
            z_forward, z_backward = self.aligner.Z_DEFAULT_FORWARD_UM, self.aligner.Z_NARROW_BACK_UM
        elif range_sel.startswith('Broad'):
            z_forward, z_backward = self.aligner.Z_DEFAULT_FORWARD_UM, self.aligner.Z_BROAD_BACK_UM
        else:
            try:
                z_forward = float(self.zscan_fwd_edit.text())
                z_backward = float(self.zscan_back_edit.text())
            except ValueError:
                QtWidgets.QMessageBox.warning(self, "Invalid input", "Custom fwd/back must be numbers.")
                return

        def fn():
            return self.aligner.z_scan_verbose(stage, z_backward, z_forward)

        def on_ok(result):
            z_tun, Pz_tun, fitparams, z_opt = (
                result['z_tun'], result['Pz_tun'], result['fitparams'], result['z_opt']
            )
            z_fine = np.linspace(np.min(z_tun), np.max(z_tun), 200)
            P_fine = self.aligner.parabola(z_fine, *fitparams)

            self.zscan_ax.clear()
            self.zscan_ax.plot(z_tun, Pz_tun, '.', label='Data')
            self.zscan_ax.plot(z_fine, P_fine, '-', label='Parabola fit')
            self.zscan_ax.axvline(z_opt, color='r', linestyle='--', label='Maximum')
            self.zscan_ax.set_xlabel("Z (um)")
            self.zscan_ax.set_ylabel("Power (a.u.)")
            self.zscan_ax.legend()
            self.zscan_canvas.draw()

            self.zscan_coords_label.setText(f"Z maximum: Z = {z_opt:.4f} um")
            self._zscan_result = {'stage': stage, 'z_opt': z_opt}

        self._run_async(fn, on_ok=on_ok, busy_message=f"Running Z-scan on '{stage}'...")

    def _on_move_zscan(self):
        if self._zscan_result is None:
            return
        stage = self._zscan_result['stage']
        z_opt = self._zscan_result['z_opt']

        def fn():
            self.stg.move_relative(stage, 'Z', z_opt, wait=True)

        self._run_async(fn, busy_message="Moving to Z maximum...")

    # =====================================================================
    # TAB 6 -- Run / Save
    # =====================================================================
    def _build_z_fence_box(self):
        """
        Z-fence setup: workflow is run First Light + 'Run Current Waveguide' on
        the first waveguide, confirm the insertion loss looks right, THEN click
        'Set Z Fence Here' for 'l' and 'r' separately. From that point on, no Z
        move for that stage (manual jog, Z-scan, or anything inside an
        automated full-chip run) can go more than `margin` um closer to the
        sample than the position it was set at -- enforced centrally in
        FencedDieTesterStage, see that class's docstring.
        """
        box = QtWidgets.QGroupBox("Z-Fence (Crash Protection)")
        layout = QtWidgets.QVBoxLayout(box)

        margin_row = QtWidgets.QHBoxLayout()
        self.z_fence_margin_edit = QtWidgets.QLineEdit("0.5")
        margin_row.addWidget(QtWidgets.QLabel("Margin beyond noted position (um):"))
        margin_row.addWidget(self.z_fence_margin_edit)
        layout.addLayout(margin_row)

        for stage, label in [('l', "Input Fiber (l)"), ('r', "Output Fiber (r)")]:
            row = QtWidgets.QHBoxLayout()
            set_btn = QtWidgets.QPushButton(f"Set Z Fence Here ({label})")
            set_btn.clicked.connect(lambda _, s=stage: self._on_set_z_fence(s))
            clear_btn = QtWidgets.QPushButton(f"Clear ({label})")
            clear_btn.clicked.connect(lambda _, s=stage: self._on_clear_z_fence(s))
            row.addWidget(set_btn)
            row.addWidget(clear_btn)
            layout.addLayout(row)

        # A fence calibrated on the previous chip is almost certainly wrong for a
        # newly mounted one (different height, different mount). "Set Z Fence
        # Here" already overwrites the existing ceiling on its own (no special
        # action needed to "update" it), but this button makes starting fresh an
        # explicit, confirmed step instead of relying on remembering to re-set
        # both stages -- so a stale ceiling from the old chip can never be
        # mistaken for a valid one on the new chip.
        new_chip_btn = QtWidgets.QPushButton("New Chip Loaded (Reset Both Fences)")
        new_chip_btn.setStyleSheet("font-weight: bold;")
        new_chip_btn.clicked.connect(self._on_new_chip_reset_fence)
        layout.addWidget(new_chip_btn)

        self.z_fence_status_label = QtWidgets.QLabel("Z-fence: not set for 'l' or 'r'.")
        layout.addWidget(self.z_fence_status_label)
        self._update_z_fence_status_label()

        return box

    def _update_z_fence_status_label(self):
        parts = []
        for stage, label in [('l', "Input (l)"), ('r', "Output (r)")]:
            ceiling = self.z_fence_ceiling.get(stage)
            if ceiling is None:
                parts.append(f"{label}: not set")
            else:
                parts.append(f"{label}: ceiling = {ceiling:.4f} um")
        self.z_fence_status_label.setText("Z-fence -- " + "  |  ".join(parts))

    def _on_set_z_fence(self, stage):
        if self.stg is None:
            QtWidgets.QMessageBox.warning(self, "Not connected", "Connect the stages in Tab 1 first.")
            return
        try:
            margin = float(self.z_fence_margin_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Margin must be a number.")
            return

        def fn():
            return self.stg.query_position(stage)[2]  # absolute Z, um

        def on_ok(current_z):
            ceiling = current_z + margin
            self.z_fence_ceiling[stage] = ceiling
            self._update_z_fence_status_label()
            self.statusBar().showMessage(
                f"Z-fence set for '{stage}': current Z = {current_z:.4f} um, "
                f"margin = {margin:g} um -> ceiling = {ceiling:.4f} um"
            )

        self._run_async(fn, on_ok=on_ok, busy_message=f"Reading '{stage}' Z position...")

    def _on_clear_z_fence(self, stage):
        self.z_fence_ceiling[stage] = None
        self._update_z_fence_status_label()
        self.statusBar().showMessage(f"Z-fence cleared for '{stage}'.")

    def _on_new_chip_reset_fence(self):
        reply = QtWidgets.QMessageBox.question(
            self, "New Chip Loaded",
            "This clears the Z-fence for BOTH 'l' and 'r'. Until you re-run First "
            "Light + 'Run Current Waveguide' on the new chip's first waveguide and "
            "click 'Set Z Fence Here' again for each fiber, no Z crash protection "
            "is active. Continue?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        self.z_fence_ceiling['l'] = None
        self.z_fence_ceiling['r'] = None
        self._update_z_fence_status_label()
        self.statusBar().showMessage(
            "New chip: Z-fence reset for both fibers -- re-calibrate before relying on it."
        )

    def _build_tab_run_save(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        folder_box = QtWidgets.QGroupBox("Save Folder")
        folder_form = QtWidgets.QFormLayout(folder_box)
        self.base_folder_edit = QtWidgets.QLineEdit("")
        browse_btn = QtWidgets.QPushButton("Browse...")
        browse_btn.clicked.connect(self._on_browse_folder)
        folder_row = QtWidgets.QHBoxLayout()
        folder_row.addWidget(self.base_folder_edit)
        folder_row.addWidget(browse_btn)
        folder_form.addRow("Base folder:", folder_row)
        self.chip_no_edit = QtWidgets.QLineEdit("")
        folder_form.addRow("Chip number / folder name:", self.chip_no_edit)
        create_folder_btn = QtWidgets.QPushButton("Create / Select Folder")
        create_folder_btn.clicked.connect(self._on_create_folder)
        folder_form.addRow(create_folder_btn)
        self.folder_status_label = QtWidgets.QLabel("No folder selected.")
        folder_form.addRow("Status:", self.folder_status_label)
        layout.addWidget(folder_box)

        layout.addWidget(self._build_waveguide_move_box('wvg_current_edit_run', 'wvg_target_edit_run'))
        layout.addWidget(self._build_z_fence_box())

        layout.addWidget(self._build_gain_check_box())

        run_box = QtWidgets.QGroupBox("Run Coupling Optimization")
        run_form = QtWidgets.QFormLayout(run_box)
        self.device_no_edit = QtWidgets.QLineEdit("1")
        self.first_device_edit = QtWidgets.QLineEdit("1")
        self.last_device_edit = QtWidgets.QLineEdit(str(self._current_layout().num_devices))
        self.threshold_edit = QtWidgets.QLineEdit("0.02")
        self.z_trans_l_edit = QtWidgets.QLineEdit("2")
        self.z_trans_r_edit = QtWidgets.QLineEdit("2")
        run_form.addRow("Device number (single run):", self.device_no_edit)
        run_form.addRow("First device number (full chip):", self.first_device_edit)
        run_form.addRow("Last device number (full chip):", self.last_device_edit)
        run_form.addRow("Signal threshold:", self.threshold_edit)
        run_form.addRow("z_trans_l start:", self.z_trans_l_edit)
        run_form.addRow("z_trans_r start:", self.z_trans_r_edit)
        # Half-width of align_waveguide's broad raster scans (the two femto-detector
        # scans). Default from the chip layout: +/-4 um for SCG TFLN 2026, whose
        # waveguides are only 5-7 um apart; +/-10 um = the original setting.
        self.broad_raster_edit = QtWidgets.QLineEdit(f"{self._current_layout().broad_raster_half_um:g}")
        run_form.addRow("Broad raster half-width (\u00b1 um):", self.broad_raster_edit)
        # Vertical Y line scan on 'r' then 'l' (femto detector) before any raster;
        # each fiber moves to its Y centroid if the peak clears the signal threshold.
        self.y_prescan_edit = QtWidgets.QLineEdit("10")
        run_form.addRow("Y pre-scan half-width (\u00b1 um, 0 = off):", self.y_prescan_edit)

        single_btn = QtWidgets.QPushButton("Run Current Waveguide")
        single_btn.clicked.connect(self._on_run_single_waveguide)
        run_form.addRow(single_btn)

        tf_only_btn = QtWidgets.QPushButton("Transfer Function for Current Waveguide (No Alignment)")
        tf_only_btn.clicked.connect(self._on_run_transfer_function_only)
        run_form.addRow(tf_only_btn)

        all_btn = QtWidgets.QPushButton("Run All Waveguides")
        all_btn.clicked.connect(self._on_run_all_waveguides)
        run_form.addRow(all_btn)

        self.stop_all_btn = QtWidgets.QPushButton("Stop After Current Waveguide")
        self.stop_all_btn.setStyleSheet("font-weight: bold;")
        self.stop_all_btn.setEnabled(False)  # only meaningful while a run is in progress
        self.stop_all_btn.clicked.connect(self._on_stop_all_waveguides)
        run_form.addRow(self.stop_all_btn)

        layout.addWidget(run_box)

        self.run_output = QtWidgets.QTextEdit()
        self.run_output.setReadOnly(True)
        layout.addWidget(self.run_output)

        return w

    def _build_gain_check_box(self):
        """
        Settings for the transfer-function detector saturation check (NewFocus 2051
        on ai4). Used by both 'Run All Waveguides' and 'Transfer Function for
        Current Waveguide'. See
        WaveguideAlignmentController.measure_transfer_function_with_gain_check.
        """
        WAC = WaveguideAlignmentController
        box = QtWidgets.QGroupBox("Transfer-Function Detector Gain Check (NewFocus 2051 on ai4)")
        form = QtWidgets.QFormLayout(box)

        self.gain_check_checkbox = QtWidgets.QCheckBox(
            "Check for detector saturation after each transfer-function sweep")
        self.gain_check_checkbox.setChecked(True)
        form.addRow(self.gain_check_checkbox)

        self.gain_unattended_checkbox = QtWidgets.QCheckBox(
            "Unattended mode: skip prompts, just log saturation to gain_log.csv (no remeasure)")
        self.gain_unattended_checkbox.setChecked(False)
        form.addRow(self.gain_unattended_checkbox)

        self.gain_sat_edit = QtWidgets.QLineEdit(f"{WAC.TF_SATURATION_V:g}")
        form.addRow("Saturation threshold (V):", self.gain_sat_edit)

        self.gain_ladder_edit = QtWidgets.QLineEdit(
            ", ".join(WAC.gain_label(g) for g in WAC.TF_GAIN_LADDER))
        form.addRow("Gain ladder (normal gain first):", self.gain_ladder_edit)

        def on_toggled(checked):
            for wdg in (self.gain_unattended_checkbox, self.gain_sat_edit, self.gain_ladder_edit):
                wdg.setEnabled(checked)
        self.gain_check_checkbox.toggled.connect(on_toggled)

        return box

    def _read_gain_check_settings(self):
        """Read the gain-check box on the GUI thread; returns a dict, or None if invalid."""
        enabled = self.gain_check_checkbox.isChecked()
        unattended = self.gain_unattended_checkbox.isChecked()
        try:
            saturation_v = float(self.gain_sat_edit.text())
            ladder = [float(x) for x in self.gain_ladder_edit.text().replace(';', ',').split(',')
                      if x.strip()]
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input",
                                           "Saturation threshold and gain ladder must be numbers.")
            return None
        if enabled and (not ladder or any(b >= a for a, b in zip(ladder, ladder[1:]))):
            QtWidgets.QMessageBox.warning(
                self, "Invalid gain ladder",
                "Gain ladder must be a comma-separated list, highest (normal) gain first, "
                "e.g. 3e4, 3e3, 3e2.")
            return None
        return {
            'enabled': enabled,
            'saturation_v': saturation_v,
            'ladder': ladder,
            # None = unattended: detect + log saturation, never prompt or remeasure.
            'prompt': None if unattended else self._gain_prompt_from_worker,
        }

    def _gain_prompt_from_worker(self, action, device_no, current_gain, next_gain, peak_v):
        """
        gain_prompt callback for measure_transfer_function_with_gain_check. Called on
        the Worker thread; shows the dialog on the GUI thread via
        BlockingQueuedConnection (same mechanism as the angle-calibration refocus
        prompt), so the measurement waits -- fibers untouched -- until the user answers.
        """
        self._gain_prompt_args = (action, device_no, current_gain, next_gain, peak_v)
        self._gain_prompt_result = False
        QtCore.QMetaObject.invokeMethod(self, "_gain_prompt_blocking",
                                        QtCore.Qt.BlockingQueuedConnection)
        return self._gain_prompt_result

    @QtCore.pyqtSlot()
    def _gain_prompt_blocking(self):
        action, device_no, current_gain, next_gain, peak_v = self._gain_prompt_args
        lbl = WaveguideAlignmentController.gain_label
        if action == 'lower':
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Warning)
            box.setWindowTitle("Detector saturated -- change gain")
            box.setText(
                f"Device {device_no}: the transfer function saturated the NewFocus 2051 at "
                f"gain {lbl(current_gain)} (peak {peak_v:.3f} V).\n\n"
                f"Set the detector gain to {lbl(next_gain)}, then click "
                f"'Gain changed to {lbl(next_gain)}' to remeasure."
            )
            remeasure_btn = box.addButton(f"Gain changed to {lbl(next_gain)} -- remeasure",
                                          QtWidgets.QMessageBox.AcceptRole)
            box.addButton("Skip remeasure", QtWidgets.QMessageBox.RejectRole)
            box.exec_()
            self._gain_prompt_result = (box.clickedButton() is remeasure_btn)
        else:  # 'restore'
            QtWidgets.QMessageBox.information(
                self, "Restore detector gain",
                f"Device {device_no}: remeasurement finished (last sweep at gain "
                f"{lbl(current_gain)}, peak {peak_v:.3f} V).\n\n"
                f"Set the NewFocus 2051 gain BACK to {lbl(next_gain)}, then click OK to continue."
            )
            self._gain_prompt_result = True

    def _on_browse_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select base folder")
        if folder:
            self.base_folder_edit.setText(folder)

    def _on_create_folder(self):
        base = self.base_folder_edit.text().strip()
        chip_no = self.chip_no_edit.text().strip()
        if not base or not chip_no:
            QtWidgets.QMessageBox.warning(self, "Missing input", "Set both base folder and chip number.")
            return

        folder_path = os.path.join(base, chip_no)
        os.makedirs(folder_path, exist_ok=True)
        self.folder_path = folder_path
        self.csv_file_path = os.path.join(folder_path, "insertion_loss.csv")

        if not os.path.exists(self.csv_file_path):
            with open(self.csv_file_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Device no", "IL (dB)"])

        self.folder_status_label.setText(f"Using: {folder_path}")

    def _on_run_single_waveguide(self):
        if not self._require_aligner():
            return
        try:
            device_no = int(self.device_no_edit.text())
            threshold = float(self.threshold_edit.text())
            z_trans_l = float(self.z_trans_l_edit.text())
            z_trans_r = float(self.z_trans_r_edit.text())
            broad_raster_half_um = float(self.broad_raster_edit.text())
            y_prescan_half_um = float(self.y_prescan_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Check the numeric fields.")
            return

        capture = _PrintCapture()
        capture.text_written.connect(self.run_output.insertPlainText)

        def fn():
            # align_waveguide prints progress/failure messages internally (e.g. on a
            # failed fit) -- capture those live instead of losing them to console.
            with contextlib.redirect_stdout(capture):
                return self.aligner.align_waveguide(device_no, z_trans_l, z_trans_r, threshold=threshold,
                                                    broad_raster_half_um=broad_raster_half_um,
                                                    y_prescan_half_um=y_prescan_half_um)

        def on_ok(result):
            self.run_output.append(f"{result['device_no']}, Insertion loss- {result['il']}")

        self._run_async(fn, on_ok=on_ok, busy_message=f"Aligning waveguide {device_no}...")

    def _on_run_transfer_function_only(self):
        """
        Measures and saves the transfer function for the current device number
        with NO alignment step -- uses whatever position the fibers are
        already at. Replicates the exact switch-route / DAQ-task / wavelength-
        reset sequence run_all_waveguides uses around measure_transfer_function,
        just without align_waveguide or advance_chip around it.
        """
        if not self._require_aligner():
            return
        if self.folder_path is None:
            QtWidgets.QMessageBox.warning(self, "Not ready", "Create/select a save folder first.")
            return
        if self.tsl is None:
            QtWidgets.QMessageBox.warning(self, "Not ready", "Connect the Santec laser in Tab 1 first.")
            return
        try:
            device_no = int(self.device_no_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Device number must be an integer.")
            return

        gain_cfg = self._read_gain_check_settings()
        if gain_cfg is None:
            return

        capture = _PrintCapture()
        capture.text_written.connect(self.run_output.insertPlainText)

        def fn():
            with contextlib.redirect_stdout(capture):
                self.aligner.switch_route('1', '3')
                time.sleep(0.1)  # time for the switch
                if gain_cfg['enabled']:
                    self.aligner.measure_transfer_function_with_gain_check(
                        self.tsl, USB6363, self.folder_path, device_no,
                        gain_prompt=gain_cfg['prompt'], gain_ladder=gain_cfg['ladder'],
                        saturation_v=gain_cfg['saturation_v'],
                    )
                else:
                    daq = USB6363()
                    daq.ai_task = nidaqmx.Task()
                    daq.ai_task.ai_channels.add_ai_voltage_chan("Dev2/ai5, Dev2/ai4, Dev2/ai0")

                    self.aligner.measure_transfer_function(self.tsl, daq, self.folder_path, device_no)

                    daq.close()
                self.tsl.wavelength(1560e-9)
                time.sleep(0.5)

        def on_ok(_):
            self.run_output.append(
                f"{device_no}, Transfer function saved (no alignment) to {self.folder_path}"
            )

        self._run_async(fn, on_ok=on_ok,
                        busy_message=f"Measuring transfer function for device {device_no}...")

    def _on_run_all_waveguides(self):
        if not self._require_aligner():
            return
        if self.csv_file_path is None:
            QtWidgets.QMessageBox.warning(self, "Not ready", "Create/select a save folder first.")
            return
        if self.tsl is None:
            QtWidgets.QMessageBox.warning(self, "Not ready", "Connect the Santec laser in Tab 1 first.")
            return

        try:
            first_device_no = int(self.first_device_edit.text())
            last_device_no = int(self.last_device_edit.text())
            threshold = float(self.threshold_edit.text())
            z_trans_l = float(self.z_trans_l_edit.text())
            z_trans_r = float(self.z_trans_r_edit.text())
            broad_raster_half_um = float(self.broad_raster_edit.text())
            y_prescan_half_um = float(self.y_prescan_edit.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Invalid input", "Check the numeric fields.")
            return

        # USB6363() takes no arguments and auto-detects the device; run_all_waveguides
        # builds and assigns daq.ai_task itself (overwriting whatever add_analogInput
        # would have set up), so the bare class is exactly the zero-arg callable
        # daq_factory needs -- no wrapper required.
        daq_factory = USB6363

        gain_cfg = self._read_gain_check_settings()
        if gain_cfg is None:
            return

        capture = _PrintCapture()
        capture.text_written.connect(self.run_output.insertPlainText)

        self._stop_all_waveguides_requested = False
        self.stop_all_btn.setEnabled(True)

        def fn():
            # run_all_waveguides prints "{device_no}, Insertion loss- {il}" for every
            # waveguide as it goes -- capture those live instead of losing them to
            # console, so progress is visible in the GUI exactly as in main_v5.
            with contextlib.redirect_stdout(capture):
                return self.aligner.run_all_waveguides(
                    first_device_no, last_device_no, self.csv_file_path,
                    z_trans_l=z_trans_l, z_trans_r=z_trans_r, threshold=threshold,
                    measure_transfer_function=True, tsl770=self.tsl,
                    daq_factory=daq_factory, folder_path=self.folder_path,
                    stop_check=lambda: self._stop_all_waveguides_requested,
                    gain_check=gain_cfg['enabled'], gain_prompt=gain_cfg['prompt'],
                    gain_ladder=gain_cfg['ladder'], saturation_v=gain_cfg['saturation_v'],
                    broad_raster_half_um=broad_raster_half_um,
                    y_prescan_half_um=y_prescan_half_um,
                )

        def on_ok(result):
            # run_output stays limited to device_no/insertion-loss lines (streamed
            # live via the print capture above); the run-complete summary goes to
            # the status bar instead of cluttering that log.
            self.stop_all_btn.setEnabled(False)
            stopped_note = " (stopped early by request)" if self._stop_all_waveguides_requested else ""
            self.statusBar().showMessage(f"Full-chip run complete{stopped_note}. Final z_trans: {result}")

        def on_err(tb):
            self.stop_all_btn.setEnabled(False)

        self._run_async(fn, on_ok=on_ok, on_err=on_err,
                        busy_message=f"Running waveguides {first_device_no}-{last_device_no}...")

    def _on_stop_all_waveguides(self):
        self._stop_all_waveguides_requested = True
        self.stop_all_btn.setEnabled(False)
        self.statusBar().showMessage(
            "Stop requested -- will halt after the waveguide currently in progress finishes."
        )

    # =====================================================================
    # TAB 7 -- Disconnect
    # =====================================================================
    def _build_tab_disconnect(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        for label, slot in [
            ("Disconnect Suruga Stages", self._on_disconnect_stages),
            ("Disconnect Camera", self._on_disconnect_camera),
            ("Disconnect Santec Laser", self._on_disconnect_tsl),
            ("Disconnect Optical Switch", self._on_disconnect_switch),
            ("Disconnect Everything", self._on_disconnect_all),
        ]:
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(slot)
            layout.addWidget(btn)

        layout.addStretch(1)
        self.disconnect_log = QtWidgets.QTextEdit()
        self.disconnect_log.setReadOnly(True)
        layout.addWidget(self.disconnect_log)
        return w

    def _on_disconnect_stages(self):
        if self.stg is not None:
            try:
                self.stg.close()
                self.disconnect_log.append("Stages disconnected.")
            except Exception as e:
                self.disconnect_log.append(f"Error closing stages: {e}")
            self.stg = None

    def _on_disconnect_camera(self):
        self._camera_timer.stop()
        if self.cap is not None:
            try:
                if hasattr(self.cap, 'close'):
                    self.cap.close()
                self.disconnect_log.append("Camera disconnected.")
            except Exception as e:
                self.disconnect_log.append(f"Error closing camera: {e}")
            self.cap = None

    def _on_disconnect_tsl(self):
        if self.tsl is not None:
            try:
                self.tsl.close()
                self.disconnect_log.append("Santec laser disconnected.")
            except Exception as e:
                self.disconnect_log.append(f"Error closing laser: {e}")
            self.tsl = None

    def _on_disconnect_switch(self):
        if self.switch is not None:
            try:
                self.switch.close()
                self.disconnect_log.append("Optical switch disconnected.")
            except Exception as e:
                self.disconnect_log.append(f"Error closing switch: {e}")
            self.switch = None

    def _on_disconnect_all(self):
        self._on_disconnect_stages()
        self._on_disconnect_camera()
        self._on_disconnect_tsl()
        self._on_disconnect_switch()
        if self.aligner is not None and self.aligner.pm is not None:
            try:
                self.aligner.pm.close()
            except Exception:
                pass
        self.aligner = None
        self.chip_ctrl = None
        self.fence = None
        self.disconnect_log.append("All devices disconnected.")


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = DieTesterGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
