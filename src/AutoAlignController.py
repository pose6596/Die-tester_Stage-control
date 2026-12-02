import os
import time
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from tqdm import tqdm
import nidaqmx
from nidaqmx.constants import Edge

from src.NIDAQPowermeter import PowermeterSystem
from src.FirstLightController import FirstLightController


class ChipLayout:
    """
    Waveguide positions on a die, used for every chip-stage ('m' X) move between devices.

    Devices are numbered 1..N from the bottom of the die up. They come in identical
    "sets" repeating every `pitch_um`; `offsets_um` gives each waveguide's position
    within its set, measured from the set's lowest waveguide. So:

        set index s = (n - 1) // len(offsets_um)
        index in set k = (n - 1) % len(offsets_um)
        position(n) = s * pitch_um + offsets_um[k]      (um, from device 1)

    Moving to a HIGHER device number is a NEGATIVE stage move (sign convention of
    this setup), so the move from device a to device b is -(position(b) - position(a)).
    """

    def __init__(self, name, pitch_um, offsets_um, num_devices,
                 set_names=None, position_names=None, broad_raster_half_um=4):
        self.name = name
        self.pitch_um = float(pitch_um)
        self.offsets_um = tuple(float(o) for o in offsets_um)
        self.num_devices = int(num_devices)
        self.set_names = list(set_names) if set_names else None
        self.position_names = list(position_names) if position_names else None
        # Suggested broad-raster half-width (+/- um) for this layout's alignment.
        self.broad_raster_half_um = broad_raster_half_um

    @property
    def per_set(self):
        return len(self.offsets_um)

    def position(self, device_no):
        """Position (um) of device_no relative to device 1, increasing up the die."""
        s, k = divmod(int(device_no) - 1, self.per_set)
        return s * self.pitch_um + self.offsets_um[k]

    def move_distance(self, current_no, target_no):
        """Signed 'm' X move (um) to go from current_no to target_no."""
        return -(self.position(target_no) - self.position(current_no))

    def step_distances(self):
        """The distinct |step| sizes between consecutive devices, plus the set pitch."""
        steps = {abs(self.move_distance(n, n + 1)) for n in range(1, self.per_set + 1)}
        steps.add(self.pitch_um)
        return sorted(steps)

    def describe(self, device_no):
        """Human-readable location, e.g. 'P01, waveguide 3/6 (optimized)'."""
        s, k = divmod(int(device_no) - 1, self.per_set)
        set_name = (self.set_names[s] if self.set_names and s < len(self.set_names)
                    else f"set {s + 1}")
        text = f"{set_name}, waveguide {k + 1}/{self.per_set}"
        if self.position_names:
            text += f" ({self.position_names[k]})"
        return text


CHIP_LAYOUTS = {
    # 35 sets at 254 um pitch: 2 diagnostic (T01, T02) at the bottom, then 33 poled
    # (P01..P33). Each set = 3 pairs (bottom overpoled/electrode, middle optimized
    # 50% duty, top underpoled); 5 um within a pair, 7 um between pairs (2->3, 4->5;
    # measured on chip -- the design note said 10 um).
    # Device 1 = lowest waveguide of T01, device 210 = top waveguide of P33.
    'SCG TFLN 2026 (35 sets x 6, 210 devices)': ChipLayout(
        name='SCG TFLN 2026 (35 sets x 6, 210 devices)',
        pitch_um=254,
        offsets_um=(0, 5, 12, 17, 24, 29),
        num_devices=210,
        set_names=['T01', 'T02'] + [f'P{i:02d}' for i in range(1, 34)],
        position_names=['overpoled', 'overpoled', 'optimized', 'optimized',
                        'underpoled', 'underpoled'],
        broad_raster_half_um=4,
    ),
    # Previous chips: pairs 8 um apart, pairs at 254 um pitch (the original hard-coded
    # 8 / 254-8 stepping). broad_raster_half_um=10 reproduces the original broad
    # raster (raster_scan(stage, 20) == +/-10 um).
    'Previous chip (8 um pairs, 66 devices)': ChipLayout(
        name='Previous chip (8 um pairs, 66 devices)',
        pitch_um=254,
        offsets_um=(0, 8),
        num_devices=66,
        broad_raster_half_um=10,
    ),
}
DEFAULT_CHIP_LAYOUT = 'SCG TFLN 2026 (35 sets x 6, 210 devices)'


class WaveguideAlignmentController:
    """
    Auto-alignment and full-chip-stepping logic for the die tester.

    This class collects everything that used to be a loose function (or a copy-pasted
    block) inside main_v4.ipynb: power-unit conversions, the raster/Z-scan first-light
    routines, the optical-switch routing helper, the transfer-function measurement, and
    the per-waveguide / all-waveguide alignment loops. The notebook should only need to
    instantiate this class once and then call its methods.

    Typical use:
        aligner = WaveguideAlignmentController(stg, switch, inp_pow=inp_pow)

        # single waveguide, interactively:
        result = aligner.align_waveguide(device_no, z_trans_l, z_trans_r)

        # step through the whole chip:
        aligner.run_all_waveguides(
            first_device_no=2, last_device_no=66,
            file_path=file_path, z_trans_l=2, z_trans_r=2,
            tsl770=TSL770, daq_factory=USB6363, folder_path=folder_path,
        )
    """

    # CSV header used for the saved transfer-function data files.
    header = r'Tapvolt770(V),SHGvoltage(V),Trigger volt(V), Wavelength(um)'

    def __init__(self, stg, switch, device_name='Dev1', sample_rate=5e3, inp_pow=None,
                 layout=None):
        """
        stg: DieTesterStage instance.
        switch: pyvisa optical-switch resource (already opened/connected).
        device_name: NI DAQ device name used for the powermeter tasks.
        sample_rate: sample rate (Hz) used for the powermeter tasks.
        inp_pow: input power (mW) after the lensed fiber, used for insertion-loss calc.
                 Can also be set later via `aligner.inp_pow = ...`.
        layout: ChipLayout (or a key of CHIP_LAYOUTS) used for every chip-stage move
                between devices. Default: CHIP_LAYOUTS[DEFAULT_CHIP_LAYOUT] (the
                SCG TFLN 2026 210-device layout). Can be changed later via
                `aligner.layout = CHIP_LAYOUTS[...]`.
        """
        self.stg = stg
        self.switch = switch
        self.device_name = device_name
        self.sample_rate = sample_rate
        self.inp_pow = inp_pow
        if layout is None:
            layout = DEFAULT_CHIP_LAYOUT
        self.layout = CHIP_LAYOUTS[layout] if isinstance(layout, str) else layout

        # Populated by set_channel(); the powermeter task has to be rebuilt whenever
        # the analog input channel changes (matches the original notebook behavior).
        self.pm = None
        self.flc = None
        self.ai_channel = None

    # ------------------------------------------------------------------
    # Switch / channel setup
    # ------------------------------------------------------------------
    def switch_route(self, route_no, output_port):
        """Route the optical switch, e.g. switch_route('1', '1')."""
        self.switch.write('rout' + route_no + ':chan1 A,' + output_port)

    def set_channel(self, ai_channel):
        """
        (Re)build the PowermeterSystem + FirstLightController on a given DAQ analog
        input channel. Closes the previous powermeter task first, if any, so tasks
        don't pile up on the device as the channel is switched between scans.
        """
        if self.pm is not None:
            try:
                self.pm.close()
            except Exception:
                pass
        self.pm = PowermeterSystem(self.device_name, self.sample_rate, ai_channel)
        self.flc = FirstLightController(self.pm, self.stg)
        self.ai_channel = ai_channel
        return self.pm, self.flc

    # ------------------------------------------------------------------
    # Power-unit conversions
    # ------------------------------------------------------------------
    @staticmethod
    def pd_to_pow(x, g):
        """Convert NewFocus PD tap output voltage `x` (at gain setting `g`) to power in mW."""
        R = 0.55  # responsivity, can interpolate the graph for more accurate values
        return x / (g * R)

    @staticmethod
    def log_pd_to_pow(Vout):
        """Convert a log-detector output voltage to power in mW."""
        Vy = 0.3
        Iz = 100e-12
        Ipd = Iz * 10 ** (Vout / Vy)
        R = 0.9
        return (Ipd / R) * 1e3

    # ------------------------------------------------------------------
    # Curve fitting
    # ------------------------------------------------------------------
    @staticmethod
    def gaussian_fit_func(xy, a, x0, sigxsq, y0, sigysq):
        x = xy[:, 0]
        y = xy[:, 1]
        return a * np.exp(-((x - x0) ** 2 / sigxsq + (y - y0) ** 2 / sigysq))

    def raster_fit(self, datapoints, raise_on_reject=False):
        """
        Fit a 2D gaussian to a raster scan's datapoints and return (x0, y0) of the peak.

        If the fitted centre is unreasonable (|x0| > 3.5 or |y0| > 7 um) or not finite
        (NaN/inf), it returns (0, 0) -- i.e. "don't move" -- by default. With
        raise_on_reject=True it raises RuntimeError instead, so align_waveguide can
        treat it as a failed fit and move on to the next waveguide.
        """
        xy_points = datapoints[:, 0:2]
        P_points = datapoints[:, 2]

        p0 = [
            1,
            0, (xy_points[:, 0].max() - xy_points[:, 0].min()) / 2,
            0, (xy_points[:, 1].max() - xy_points[:, 1].min()) / 2,
        ]

        fitparams, fitcov = curve_fit(self.gaussian_fit_func, xy_points, P_points, p0, maxfev=5000)

        x0 = fitparams[1]
        y0 = fitparams[3]

        # Safety check in case the fit is unreasonable (also catches NaN/inf, which
        # would otherwise slip past the comparisons and crash the stage move).
        if not (np.isfinite(x0) and np.isfinite(y0)) or np.abs(x0) > 3.5 or np.abs(y0) > 7:
            if raise_on_reject:
                raise RuntimeError(f"fit centre ({x0:.3f}, {y0:.3f}) um outside sanity "
                                   f"limits (|x| <= 3.5, |y| <= 7 um)")
            x0 = y0 = 0

        print(f"Moved to {[x0, y0]}")
        print('Max is: ', np.max(P_points))
        return x0, y0

    @staticmethod
    def parabola(x, a, b, c):
        return a * x + b * x ** 2 + c

    @staticmethod
    def gaussian_1d(x, a, x0, sigma, b):
        """1D Gaussian -- used for 1D scans where the peak falls within the scan range."""
        return a * np.exp(-((x - x0) ** 2) / (2 * sigma ** 2)) + b

    @staticmethod
    def sigmoid_1d(x, L, x0, k, b):
        """
        1D sigmoid -- used for 1D scans that are still rising/falling at the scan
        edge (i.e. the true maximum lies outside the scanned range).
        """
        return L / (1 + np.exp(-k * (x - x0))) + b

    def best_fit_1d(self, t_data, p_data):
        """
        Fit both a Gaussian and a sigmoid to a 1D scan and return whichever has the
        lower residual error. This covers both cases seen in X/Y scans:
          - the coupling peak falls within the scanned range (Gaussian wins), or
          - power is still rising/falling at the scan edge, i.e. the peak has not
            been reached yet (sigmoid wins).

        Returns a dict:
            fit_type : 'gaussian' or 'sigmoid'
            popt     : fitted parameters for the winning function
            t_opt    : recommended position to move to
            in_range : True only for a Gaussian fit whose peak falls strictly inside
                       the scanned t-range. False for a sigmoid fit (no real peak
                       found -- t_opt is the scan edge closest to the plateau) or a
                       Gaussian fit that landed at/outside the range.
        """
        results = {}

        # --- Try Gaussian (peak within range) ---
        try:
            p0_gauss = [
                np.max(p_data) - np.min(p_data),
                t_data[np.argmax(p_data)],
                (np.max(t_data) - np.min(t_data)) / 4,
                np.min(p_data),
            ]
            popt, _ = curve_fit(self.gaussian_1d, t_data, p_data, p0=p0_gauss, maxfev=10000)
            residual = np.sum((self.gaussian_1d(t_data, *popt) - p_data) ** 2)
            t_opt = popt[1]
            in_range = np.min(t_data) < t_opt < np.max(t_data)
            results['gaussian'] = {
                'popt': popt, 'residual': residual,
                't_opt': t_opt, 'in_range': in_range,
            }
        except RuntimeError:
            pass

        # --- Try sigmoid (still rising/falling -- no peak within range) ---
        try:
            p0_sig = [
                np.max(p_data) - np.min(p_data),
                np.mean(t_data),
                1.0,
                np.min(p_data),
            ]
            popt, _ = curve_fit(self.sigmoid_1d, t_data, p_data, p0=p0_sig, maxfev=10000)
            residual = np.sum((self.sigmoid_1d(t_data, *popt) - p_data) ** 2)
            # Sigmoid never truly peaks -- recommend moving to whichever edge is
            # closer to the plateau (direction given by the sign of L).
            t_opt = np.max(t_data) if popt[0] > 0 else np.min(t_data)
            results['sigmoid'] = {
                'popt': popt, 'residual': residual,
                't_opt': t_opt, 'in_range': False,
            }
        except RuntimeError:
            pass

        if not results:
            raise RuntimeError("Neither Gaussian nor sigmoid fit converged on this scan.")

        best_name = min(results, key=lambda k: results[k]['residual'])
        best = dict(results[best_name])
        best['fit_type'] = best_name
        return best

    def weighted_centroid_1d(self, t_data, p_data, threshold_frac=0.8):
        """
        Robust, fit-free peak-position estimate: a power-weighted centroid using
        only the points at or above `threshold_frac` of the way from the data's
        minimum to its maximum. This is far more repeatable than a parametric fit
        on scans that are noisy, flat-topped, or have a non-monotonic dip (e.g.
        stage backlash artifacts) -- those low-power points get near-zero weight
        instead of pulling a curve fit off-center or causing it to fail outright.

            t_data: 1D array of positions (microns).
            p_data: 1D array of powers, same length as t_data.
            threshold_frac: fraction (0-1) of the (min, max) power range above
                which points are included in the centroid. 0.8 means only the
                top 20% of the swing is used.

        Returns (t_opt, in_range):
            t_opt    : power-weighted centroid position (microns).
            in_range : False if power at either scan edge is still close to the
                       peak (within `edge_frac` of the swing) -- i.e. the true
                       peak likely lies outside the scanned range and the range
                       should be widened. True if power has genuinely dropped
                       off on both sides, meaning the peak was captured.
        """
        t_data = np.asarray(t_data)
        p_data = np.asarray(p_data)

        p_min, p_max = np.min(p_data), np.max(p_data)
        swing = p_max - p_min

        if swing <= 0:
            # Flat data (e.g. no signal) -- fall back to the midpoint.
            return float(np.mean(t_data)), False

        threshold = p_min + threshold_frac * swing
        mask = p_data >= threshold
        if not np.any(mask):
            mask = p_data >= np.percentile(p_data, 90)  # fallback safety net

        weights = p_data[mask] - p_min
        if np.sum(weights) == 0:
            t_opt = float(t_data[np.argmax(p_data)])
        else:
            t_opt = float(np.sum(t_data[mask] * weights) / np.sum(weights))

        # Edge check: if power at either endpoint is still close to the peak,
        # the scan hasn't rolled off on that side -- the true peak may be
        # further out. Only flag in_range=True when both edges have dropped.
        edge_frac = 0.9
        edge_threshold = p_min + edge_frac * swing
        left_high  = p_data[0]  >= edge_threshold
        right_high = p_data[-1] >= edge_threshold
        in_range = not (left_high or right_high)

        return t_opt, in_range

    # ------------------------------------------------------------------
    # Scans
    # ------------------------------------------------------------------
    # Named raster-scan range presets (XY FULL width, microns -- the spiral covers
    # +/- half of this; e.g. 20 -> +/-10 um). generate_linear_spiral's step count
    # scales 2:1 with range, matching the original narrow/broad presets
    # (5um -> 10 steps, 20um -> 40 steps).
    RASTER_NARROW_UM = 5
    # Exceptions from raster_fit treated as "fit failed" by align_waveguide.
    RASTER_FIT_ERRORS = (RuntimeError, ValueError, TypeError)
    RASTER_BROAD_UM = 20
    RASTER_EXTRA_BROAD_UM = 40

    # Named Z-scan range presets (backward travel, microns, after the fixed 1um forward
    # safety move -- see z_scan_verbose()).
    Z_NARROW_BACK_UM = 2
    Z_BROAD_BACK_UM = 5

    # Retract both fibers by this much (away from the sample) after a waveguide
    # is successfully aligned, before advancing the chip to the next one -- see
    # run_all_waveguides(). Keeps the fiber from sitting right at its aligned
    # (closest) Z position during the lateral chip move to the next waveguide.
    Z_RETRACT_AFTER_ALIGNMENT_UM = 0.5

    def raster_scan(self, stage, scan_range):
        """
        Perform an XY raster (linear spiral) scan on 'l' or 'r' and return the
        (X, Y, power) datapoints.

            scan_range: FULL width of the scan in microns -- the linear spiral covers
                +/- scan_range/2 around the start point in X and Y (verified from
                generate_linear_spiral: 20 -> +/-10 um, 10 -> +/-5 um, 5 -> +/-2.5 um).
                E.g. RASTER_NARROW_UM (5), RASTER_BROAD_UM (20), RASTER_EXTRA_BROAD_UM (40).
                Number of steps scales as 2 * scan_range (matches the original presets).
        """
        line_numbers = [0, 1, 2]  # motion i/o for left XY, right XY, all Z
        speed = 9
        num_steps = max(int(round(2 * scan_range)), 1)
        commands = self.flc.pgen.generate_linear_spiral((scan_range, scan_range), num_steps)
        result = self.flc.scan_path(stage, commands, speed, line_numbers, perform_regression=False)
        return result['datapoints']

    # Default Z-scan forward safety move (microns), used unless overridden.
    Z_DEFAULT_FORWARD_UM = 1

    def z_scan(self, stage, z_backward, z_forward=Z_DEFAULT_FORWARD_UM):
        """Perform a Z scan on 'l' or 'r', fit a parabola, and return the optimal Z offset."""
        result = self.z_scan_verbose(stage, z_backward, z_forward)
        return result['z_opt']

    def z_scan_verbose(self, stage, z_backward, z_forward=Z_DEFAULT_FORWARD_UM):
        """
        Same scan as z_scan(), but returns the full data + fit instead of just the optimal
        Z offset -- useful for plotting (see src/ScanGUI.py). Returns a dict with keys:
        datapoints, z_tun, Pz_tun, fitparams, fitcov, z_opt.

            z_backward: backward travel in microns, e.g. Z_NARROW_BACK_UM (2),
                Z_BROAD_BACK_UM (5), or any custom value.
            z_forward: forward safety move in microns before the backward sweep. Defaults
                to Z_DEFAULT_FORWARD_UM (1um); can be overridden for a custom scan.
        """
        commands = [['Z', z_forward], ['Z', -z_backward]]

        line_numbers = [0, 1, 2]
        speed = 6

        result = self.flc.scan_path(stage, commands, speed, line_numbers, perform_regression=False)
        datapoints = result['datapoints']
        z_tun = datapoints[:, 0]
        Pz_tun = datapoints[:, 2]

        fitparams, fitcov = curve_fit(self.parabola, z_tun, Pz_tun)
        fit_par = self.parabola(z_tun, *fitparams)
        z_opt = z_tun[np.argmax(fit_par)]
        print(z_opt)

        return {
            'datapoints': datapoints,
            'z_tun': z_tun,
            'Pz_tun': Pz_tun,
            'fitparams': fitparams,
            'fitcov': fitcov,
            'z_opt': z_opt,
        }

    def x_scan_verbose(self, stage, x_range, backlash_overshoot=2.0, speed=6):
        """
        1D scan along X, centred at the current position, with backlash
        compensation and single-direction data collection:

          1. Move past the -x_range start point by `backlash_overshoot` um
             (setup move, no data collected).
          2. Approach -x_range moving in the SAME direction (+X) as the upcoming
             data sweep (setup move, no data collected) -- this takes up any
             mechanical backlash before the scan starts, so the actual sweep
             never has to reverse direction.
          3. Sweep continuously from -x_range to +x_range in a single +X move,
             collecting data only during this one-directional pass.
          4. Return to the original (true) starting position.

        The optimum position is found via a power-weighted centroid
        (see weighted_centroid_1d) rather than a parametric fit, since it is
        far more repeatable on noisy, flat-topped, or slightly non-monotonic
        scan data.

            x_range: half-width of the scan in microns (scan spans +-x_range).
            backlash_overshoot: distance (um) to overshoot past the start point
                before approaching it from the scan direction. Default 2.0 um.
            speed: stage speed setting used for both setup and sweep moves.

        Returns a dict with keys: datapoints, x_tun, Px_tun, x_opt, in_range,
        threshold_frac.
        """
        stage = stage.lower()
        assert stage in ('l', 'r'), "Stage must be 'l' or 'r'."

        # True center position, captured before any motion, so we can return here.
        origin = self.stg.query_position(stage)

        # --- Backlash-compensation setup moves (no data collected) ---
        self.stg.set_speed(stage, speed)
        self.stg.move_relative(stage, 'X', -(x_range + backlash_overshoot), wait=True)
        self.stg.move_relative(stage, 'X', backlash_overshoot, wait=True)
        # Now sitting at (origin_X - x_range), approached moving in +X --
        # the same direction the data sweep is about to travel.

        # --- Single continuous +X sweep: the only leg where data is collected ---
        commands = [['X', 2 * x_range]]
        line_numbers = [0, 1, 2]
        result = self.flc.scan_path(stage, commands, speed, line_numbers,
                                    perform_regression=False, figure_axes=['X', 'Z'],
                                    return_to_origin=False)
        datapoints = result['datapoints']
        # datapoints[:, 0] runs 0 -> 2*x_range relative to the sweep's start
        # point; shift back to the usual -x_range -> +x_range convention.
        x_tun = datapoints[:, 0] - x_range
        Px_tun = datapoints[:, 2]

        # --- Return to the true original position ---
        self.stg.move_absolute(stage, x=origin[0], y=origin[1], z=origin[2])

        threshold_frac = 0.8
        x_opt, in_range = self.weighted_centroid_1d(x_tun, Px_tun, threshold_frac=threshold_frac)
        print(f"X scan optimum (centroid): {x_opt:.4f} um (in_range={in_range})")
        if not in_range:
            print("  WARNING: power still high at a scan edge -- peak may lie "
                  "outside the range. Consider widening x_range.")

        return {
            'datapoints': datapoints,
            'x_tun': x_tun,
            'Px_tun': Px_tun,
            'x_opt': x_opt,
            'in_range': in_range,
            'threshold_frac': threshold_frac,
        }

    def y_scan_verbose(self, stage, y_range, backlash_overshoot=2.0, speed=6):
        """
        1D scan along Y, centred at the current position, with backlash
        compensation and single-direction data collection. See x_scan_verbose
        for the full description of the motion protocol -- this is the same
        sequence along Y instead of X.

            y_range: half-width of the scan in microns (scan spans +-y_range).
            backlash_overshoot: distance (um) to overshoot past the start point
                before approaching it from the scan direction. Default 2.0 um.
            speed: stage speed setting used for both setup and sweep moves.

        Returns a dict with keys: datapoints, y_tun, Py_tun, y_opt, in_range,
        threshold_frac.
        """
        stage = stage.lower()
        assert stage in ('l', 'r'), "Stage must be 'l' or 'r'."

        origin = self.stg.query_position(stage)

        # --- Backlash-compensation setup moves (no data collected) ---
        self.stg.set_speed(stage, speed)
        self.stg.move_relative(stage, 'Y', -(y_range + backlash_overshoot), wait=True)
        self.stg.move_relative(stage, 'Y', backlash_overshoot, wait=True)
        # Now sitting at (origin_Y - y_range), approached moving in +Y.

        # --- Single continuous +Y sweep: the only leg where data is collected ---
        commands = [['Y', 2 * y_range]]
        line_numbers = [0, 1, 2]
        result = self.flc.scan_path(stage, commands, speed, line_numbers,
                                    perform_regression=False, figure_axes=['Y', 'Z'],
                                    return_to_origin=False)
        datapoints = result['datapoints']
        y_tun = datapoints[:, 0] - y_range
        Py_tun = datapoints[:, 2]

        # --- Return to the true original position ---
        self.stg.move_absolute(stage, x=origin[0], y=origin[1], z=origin[2])

        threshold_frac = 0.8
        y_opt, in_range = self.weighted_centroid_1d(y_tun, Py_tun, threshold_frac=threshold_frac)
        print(f"Y scan optimum (centroid): {y_opt:.4f} um (in_range={in_range})")
        if not in_range:
            print("  WARNING: power still high at a scan edge -- peak may lie "
                  "outside the range. Consider widening y_range.")

        return {
            'datapoints': datapoints,
            'y_tun': y_tun,
            'Py_tun': Py_tun,
            'y_opt': y_opt,
            'in_range': in_range,
            'threshold_frac': threshold_frac,
        }

    # ------------------------------------------------------------------
    # Combined 3D scan: Archimedean XY spiral + Z
    # ------------------------------------------------------------------
    def generate_archimedean_spiral_3d(self, xy_radius, z_backward, num_turns=3, points_per_turn=24):
        """
        Generate a combined XY + Z path for a single simultaneous 3D scan: a true (polar)
        Archimedean spiral in XY -- radius grows linearly with angle, r = a * theta --
        while Z follows the same shape as z_scan(): 1 um forward first (a small safety
        move), then the rest of the travel happens moving back, spread across the spiral.
        The result is a conical spiral / helix.

        The stages only move one axis at a time (no coordinated multi-axis interpolation),
        so this is a discretized staircase approximation of the spiral, not continuous
        motion -- higher points_per_turn gives a smoother spiral at the cost of more
        individual serial commands (and scan time).

            xy_radius: maximum radius of the spiral, in microns.
            z_backward: total Z travel (microns) during the "moving back" portion, i.e.
                the same role as the magnitude of the second command in z_scan's
                [['Z', 1], ['Z', -z_backward]].
            num_turns: number of full revolutions of the spiral.
            points_per_turn: angular resolution of the spiral (commands scale with this).

        Returns a list of (axis, distance) commands, axis in {'X', 'Y', 'Z'}.
        """
        num_points = max(int(round(num_turns * points_per_turn)), 1)
        theta_max = num_turns * 2 * np.pi
        a = xy_radius / theta_max if theta_max > 0 else 0.0

        thetas = np.linspace(0, theta_max, num_points + 1)
        radii = a * thetas
        xs = radii * np.cos(thetas)
        ys = radii * np.sin(thetas)

        # Z profile: starts at +1 (matching the initial pure-Z command below) and ramps
        # down to (1 - z_backward) over the course of the spiral -- 1 um forward, the
        # rest moving back, same convention as z_scan().
        zs = np.linspace(1.0, 1.0 - z_backward, num_points + 1)

        # Initial pure-Z safety move, exactly like z_scan()'s first ['Z', 1] command.
        commands = [('Z', 1.0)]

        prev_x, prev_y, prev_z = xs[0], ys[0], zs[0]
        for x, y, z in zip(xs[1:], ys[1:], zs[1:]):
            dx = x - prev_x
            dy = y - prev_y
            dz = z - prev_z
            if dx != 0:
                commands.append(('X', dx))
            if dy != 0:
                commands.append(('Y', dy))
            if dz != 0:
                commands.append(('Z', dz))
            prev_x, prev_y, prev_z = x, y, z

        return commands

    def scan_path_3d(self, stage, commands, speed_setting, line_numbers, **kwargs):
        """
        3-axis analogue of FirstLightController.scan_path(): tracks position in X, Y, AND
        Z simultaneously (the original tracks only two axes at a time, which can't
        represent a combined XY+Z path). Reuses FirstLightController's generic
        (axis-agnostic) helpers -- unpackbits, motion_groups, round_commands_to_device_ppm
        -- rather than duplicating or modifying that tested motion/DAQ-sync code.

        commands: list of (axis, distance) with axis in {'X', 'Y', 'Z'}.
        Returns a dict with 'datapoints' (N x 4: X, Y, Z, power), 'raw_data', and 'origin'.
        """
        flc = self.flc
        stage = stage.lower()
        assert stage in ('l', 'r'), "Stage must be 'l' or 'r'."

        dev_xy, dev_z, _ = self.stg.allocation(stage)
        minimum_move_time = kwargs.get('minimum_move_time', max(dev_xy.query_delay, dev_z.query_delay))
        round_commands = kwargs.get('round_commands', True)
        if round_commands:
            driver_ppm = min(dev_xy.driver_ppm, dev_z.driver_ppm)
            commands = flc.round_commands_to_device_ppm(commands, driver_ppm)

        return_to_origin = kwargs.get('return_to_origin', True)
        samples_per_call = kwargs.get('samples_per_call', int(flc.pm.sample_rate / 10))
        timeout = kwargs.get('timeout', 3.0)

        origin = self.stg.query_position(stage)
        self.stg.set_speed(stage, speed_setting)

        full_pow_data = np.array([])
        full_mot_data = np.array([])
        pow_buffer = np.zeros(samples_per_call)
        mot_buffer = np.zeros(samples_per_call, dtype=np.uint32)

        print("Starting 3D spiral motion...")
        flc.pm.start()
        try:
            with tqdm(total=len(commands), desc="3D Motion In Progress", unit="item") as pbar:
                for axis, d in commands:
                    pbar.set_description(f"Current Move: ({axis}, {d})")
                    pbar.update(1)

                    in_motion = False
                    motion_started = False
                    start_time = time.perf_counter()
                    waiting_for_minimum_move_time = True

                    self.stg.move_relative(stage, axis, d, wait=False)
                    while (in_motion or not motion_started) or waiting_for_minimum_move_time:
                        if time.perf_counter() - start_time > timeout:
                            if not motion_started:
                                raise Exception(
                                    "Motion loop timed out without motion starting. Did your device move?"
                                )

                        flc.pm.read(pow_buffer, mot_buffer, samples_per_call)
                        mot_bitarray = np.bitwise_or.reduce(
                            flc.unpackbits(mot_buffer, 32)[:, line_numbers], axis=1,
                        )
                        full_pow_data = np.append(full_pow_data, pow_buffer)
                        full_mot_data = np.append(full_mot_data, mot_bitarray)

                        in_motion = full_mot_data[-1]
                        if not motion_started:
                            motion_started = 1 in mot_bitarray
                        waiting_for_minimum_move_time = time.perf_counter() - start_time < minimum_move_time
        except Exception as e:
            print(f"3D scan failed with exception: {e}.")
            raise e
        finally:
            flc.pm.stop()

        if return_to_origin:
            print("Returning to original position...")
            self.stg.move_absolute(stage, x=origin[0], y=origin[1], z=origin[2])

        _, power_groups = flc.motion_groups(full_pow_data, full_mot_data)

        datapoints = None
        position = np.array([0.0, 0.0, 0.0])
        for i in range(len(power_groups)):
            axis, d = commands[i]
            delta = np.array([
                d if axis == 'X' else 0.0,
                d if axis == 'Y' else 0.0,
                d if axis == 'Z' else 0.0,
            ])
            startpoint = position
            endpoint = position + delta

            pow_data_chunk = np.asarray(power_groups[i]).reshape(-1, 1)
            n = pow_data_chunk.shape[0]
            frac = np.array([1.0]) if n == 1 else np.linspace(0, 1, n)
            pos_chunk = startpoint[None, :] + frac[:, None] * (endpoint - startpoint)[None, :]

            chunk = np.concatenate((pos_chunk, pow_data_chunk), axis=1)
            datapoints = chunk if datapoints is None else np.append(datapoints, chunk, axis=0)

            position = endpoint

        return {
            'datapoints': datapoints,
            'raw_data': (full_pow_data, full_mot_data),
            'origin': origin,
        }

    def spiral_scan_3d(self, stage, xy_radius, z_backward, num_turns=3, points_per_turn=24,
                        speed=6, line_numbers=(0, 1, 2)):
        """Run the combined XY-spiral + Z 3D scan and return its datapoints (X, Y, Z, power)."""
        commands = self.generate_archimedean_spiral_3d(xy_radius, z_backward, num_turns, points_per_turn)
        result = self.scan_path_3d(stage, commands, speed, list(line_numbers))
        return result['datapoints']

    @staticmethod
    def gaussian_fit_func_3d(xyz, a, x0, sigxsq, y0, sigysq, z0, sigzsq):
        x = xyz[:, 0]
        y = xyz[:, 1]
        z = xyz[:, 2]
        return a * np.exp(-((x - x0) ** 2 / sigxsq + (y - y0) ** 2 / sigysq + (z - z0) ** 2 / sigzsq))

    def raster_fit_3d(self, datapoints):
        """Fit a 3D (axis-aligned) gaussian to combined XYZ scan datapoints; return (x0, y0, z0)."""
        xyz_points = datapoints[:, 0:3]
        P_points = datapoints[:, 3]

        p0 = [
            1,
            0, (xyz_points[:, 0].max() - xyz_points[:, 0].min()) / 2 or 1,
            0, (xyz_points[:, 1].max() - xyz_points[:, 1].min()) / 2 or 1,
            0, (xyz_points[:, 2].max() - xyz_points[:, 2].min()) / 2 or 1,
        ]

        fitparams, fitcov = curve_fit(self.gaussian_fit_func_3d, xyz_points, P_points, p0, maxfev=10000)

        x0, y0, z0 = fitparams[1], fitparams[3], fitparams[5]

        # Safety check: reject fits that land well outside the scanned volume, mirroring
        # the sanity clamp in raster_fit().
        margin = 1.5
        xr = (xyz_points[:, 0].min() - margin, xyz_points[:, 0].max() + margin)
        yr = (xyz_points[:, 1].min() - margin, xyz_points[:, 1].max() + margin)
        zr = (xyz_points[:, 2].min() - margin, xyz_points[:, 2].max() + margin)
        if not (xr[0] <= x0 <= xr[1] and yr[0] <= y0 <= yr[1] and zr[0] <= z0 <= zr[1]):
            print("3D fit landed outside the scanned volume -- rejecting, returning (0, 0, 0).")
            x0 = y0 = z0 = 0.0

        print(f"3D fit center: X={x0:.3f}, Y={y0:.3f}, Z={z0:.3f}")
        print('Max is: ', np.max(P_points))
        return x0, y0, z0

    def fine_tune(self):
        """
        Full fine-alignment sequence (broad Z-scan + narrow XY raster) for both fibers.
        NOTE: preserved verbatim from the original notebook, which moved the 'l' stage
        along Z for both the left AND right z-translation results. Verify this is
        intentional before relying on it -- it may be a pre-existing bug (likely meant
        `self.stg.move_relative('r', 'Z', z_trans_r)`).
        """
        z_trans_l = self.z_scan('l', self.Z_BROAD_BACK_UM)
        self.stg.move_relative('l', 'Z', z_trans_l)
        raster_data = self.raster_scan('l', self.RASTER_NARROW_UM)
        x0, y0 = self.raster_fit(raster_data)
        self.stg.move_relative('l', 'X', x0)
        self.stg.move_relative('l', 'Y', y0)

        z_trans_r = self.z_scan('r', self.Z_BROAD_BACK_UM)
        self.stg.move_relative('l', 'Z', z_trans_r)  # see docstring note above
        raster_data = self.raster_scan('r', self.RASTER_NARROW_UM)
        x0, y0 = self.raster_fit(raster_data)
        self.stg.move_relative('r', 'X', x0)
        self.stg.move_relative('r', 'Y', y0)

        return raster_data, z_trans_l, z_trans_r

    # ------------------------------------------------------------------
    # Chip stepping
    # ------------------------------------------------------------------
    def prep_next_waveguide(self, device_no, advance=True):
        """
        Advance the chip stage to the next waveguide position without performing an
        alignment (used when the current waveguide didn't have enough signal to align to).
        Returns (device_no, il) with il = -100 as a sentinel "no signal" insertion loss.
        The chip is NOT moved if advance=False (e.g. the last device of a run) or if
        device_no is already the last device of the chip layout.
        """
        il = -100
        if advance and device_no < self.layout.num_devices:
            self.advance_chip(device_no)
        return device_no, il

    def advance_chip(self, device_no):
        """
        Move the chip stage from device_no to device_no + 1, using self.layout.
        SCG TFLN 2026 layout: -5, -7, -5, -7, -5 um within a set, then -225 um
        to the first waveguide of the next set (6 steps = one 254 um pitch).
        """
        self.stg.set_speed('m', 9)
        self.stg.move_relative('m', 'X', self.layout.move_distance(device_no, device_no + 1),
                               wait=True)

    def move_to_device(self, current_no, target_no):
        """Move the chip stage from device current_no to target_no; returns the distance."""
        distance = self.layout.move_distance(current_no, target_no)
        self.stg.set_speed('m', 9)
        self.stg.move_relative('m', 'X', distance, wait=True)
        return distance

    # ------------------------------------------------------------------
    # Transfer function measurement
    # ------------------------------------------------------------------
    def measure_transfer_function(self, tsl770, daq, folder_path, device_no, file_suffix=''):
        """
        Sweep the tunable laser (TSL770) and record the transfer function on the DAQ,
        saving a plot (device_no_<n>.png) and raw data (device_no_<n>.csv) to folder_path.

        tsl770: connected SantecTunableLaser.TSL instance.
        daq: a USB6363-like object with an `ai_task` (nidaqmx.Task) already configured
             with the desired analog input channels, plus configure_sampling/start/read/stop.
        file_suffix: appended to the saved file names, e.g. '_gain3e3' ->
             device_no_<n>_gain3e3.png/.csv. Default '' keeps the original names.

        Returns the peak voltage on the NewFocus 2051 detector channel (ai4, the
        'SHGvoltage' column -- index TF_DETECTOR_INDEX), used for the saturation check.
        """
        start_wavelength = 1500e-9
        stop_wavelength = 1620e-9
        sample_rate = 10000
        sweep_speed = 200  # nm/s
        sweep_range = stop_wavelength - start_wavelength
        sweep_time = sweep_range * 1e9 / sweep_speed  # seconds
        n770 = int(sweep_time * sample_rate)
        samples = np.arange(n770)

        trigger_step = 100e-12

        # Configure TSL770 for sweeping
        tsl770.wavelength_start(start_wavelength)
        tsl770.wavelength_stop(stop_wavelength)
        tsl770.trigger_step(trigger_step)  # useful for 200 nm/s; caps sweep speed, set first
        tsl770.sweep_speed(sweep_speed)
        tsl770.trigger_setting(1)  # 1 - time trigger; nonuniform wvl spacing, 0 - wavelength trigger
        tsl770.sweep_mode(1)  # continuous sweep

        # Configure DAQ
        daq.ai_task.triggers.start_trigger.cfg_dig_edge_start_trig(
            trigger_source="/Dev2/PFI5", trigger_edge=Edge.RISING
        )

        t_samp_daq = 1 / sample_rate
        t_samp_770 = trigger_step * 1e9 / sweep_speed
        daq.configure_sampling(sample_rate, n770)
        tsl770.wavelength(start_wavelength)

        time.sleep(0.6)  # allow lasers to settle

        # Measure data
        tsl770.sweep_state(1)
        daq.start()
        data = daq.read()
        daq.stop()

        raw_wavelength_data = tsl770.read_wavelength()
        t_daq = t_samp_daq * samples
        t_770 = t_samp_770 * np.arange(len(raw_wavelength_data))
        steps_770 = np.interp(t_daq, t_770, raw_wavelength_data)

        time.sleep(0.6)

        folder_name = folder_path + '/device_no_'

        plt.clf()
        plt.plot(steps_770, np.array(data[0][1]))
        plt.xlabel(r'Wavelength ($\mu$m)')
        plt.ylabel('PD output voltage (V)')
        plt.savefig(folder_name + str(device_no) + file_suffix + '.png')

        dataT = np.reshape(data, (3, len(steps_770))).T
        data_new = np.column_stack((dataT, steps_770))
        np.savetxt(folder_name + str(device_no) + file_suffix + '.csv', data_new, delimiter=',', header=self.header)

        return float(np.max(np.array(data[0][self.TF_DETECTOR_INDEX])))

    # ------------------------------------------------------------------
    # Transfer-function detector gain check (NewFocus 2051 on ai4)
    # ------------------------------------------------------------------
    # The TF DAQ task reads "Dev2/ai5, Dev2/ai4, Dev2/ai0"; the NewFocus 2051 is on
    # ai4, i.e. index 1 of that list (the 'SHGvoltage' CSV column).
    TF_DAQ_CHANNELS = "Dev2/ai5, Dev2/ai4, Dev2/ai0"
    TF_DETECTOR_INDEX = 1
    # The 2051 saturates at 5 V on every gain setting. A saturated read through the
    # DAQ usually tops out slightly below 5.000 V, so treat >= this as saturated.
    TF_SATURATION_V = 4.95
    # Gain settings to step down through when saturated, normal (highest) gain first.
    TF_GAIN_LADDER = (3e4, 3e3, 3e2, 3e1, 3)

    @staticmethod
    def gain_label(gain):
        """Compact gain label for file names/messages: 3e4 -> '3e4', 3e3 -> '3e3', 3 -> '3e0'."""
        mantissa, exponent = f"{gain:.0e}".split('e')
        return f"{mantissa}e{int(exponent)}"

    def _measure_tf_once(self, tsl770, daq_factory, folder_path, device_no, file_suffix=''):
        """One transfer-function sweep on a fresh DAQ task; returns the ai4 peak voltage."""
        daq = daq_factory()
        daq.ai_task = nidaqmx.Task()
        try:
            daq.ai_task.ai_channels.add_ai_voltage_chan(self.TF_DAQ_CHANNELS)
            return self.measure_transfer_function(tsl770, daq, folder_path, device_no,
                                                  file_suffix=file_suffix)
        finally:
            # USB6363.close() never closes ai_task (see NIDAQ.py), so close the task
            # explicitly -- otherwise each sweep (now possibly several per device)
            # would leak one NI-DAQmx task.
            try:
                daq.ai_task.close()
            except Exception:
                pass

    @staticmethod
    def _append_gain_log(folder_path, row):
        """Append one row to <folder_path>/gain_log.csv (header written on first use)."""
        path = os.path.join(folder_path, 'gain_log.csv')
        is_new = not os.path.exists(path)
        with open(path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(['Device no', 'Gain', 'Peak ai4 (V)', 'Saturated', 'File', 'Note'])
            writer.writerow(row)

    def measure_transfer_function_with_gain_check(self, tsl770, daq_factory, folder_path, device_no,
                                                  gain_prompt=None, gain_ladder=None,
                                                  saturation_v=None):
        """
        Measure the transfer function at the normal (highest) gain; if the NewFocus 2051
        output on ai4 saturates, step down the gain ladder and remeasure until it no
        longer saturates (or the ladder runs out / the user skips), then ask the user to
        restore the normal gain. Every sweep's files are kept:
            device_no_<n>.csv/.png          -- first sweep, normal gain (e.g. 3e4)
            device_no_<n>_gain3e3.csv/.png  -- remeasured at 3e3
            device_no_<n>_gain3e2.csv/.png  -- remeasured at 3e2 (if 3e3 also saturated)
        and each sweep is recorded in <folder_path>/gain_log.csv.

        gain_prompt: callable(action, device_no, current_gain, next_gain, peak_v) -> bool.
            action == 'lower':   ask the user to switch the detector from current_gain to
                                 next_gain. Return True once changed (remeasure), False
                                 to skip remeasuring.
            action == 'restore': ask the user to switch back from current_gain to
                                 next_gain (the normal gain). Return value ignored.
            None = unattended: saturation is detected and logged, but nothing is
            remeasured and nobody is prompted.
        gain_ladder: gains to step through, highest first. Default TF_GAIN_LADDER.
            Assumes the detector is at gain_ladder[0] when this is called.
        saturation_v: threshold (V) at/above which a sweep counts as saturated.
            Default TF_SATURATION_V.

        Returns {'measurements': [(gain, peak_v, saturated), ...],
                 'final_gain': gain of the last sweep,
                 'still_saturated': True if the last sweep is still saturated}.
        """
        gains = list(gain_ladder) if gain_ladder else list(self.TF_GAIN_LADDER)
        sat_v = self.TF_SATURATION_V if saturation_v is None else saturation_v

        measurements = []
        idx = 0
        suffix = ''
        while True:
            gain = gains[idx]
            peak = self._measure_tf_once(tsl770, daq_factory, folder_path, device_no, suffix)
            saturated = peak >= sat_v
            measurements.append((gain, peak, saturated))
            file_name = f"device_no_{device_no}{suffix}.csv"

            if not saturated:
                if idx > 0:
                    print(f"{device_no}, TF remeasured at gain {self.gain_label(gain)} "
                          f"-- OK (peak {peak:.3f} V)")
                self._append_gain_log(folder_path, [device_no, self.gain_label(gain),
                                                    f"{peak:.4f}", False, file_name, 'ok'])
                break

            print(f"{device_no}, TF SATURATED at gain {self.gain_label(gain)} (peak {peak:.3f} V)")

            if idx + 1 >= len(gains):
                note = 'still saturated at lowest gain in ladder'
            elif gain_prompt is None:
                note = 'saturated; unattended mode -- not remeasured'
            elif not gain_prompt('lower', device_no, gain, gains[idx + 1], peak):
                note = 'saturated; user skipped remeasure'
            else:
                note = f'saturated; remeasured at {self.gain_label(gains[idx + 1])}'

            self._append_gain_log(folder_path, [device_no, self.gain_label(gain),
                                                f"{peak:.4f}", True, file_name, note])
            if not note.startswith('saturated; remeasured'):
                print(f"{device_no}, {note}")
                break

            idx += 1
            suffix = f"_gain{self.gain_label(gains[idx])}"

        if idx > 0 and gain_prompt is not None:
            gain_prompt('restore', device_no, gains[idx], gains[0], measurements[-1][1])

        return {'measurements': measurements,
                'final_gain': gains[idx],
                'still_saturated': measurements[-1][2]}

    # ------------------------------------------------------------------
    # Per-waveguide auto-alignment
    # ------------------------------------------------------------------
    def align_waveguide(self, device_no, z_trans_l, z_trans_r, threshold=0.02,
                        broad_raster_half_um=None, y_prescan_half_um=0,
                        advance_on_fail=True):
        """
        Full auto-alignment sequence for a single waveguide:
          0. (if y_prescan_half_um > 0) Vertical Y line scan, +/- y_prescan_half_um,
             femto detector: 'r' fiber first, then 'l'. Each fiber moves to its
             power-weighted Y centroid only if that scan's peak >= `threshold`
             (otherwise it stays put, so a no-light scan can't drift it).
          1. Broad raster scan on 'r' fiber (femto detector). Bail out (and advance the
             chip) if the peak is below `threshold`.
          2. Broad raster scan on 'l' fiber.
          3. Narrow Z-scan (x2) + XY raster scan on 'l' fiber (log detector).
          4. Narrow Z-scan (x2) + XY raster scan on 'r' fiber (log detector).
          5. Compute insertion loss from the peak of the final raster.

        broad_raster_half_um: half-width (+/- um) of the two broad raster scans in steps
        1-2. None = original RASTER_BROAD_UM (full width 20 = +/-10 um).
        y_prescan_half_um: half-width (+/- um) of the step-0 vertical Y line scan
        (y_scan_verbose's y_range is a true half-width). 0 = skip step 0.
        Any raster-fit failure (any of the 4 fits) skips the device: il = -100 is
        recorded and the chip moves to the next waveguide -- see skip_device below.
        advance_on_fail: if False, a failed/no-signal device does NOT move the chip
        (run_all_waveguides passes False for the last device of the run).

        Returns a dict: {device_no, il, z_trans_l, z_trans_r, aligned}.
        `aligned` is False if the sequence bailed out early (no/insufficient signal, or a
        fit failure) -- in that case the chip has already been advanced to the next
        waveguide via prep_next_waveguide, so the caller should NOT advance it again.
        """
        broad_width = (self.RASTER_BROAD_UM if broad_raster_half_um is None
                       else 2 * broad_raster_half_um)  # raster_scan takes FULL width

        # --- Broad scan, femto detector ---
        self.switch_route('1', '1')
        self.set_channel('ai0')

        # --- Step 0: vertical Y line scan (output fiber first, then input) ---
        if y_prescan_half_um and y_prescan_half_um > 0:
            for stage in ('r', 'l'):
                yscan = self.y_scan_verbose(stage, y_prescan_half_um)
                peak = float(np.max(yscan['Py_tun'])) if len(yscan['Py_tun']) else 0.0
                if peak >= threshold:
                    self.stg.move_relative(stage, 'Y', yscan['y_opt'], wait=True)
                else:
                    print(f"Device {device_no}: Y pre-scan on '{stage}' peak {peak:.4f} V "
                          f"< threshold {threshold} -- not moving this fiber in Y.")

        def skip_device(reason):
            # Failed/no-signal device: log it, record il = -100, move the chip to the
            # next waveguide (unless advance_on_fail is False, e.g. last device of a run).
            moving = advance_on_fail and device_no < self.layout.num_devices
            print(f"Waveguide {device_no} [{self.layout.describe(device_no)}]: {reason} "
                  f"-- {'skipping to next waveguide' if moving else 'skipped (last device, chip not moved)'}.")
            dn, il = self.prep_next_waveguide(device_no, advance=advance_on_fail)
            return {'device_no': dn, 'il': il, 'z_trans_l': z_trans_l,
                    'z_trans_r': z_trans_r, 'aligned': False}

        def fit_or_none(raster_data, label):
            # Any raster-fit failure -- curve_fit not converging (RuntimeError), bad
            # data (ValueError/TypeError), or a rejected/NaN centre (raise_on_reject)
            # -- returns None so the caller skips this waveguide.
            try:
                return self.raster_fit(raster_data, raise_on_reject=True)
            except self.RASTER_FIT_ERRORS as e:
                print(f"Waveguide {device_no}: {label} raster fit failed: {e}")
                return None

        stage = 'r'
        raster_data = self.raster_scan(stage, broad_width)
        if np.max(raster_data[:, 2]) < threshold:
            return skip_device(f"broad raster peak {np.max(raster_data[:, 2]):.4f} V "
                               f"< threshold {threshold}")
        fit = fit_or_none(raster_data, "broad 'r'")
        if fit is None:
            return skip_device("broad 'r' raster fit failed")
        x0, y0 = fit
        self.stg.move_relative(stage, 'X', x0, wait=True)
        self.stg.move_relative(stage, 'Y', y0, wait=True)

        stage = 'l'
        raster_data = self.raster_scan(stage, broad_width)
        fit = fit_or_none(raster_data, "broad 'l'")
        if fit is None:
            return skip_device("broad 'l' raster fit failed")
        x0, y0 = fit
        self.stg.move_relative(stage, 'X', x0, wait=True)
        self.stg.move_relative(stage, 'Y', y0, wait=True)

        # --- Small scan, log detector ---
        self.switch_route('1', '2')
        self.set_channel('ai1')

        for stage in ('l', 'r'):
            # Z-scan run twice per fiber, matching the original loop.
            for _ in range(2):
                z_trans = self.z_scan(stage, self.Z_BROAD_BACK_UM)
                if z_trans > -2:
                    self.stg.move_relative(stage, 'Z', z_trans)
                if stage == 'l':
                    z_trans_l = z_trans
                else:
                    z_trans_r = z_trans

            raster_data = self.raster_scan(stage, self.RASTER_NARROW_UM)
            fit = fit_or_none(raster_data, f"narrow '{stage}'")
            if fit is None:
                return skip_device(f"narrow '{stage}' raster fit failed")
            x0, y0 = fit
            self.stg.move_relative(stage, 'X', x0)
            self.stg.move_relative(stage, 'Y', y0)

        if self.inp_pow is None:
            raise ValueError("`inp_pow` must be set on the controller before computing insertion loss.")

        il = 10 * np.log10(self.log_pd_to_pow(np.max(raster_data[:, 2])) / self.inp_pow)
        return {'device_no': device_no, 'il': il, 'z_trans_l': z_trans_l,
                'z_trans_r': z_trans_r, 'aligned': True}

    # ------------------------------------------------------------------
    # All-waveguide loop
    # ------------------------------------------------------------------
    def run_all_waveguides(self, first_device_no, last_device_no, file_path,
                            z_trans_l=2, z_trans_r=2, threshold=0.02,
                            measure_transfer_function=True,
                            tsl770=None, daq_factory=None, folder_path=None,
                            wavelength=1560e-9, stop_check=None,
                            gain_check=False, gain_prompt=None, gain_ladder=None,
                            saturation_v=None, broad_raster_half_um=4, y_prescan_half_um=10):
        """
        Step through every waveguide from first_device_no to last_device_no (inclusive):
        auto-align (align_waveguide), append insertion loss to file_path (CSV), optionally
        measure + save a transfer function, then advance the chip to the next waveguide.

            file_path: CSV path to append rows [device_no, il] to (header assumed already written).
            measure_transfer_function: if True, requires tsl770, daq_factory, and folder_path.
            tsl770: connected SantecTunableLaser.TSL instance.
            daq_factory: zero-arg callable returning a fresh DAQ object (e.g. `USB6363`),
                         used once per successfully-aligned waveguide.
            wavelength: laser wavelength (m) to return to after each transfer-function sweep.
            stop_check: optional zero-arg callable. Checked at the start of every
                        iteration (before that waveguide's alignment begins) -- if it
                        returns True, the loop stops cleanly after whatever waveguide
                        is already in progress has fully finished (alignment, CSV row,
                        transfer function, retraction), rather than aborting mid-
                        alignment. Lets a caller (e.g. a GUI "Stop" button) request a
                        graceful stop without raising an exception.
            gain_check: if True, each transfer function goes through
                        measure_transfer_function_with_gain_check (NewFocus 2051
                        saturation check on ai4, remeasure at lower gain). Default
                        False = original behavior, a single sweep per device.
            gain_prompt: passed through to measure_transfer_function_with_gain_check.
                        None with gain_check=True = unattended: saturation is logged
                        to gain_log.csv but not remeasured.
            gain_ladder, saturation_v: passed through as well (None = class defaults).
            broad_raster_half_um: half-width (+/- um) of align_waveguide's broad raster
                        scans. Default 4 (+/-4 um) -- the SCG TFLN 2026 waveguides are
                        only 5-7 um apart (5, 7, 5, 7, 5). Pass None for the original +/-10 um.
            y_prescan_half_um: half-width (+/- um) of the vertical Y line scan run on
                        both fibers before any raster (align_waveguide step 0).
                        Default 10 (+/-10 um); 0 = off.
            Chip stepping between devices follows self.layout (see ChipLayout). The
            chip is NOT advanced after last_device_no -- the stage stays on it.
        """
        if measure_transfer_function and (tsl770 is None or daq_factory is None or folder_path is None):
            raise ValueError("tsl770, daq_factory, and folder_path are required when "
                              "measure_transfer_function=True.")

        with open(file_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            for device_no in range(first_device_no, last_device_no + 1):
                if stop_check is not None and stop_check():
                    print(f"Stop requested -- halting before device {device_no}.")
                    break

                is_last = device_no >= last_device_no
                result = self.align_waveguide(device_no, z_trans_l, z_trans_r, threshold=threshold,
                                              broad_raster_half_um=broad_raster_half_um,
                                              y_prescan_half_um=y_prescan_half_um,
                                              advance_on_fail=not is_last)
                device_no = result['device_no']
                il = result['il']
                z_trans_l = result['z_trans_l']
                z_trans_r = result['z_trans_r']

                writer.writerow([device_no, il])
                f.flush()
                print(f"{device_no} [{self.layout.describe(device_no)}], Insertion loss- {il}")

                if not result['aligned']:
                    # Chip was already advanced inside prep_next_waveguide()
                    # (or deliberately left in place if this was the last device).
                    continue

                if measure_transfer_function:
                    self.switch_route('1', '3')
                    time.sleep(0.1)  # time for the switch
                    if gain_check:
                        self.measure_transfer_function_with_gain_check(
                            tsl770, daq_factory, folder_path, device_no,
                            gain_prompt=gain_prompt, gain_ladder=gain_ladder,
                            saturation_v=saturation_v,
                        )
                    else:
                        daq = daq_factory()
                        daq.ai_task = nidaqmx.Task()
                        daq.ai_task.ai_channels.add_ai_voltage_chan("Dev2/ai5, Dev2/ai4, Dev2/ai0")

                        self.measure_transfer_function(tsl770, daq, folder_path, device_no)

                        daq.close()
                    tsl770.wavelength(wavelength)
                    time.sleep(0.5)

                # Retract both fibers slightly before the lateral chip move to the
                # next waveguide -- done AFTER the transfer-function measurement
                # (which needs the fiber still at its aligned, peak-coupling
                # position) and BEFORE advance_chip() (so the fiber isn't sitting
                # at its closest Z position while the chip moves laterally under it).
                self.stg.move_relative('l', 'Z', -self.Z_RETRACT_AFTER_ALIGNMENT_UM, wait=True)
                self.stg.move_relative('r', 'Z', -self.Z_RETRACT_AFTER_ALIGNMENT_UM, wait=True)

                if not is_last:
                    self.advance_chip(device_no)

        return z_trans_l, z_trans_r
