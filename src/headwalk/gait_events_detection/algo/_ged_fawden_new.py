import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt, find_peaks
from typing import Sequence, Literal
from typing_extensions import Self

from .base import BaseGeDetector
from ...utils.AdaptedMatlabAHRS.AHRS import AHRS


class GedFawdenNew(BaseGeDetector):
    """
    TP-EAR implementation for a single head-mounted IMU.

    Expected input columns:
        acc_is, acc_ml, acc_ap
        gyr_is, gyr_ml, gyr_ap

    Axis convention in the input dataframe:
        acc_is -> sensor z / infero-superior
        acc_ml -> sensor y / medio-lateral
        acc_ap -> sensor x / antero-posterior

        gyr_is -> sensor z
        gyr_ml -> sensor y
        gyr_ap -> sensor x

    The IS acceleration is inverted before AHRS correction:
        AccZ = -acc_is

    Outputs:
        self.ic_list_  -> DataFrame with column "ic"
        self.fc_list_  -> DataFrame with column "fc"
        self.ic_side_  -> Series with "L" / "R"
        self.fc_side_  -> Series with "L" / "R"
    """

    def __init__(
        self,
        si_low_hz: float = 0.5,
        si_high_hz: float = 12.0,
        ml_lowpass_hz: float = 20.0,
        ssa_window_len_s: float = 2.0,
        amp_thres: float = 0.8,
        sharpening_weight: float = 0.6,
        select_freq: bool = True,
        si_freq_band_hz: tuple[float, float] = (1.2, 2.8),
        ml_freq_band_hz: tuple[float, float] = (0.6, 1.4),
        max_ssa_components: int = 20,
        positive_ml_slope_side: Literal["L", "R"] = "R",
    ) -> None:
        self.si_low_hz = float(si_low_hz)
        self.si_high_hz = float(si_high_hz)
        self.ml_lowpass_hz = float(ml_lowpass_hz)
        self.ssa_window_len_s = float(ssa_window_len_s)
        self.amp_thres = float(amp_thres)
        self.sharpening_weight = float(sharpening_weight)
        self.select_freq = bool(select_freq)
        self.si_freq_band_hz = si_freq_band_hz
        self.ml_freq_band_hz = ml_freq_band_hz
        self.max_ssa_components = int(max_ssa_components)

        # Fawden-style mapping:
        # dominant ML slope > 0 -> right IC by default.
        self.positive_ml_slope_side = positive_ml_slope_side

        self.ic_list_ = pd.DataFrame(columns=["ic"])
        self.fc_list_ = pd.DataFrame(columns=["fc"])
        self.ic_side_ = pd.Series(dtype=str)
        self.fc_side_ = pd.Series(dtype=str)
        self.sampling_rate_hz = None

    def detect(
        self,
        data: pd.DataFrame,
        *,
        sampling_rate_hz: float,
        acc_is_col: str = "acc_is",
        acc_ml_col: str = "acc_ml",
        acc_ap_col: str = "acc_ap",
        gyr_is_col: str = "gyr_is",
        gyr_ml_col: str = "gyr_ml",
        gyr_ap_col: str = "gyr_ap",
        plot_debug: bool = True,
        **kwargs,
    ) -> Self:
        fs = float(sampling_rate_hz)
        self.sampling_rate_hz = fs

        raw_imu = data[
            [acc_is_col, acc_ml_col, acc_ap_col, gyr_is_col, gyr_ml_col, gyr_ap_col]
        ].astype(float).dropna().reset_index(drop=True)

        # Build AHRS input in x, y, z order:
        # x = AP, y = ML, z = -IS.
        acc_xyz = np.column_stack(
            [
                raw_imu[acc_ap_col].to_numpy(),
                raw_imu[acc_ml_col].to_numpy(),
                raw_imu[acc_is_col].to_numpy(),
            ]
        )

        gyr_xyz = np.column_stack(
            [
                raw_imu[gyr_ap_col].to_numpy(),
                raw_imu[gyr_ml_col].to_numpy(),
                raw_imu[gyr_is_col].to_numpy(),
            ]
        )

        lin_xyz = self._calculate_tilt_corrected_linear_acceleration(
            acc_xyz=acc_xyz,
            gyr_xyz=gyr_xyz,
            g_val=9.81,
        )

        # After correction:
        # x = AP, y = ML, z = IS/down.
        acc_ap_linear = lin_xyz[:, 0]
        acc_ml_linear = lin_xyz[:, 1]
        acc_is_linear = lin_xyz[:, 2]

        if plot_debug:
            self._plot_acc_correction_debug(
                raw_xyz=acc_xyz,
                linear_xyz=lin_xyz,
                fs=fs,
            )

        acc_si = self._bandpass_filter(
            acc_is_linear,
            self.si_low_hz,
            self.si_high_hz,
            fs,
        )
        acc_ml = self._lowpass_filter(
            acc_ml_linear,
            self.ml_lowpass_hz,
            fs,
        )

        window_len = max(2, int(round(self.ssa_window_len_s * fs)))

        ssa_si = self._ssa_decompose(acc_si, window_len)
        ssa_ml = self._ssa_decompose(acc_ml, window_len)

        if self.select_freq:
            acc_si_dominant = self._select_rc_by_frequency(
                ssa_si,
                fs,
                self.si_freq_band_hz,
                fallback_component=1,
            )
            acc_ml_dominant = self._select_rc_by_frequency(
                ssa_ml,
                fs,
                self.ml_freq_band_hz,
                fallback_component=1,
            )
        else:
            acc_si_dominant = self._reconstruct_ssa_component(ssa_si, 1)
            acc_ml_dominant = self._reconstruct_ssa_component(ssa_ml, 1)

        ic_indices, fc_indices = self._perform_si_windowing(
            acc_si_dominant=acc_si_dominant,
            si_raw=acc_si,
            sample_rate_hz=fs,
        )

        ic_sides = self._find_ic_side_from_dominant_ml(
            acc_ml_dominant,
            ic_indices,
        )
        fc_sides = self._assign_fc_side_opposite_ic(
            fc_indices,
            ic_indices,
            ic_sides,
        )

        self._store_outputs(ic_indices, fc_indices, ic_sides, fc_sides)

        if plot_debug:
            t_sec = np.arange(len(acc_si)) / fs
            self._plot_debug(
                t=t_sec,
                si_filt=acc_si,
                si_dom=acc_si_dominant,
                ml_filt=acc_ml,
                ml_dom=acc_ml_dominant,
                ic_idx=ic_indices,
                ic_side=ic_sides,
                fc_idx=fc_indices,
                fc_side=fc_sides,
            )

        return self

    def _calculate_tilt_corrected_linear_acceleration(
        self,
        acc_xyz: np.ndarray,
        gyr_xyz: np.ndarray,
        g_val: float = 9.81,
    ) -> np.ndarray:
        mag_xyz = np.zeros_like(acc_xyz)

        imu_measurements = np.column_stack(
            [
                acc_xyz,
                gyr_xyz,
                mag_xyz,
            ]
        )

        ahrs = AHRS(is6axis=True)
        ahrs.run(imuMeasurements=imu_measurements, plot=True)

        lin_acc_resolved = np.zeros_like(acc_xyz)

        for i in range(len(acc_xyz)):
            rot_mat = ahrs.rotmat[i]

            gravity_sensor_frame = np.matmul(
                rot_mat.T,
                np.array([0.0, 0.0, g_val]).reshape((3, 1)),
            )

            linear_sensor_frame = acc_xyz[i, :] - gravity_sensor_frame.T
            lin_acc_resolved[i, :] = np.matmul(
                rot_mat,
                linear_sensor_frame.T,
            ).squeeze()

        return lin_acc_resolved

    def _perform_si_windowing(
        self,
        acc_si_dominant: np.ndarray,
        si_raw: np.ndarray,
        sample_rate_hz: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        peaks_ic, _ = find_peaks(
            acc_si_dominant,
            distance=sample_rate_hz * 0.2,
        )

        ic_list = []
        fc_list = []

        for i, dominant_peak in enumerate(peaks_ic):
            window_start = int(dominant_peak)

            while (
                window_start > 0
                and acc_si_dominant[window_start]
                > self.amp_thres * acc_si_dominant[dominant_peak]
            ):
                window_start -= 1

            if i == len(peaks_ic) - 1:
                window_end = int(
                    np.argmin(acc_si_dominant[dominant_peak:])
                    + dominant_peak
                )
            else:
                window_end = int(
                    np.argmin(acc_si_dominant[dominant_peak:peaks_ic[i + 1]])
                    + dominant_peak
                )

            if window_end <= window_start + 1:
                continue

            window_peaks, _ = find_peaks(si_raw[window_start:window_end])

            if len(window_peaks) == 2:
                ic = int(window_peaks[-2] + window_start)
                fc = int(window_peaks[-1] + window_start)

            elif len(window_peaks) > 2:
                ic, fc = self._handle_more_than_2_peaks(
                    dominant_peak,
                    si_raw,
                    window_peaks,
                    window_start,
                )

            elif len(window_peaks) == 1:
                if len(si_raw) - (window_peaks[-1] + window_start) < 15:
                    ic = int(window_peaks[-1] + window_start)
                    fc = int(len(si_raw) - 1)
                else:
                    sharp = self._sharpen_peaks(
                        si_raw[window_start:window_end],
                        weight=self.sharpening_weight,
                    )
                    sharp_peaks, _ = find_peaks(sharp, distance=8)

                    if len(sharp_peaks) > 2:
                        ic, fc = self._handle_more_than_2_peaks(
                            dominant_peak,
                            si_raw,
                            sharp_peaks,
                            window_start,
                        )
                    elif len(sharp_peaks) == 2:
                        ic = int(sharp_peaks[-2] + window_start)
                        fc = int(sharp_peaks[-1] + window_start)
                    else:
                        cropped_signal = si_raw[window_start:window_end]

                        if len(cropped_signal[cropped_signal > 0]) > 1:
                            cropped_signal = cropped_signal[cropped_signal > 0]

                        grad = np.diff(
                            self._sharpen_peaks(
                                cropped_signal,
                                weight=self.sharpening_weight,
                            )
                        )

                        ic = int(window_peaks[-1] + window_start)

                        if window_peaks[-1] + 2 < len(grad) - 1:
                            grad = grad[window_peaks[-1] + 2:]
                        elif window_peaks[-1] > len(grad) - 1:
                            grad = np.asarray([grad[-1]])
                        else:
                            grad = grad[window_peaks[-1]:]

                        fc = int(
                            np.argmin(np.abs(grad))
                            + 1
                            + window_start
                            + window_peaks[-1]
                        )
            else:
                ic = int(dominant_peak)
                fc = int(window_end)

            ic_list.append(ic)
            fc_list.append(fc)

        return np.asarray(ic_list, dtype=int), np.asarray(fc_list, dtype=int)

    def _handle_more_than_2_peaks(
        self,
        dominant_peak: int,
        si_raw: np.ndarray,
        window_peaks: np.ndarray,
        window_start: int,
    ) -> tuple[int, int]:
        peak_nearest_dominant = int(
            np.argmin(np.abs(window_peaks - (dominant_peak - window_start)))
        )

        if peak_nearest_dominant != len(window_peaks) - 1:
            ic = int(window_peaks[peak_nearest_dominant] + window_start)
            fc_candidates = window_peaks[peak_nearest_dominant + 1:]

            fc = None
            for candidate in fc_candidates[::-1]:
                absolute_candidate = int(candidate + window_start)
                if si_raw[absolute_candidate] > 0:
                    fc = absolute_candidate
                    break

            if fc is None:
                fc = ic
                while fc < len(si_raw) - 1 and si_raw[fc] > 0:
                    fc += 1
        else:
            ic = int(window_peaks[-2] + window_start)
            fc = int(window_peaks[-1] + window_start)

        return ic, fc

    def _sharpen_peaks(
        self,
        data: np.ndarray,
        weight: float = 0.6,
    ) -> np.ndarray:
        data = np.asarray(data).flatten()

        if len(data) < 3:
            return data.copy()

        data_double_diff = np.diff(np.diff(data))
        return np.insert(data[2:] - weight * data_double_diff, 2, data[0:2])

    def _find_ic_side_from_dominant_ml(
        self,
        acc_ml_dominant: Sequence[float],
        peaks_ic: np.ndarray,
    ) -> np.ndarray:
        acc_ml_dominant = np.asarray(acc_ml_dominant)
        peaks_ic = np.asarray(peaks_ic, dtype=int)

        if len(peaks_ic) == 0:
            return np.asarray([], dtype=str)

        safe_idx = np.clip(peaks_ic, 0, len(acc_ml_dominant) - 2)
        peak_diff = acc_ml_dominant[safe_idx + 1] - acc_ml_dominant[safe_idx]

        positive_side = self.positive_ml_slope_side
        negative_side = "L" if positive_side == "R" else "R"

        return np.where(peak_diff > 0, positive_side, negative_side).astype(str)

    def _assign_fc_side_opposite_ic(
        self,
        fc_idx: np.ndarray,
        ic_idx: np.ndarray,
        ic_side: np.ndarray,
    ) -> np.ndarray:
        if len(fc_idx) == 0:
            return np.asarray([], dtype=str)

        if len(ic_idx) == 0:
            return np.asarray(["U"] * len(fc_idx), dtype=str)

        order = np.argsort(ic_idx)
        ic_sorted = np.asarray(ic_idx, dtype=int)[order]
        side_sorted = np.asarray(ic_side, dtype=str)[order]

        positions = np.searchsorted(ic_sorted, fc_idx, side="left")

        fc_sides = []
        for pos in positions:
            prev_idx = pos - 1
            if prev_idx < 0:
                fc_sides.append("U")
            else:
                fc_sides.append("L" if side_sorted[prev_idx] == "R" else "R")

        return np.asarray(fc_sides, dtype=str)

    def _ssa_decompose(
        self,
        signal: np.ndarray,
        window_len: int,
    ) -> dict:
        signal = np.asarray(signal, dtype=float)
        n = len(signal)

        window_len = min(window_len, n // 2)
        window_len = max(2, window_len)

        k = n - window_len + 1

        trajectory = np.column_stack(
            [signal[i:i + window_len] for i in range(k)]
        )

        u, s, vt = np.linalg.svd(trajectory, full_matrices=False)

        return {
            "u": u,
            "s": s,
            "vt": vt,
            "window_len": window_len,
            "n": n,
        }

    def _reconstruct_ssa_component(
        self,
        ssa: dict,
        component_idx: int,
    ) -> np.ndarray:
        component_idx = int(np.clip(component_idx, 0, len(ssa["s"]) - 1))

        elementary = (
            ssa["s"][component_idx]
            * np.outer(ssa["u"][:, component_idx], ssa["vt"][component_idx, :])
        )

        return self._diagonal_averaging(elementary)

    def _select_rc_by_frequency(
        self,
        ssa: dict,
        fs: float,
        band_hz: tuple[float, float],
        fallback_component: int = 1,
    ) -> np.ndarray:
        low, high = band_hz
        n_components = min(self.max_ssa_components, len(ssa["s"]))

        selected = []

        for component_idx in range(n_components):
            rc = self._reconstruct_ssa_component(ssa, component_idx)
            dominant_freq = self._dominant_frequency(rc, fs)

            if low <= dominant_freq <= high:
                selected.append(rc)

        if selected:
            return np.sum(np.vstack(selected), axis=0)

        return self._reconstruct_ssa_component(ssa, fallback_component)

    def _dominant_frequency(
        self,
        signal: np.ndarray,
        fs: float,
    ) -> float:
        signal = np.asarray(signal, dtype=float)
        signal = signal - np.mean(signal)

        freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)
        spectrum = np.abs(np.fft.rfft(signal))

        if len(freqs) <= 1:
            return 0.0

        spectrum[0] = 0.0
        return float(freqs[int(np.argmax(spectrum))])

    def _diagonal_averaging(
        self,
        matrix: np.ndarray,
    ) -> np.ndarray:
        l, k = matrix.shape
        n = l + k - 1
        series = np.zeros(n, dtype=float)

        for idx in range(n):
            row_start = max(0, idx - k + 1)
            row_end = min(l, idx + 1)

            values = [
                matrix[row, idx - row]
                for row in range(row_start, row_end)
            ]

            series[idx] = float(np.mean(values))

        return series

    def _bandpass_filter(
        self,
        data: np.ndarray,
        low: float,
        high: float,
        fs: float,
        order: int = 2,
    ) -> np.ndarray:
        nyq = 0.5 * fs
        b, a = butter(order, [low / nyq, high / nyq], btype="band")
        return filtfilt(b, a, data)

    def _lowpass_filter(
        self,
        data: np.ndarray,
        cut: float,
        fs: float,
        order: int = 2,
    ) -> np.ndarray:
        nyq = 0.5 * fs
        b, a = butter(order, cut / nyq, btype="low")
        return filtfilt(b, a, data)

    def _store_outputs(
        self,
        ic_indices: np.ndarray,
        fc_indices: np.ndarray,
        ic_sides: np.ndarray,
        fc_sides: np.ndarray,
    ) -> None:
        if len(ic_indices) > 0:
            order_ic = np.argsort(ic_indices)

            self.ic_list_ = pd.DataFrame(
                {"ic": ic_indices[order_ic]},
                index=pd.RangeIndex(len(order_ic), name="step_id"),
            )
            self.ic_side_ = pd.Series(
                ic_sides[order_ic],
                index=self.ic_list_.index,
                name="side",
            )
        else:
            self.ic_list_ = pd.DataFrame(columns=["ic"])
            self.ic_side_ = pd.Series(dtype=str)

        if len(fc_indices) > 0:
            order_fc = np.argsort(fc_indices)

            self.fc_list_ = pd.DataFrame(
                {"fc": fc_indices[order_fc]},
                index=pd.RangeIndex(len(order_fc), name="step_id"),
            )
            self.fc_side_ = pd.Series(
                fc_sides[order_fc],
                index=self.fc_list_.index,
                name="side",
            )
        else:
            self.fc_list_ = pd.DataFrame(columns=["fc"])
            self.fc_side_ = pd.Series(dtype=str)

    def _plot_acc_correction_debug(
        self,
        raw_xyz: np.ndarray,
        linear_xyz: np.ndarray,
        fs: float,
    ) -> None:
        t = np.arange(len(raw_xyz)) / fs

        fig, (ax_raw, ax_lin) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle("Head IMU acceleration: raw vs tilt-corrected linear", fontsize=14)

        ax_raw.plot(t, raw_xyz[:, 0], label="raw AP / x")
        ax_raw.plot(t, raw_xyz[:, 1], label="raw ML / y")
        ax_raw.plot(t, raw_xyz[:, 2], label="raw IS / z inverted")
        ax_raw.set_ylabel("Raw acceleration")
        ax_raw.grid(True, alpha=0.25)
        ax_raw.legend(loc="upper right")

        ax_lin.plot(t, linear_xyz[:, 0], label="linear AP / x")
        ax_lin.plot(t, linear_xyz[:, 1], label="linear ML / y")
        ax_lin.plot(t, linear_xyz[:, 2], label="linear IS / z")
        ax_lin.set_ylabel("Linear acceleration")
        ax_lin.set_xlabel("Time (s)")
        ax_lin.grid(True, alpha=0.25)
        ax_lin.legend(loc="upper right")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()

    def _plot_debug(
        self,
        t: np.ndarray,
        si_filt: np.ndarray,
        si_dom: np.ndarray,
        ml_filt: np.ndarray,
        ml_dom: np.ndarray,
        ic_idx: np.ndarray,
        ic_side: np.ndarray,
        fc_idx: np.ndarray,
        fc_side: np.ndarray,
    ) -> None:
        ic_idx = np.asarray(ic_idx, dtype=int)
        fc_idx = np.asarray(fc_idx, dtype=int)
        ic_side = np.asarray(ic_side, dtype=str)
        fc_side = np.asarray(fc_side, dtype=str)

        fig, (ax_si, ax_ml) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.suptitle("FawdenNew TP-EAR - Detection debug", fontsize=14)

        ax_si.plot(t, si_filt, color="blue", linewidth=1.2, label="SI filtered")
        ax_si.plot(t, si_dom, color="orange", linestyle="--", linewidth=1.2, label="SI dominant")

        if ic_idx.size > 0:
            mask_l = ic_side == "L"
            mask_r = ic_side == "R"

            if np.any(mask_l):
                ax_si.plot(t[ic_idx[mask_l]], si_filt[ic_idx[mask_l]],
                           marker="*", linestyle="None", color="green",
                           markersize=9, label="IC Left")

            if np.any(mask_r):
                ax_si.plot(t[ic_idx[mask_r]], si_filt[ic_idx[mask_r]],
                           marker="*", linestyle="None", color="red",
                           markersize=9, label="IC Right")

        if fc_idx.size > 0:
            mask_lf = fc_side == "L"
            mask_rf = fc_side == "R"

            if np.any(mask_lf):
                ax_si.plot(t[fc_idx[mask_lf]], si_filt[fc_idx[mask_lf]],
                           marker="^", linestyle="None", color="green",
                           markersize=8, label="FC Left")

            if np.any(mask_rf):
                ax_si.plot(t[fc_idx[mask_rf]], si_filt[fc_idx[mask_rf]],
                           marker="^", linestyle="None", color="red",
                           markersize=8, label="FC Right")

        ax_si.set_ylabel("Acc SI")
        ax_si.grid(True, alpha=0.25)
        ax_si.legend(loc="upper right")

        ax_ml.plot(t, ml_filt, color="blue", linewidth=1.2, label="ML filtered")
        ax_ml.plot(t, ml_dom, color="orange", linestyle="--", linewidth=1.2, label="ML dominant")

        if ic_idx.size > 0:
            if np.any(mask_l):
                ax_ml.plot(t[ic_idx[mask_l]], ml_filt[ic_idx[mask_l]],
                           marker="*", linestyle="None", color="green",
                           markersize=9)

            if np.any(mask_r):
                ax_ml.plot(t[ic_idx[mask_r]], ml_filt[ic_idx[mask_r]],
                           marker="*", linestyle="None", color="red",
                           markersize=9)

        if fc_idx.size > 0:
            if np.any(mask_lf):
                ax_ml.plot(t[fc_idx[mask_lf]], ml_filt[fc_idx[mask_lf]],
                           marker="^", linestyle="None", color="green",
                           markersize=8)

            if np.any(mask_rf):
                ax_ml.plot(t[fc_idx[mask_rf]], ml_filt[fc_idx[mask_rf]],
                           marker="^", linestyle="None", color="red",
                           markersize=8)

        ax_ml.set_ylabel("Acc ML")
        ax_ml.set_xlabel("Time (s)")
        ax_ml.grid(True, alpha=0.25)
        ax_ml.legend(loc="upper right")

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()