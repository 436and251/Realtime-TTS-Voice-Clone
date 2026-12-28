"""One-time high-pass and adaptive spectral suppression for mono voice prompts."""

import numpy as np
from scipy import ndimage, signal


def quiet_windows(samples, rate):
    """Estimate noise in sustained pauses, leaving half an STFT frame at both edges."""
    size = rate // 100
    frames = samples[:len(samples) // size * size].reshape(-1, size)
    power = np.mean(frames ** 2, axis=1)
    threshold = min(10 ** (-42 / 10), np.percentile(power, 90) * 0.01)
    quiet = power < threshold
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    return [((start + 3) / 100, (end - 3) / 100)
            for start, end in edges.reshape(-1, 2) if end - start >= 12]


def noise_floor(power, times, windows, duration):
    profiles = []
    centers = []
    previous_end = 0
    for start, end in windows:
        if not previous_end <= start < end <= duration:
            raise ValueError("噪声区间必须按时间顺序排列，不重叠且在参考音频内")
        left = np.searchsorted(times, start)
        right = np.searchsorted(times, end, side="right")
        if right - left < 2:
            raise ValueError("噪声区间过短，请选择至少 10 毫秒")
        profiles.append(np.median(power[:, left:right], axis=1))
        centers.append((start + end) / 2)
        previous_end = end

    # Limit the influence of a breath or quiet syllable inside a pause.
    typical = np.median(profiles, axis=0)
    profiles = np.minimum(profiles, typical * 8 + 1e-12)
    floor = np.array([np.interp(times, centers, row) for row in profiles.T])
    return .6 * floor + .4 * ndimage.gaussian_filter1d(floor, 1.2, axis=0)


def suppress_noise(samples, rate, windows):
    # 60 ms analysis windows, 5 ms hop. The approved D preset retains a
    # minimum gain of 0.09 and smooths changes in both frequency and time.
    _, times, spectrum = signal.stft(samples, rate, nperseg=960, noverlap=880)
    power = np.abs(spectrum) ** 2
    floor = noise_floor(power, times, windows, len(samples) / rate)
    ratio = ndimage.gaussian_filter1d(power, 1.2, axis=1) / (floor + 1e-16)
    gain = .09 + .91 * ratio ** 1.5 / (ratio ** 1.5 + 12 ** 1.5)
    gain = ndimage.gaussian_filter(gain, (.8, 1.7))
    _, output = signal.istft(spectrum * gain, rate, nperseg=960, noverlap=880)
    return output[:len(samples)]


def denoise_prompt(samples, rate, windows=None):
    samples = np.asarray(samples, dtype=np.float64)
    if rate != 16000 or samples.ndim != 1 or len(samples) < 960:
        raise ValueError("参考降噪需要至少 60 毫秒的 16 kHz 单声道音频")
    if not np.isfinite(samples).all():
        raise ValueError("参考音频包含无效采样值")

    highpass = signal.butter(4, 70, fs=rate, btype="highpass", output="sos")
    clean = signal.sosfiltfilt(highpass, samples)
    if windows is None:
        windows = quiet_windows(clean, rate)
    # With no reliable noise sample, avoid suppressing continuous speech.
    if windows:
        clean = suppress_noise(clean, rate, windows)

    peak = np.max(np.abs(clean))
    if not np.isfinite(peak) or peak < 1 / 32768:
        raise ValueError("降噪后没有有效音频，请更换参考片段")
    if peak >= 1:
        clean *= (32767 / 32768) / peak
    return clean
