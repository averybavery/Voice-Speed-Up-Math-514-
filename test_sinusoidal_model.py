"""
Tests for sinusoidal_model.py. Run with ``python test_sinusoidal_model.py`` (or pytest).
"""

import numpy as np

from sinusoidal_model import find_peaks, sinusoidal_stretch, n_fft, hop
from phase_vocoder import hann_window

SR = 44100


def tone(freq, seconds, amp=0.5, phase=0.0):
    """Make a pure sine wave.

    Args:
        freq (float): Frequency in Hz.
        seconds (float): Duration in seconds.
        amp (float): Amplitude.
        phase (float): Phase at sample 0, in radians.

    Returns:
        np.ndarray: The tone, shape ``(round(seconds * SR),)``.
    """
    n = np.arange(int(round(seconds * SR)))
    return amp * np.cos(2 * np.pi * freq * n / SR + phase)


def snr_db(ref, est, trim):
    """Signal-to-noise ratio of an estimate, ignoring ``trim`` samples at each end.

    Args:
        ref (np.ndarray): Reference signal.
        est (np.ndarray): Estimate, same length as ref.
        trim (int): Samples to ignore at each end.

    Returns:
        float: ``10 log10(sum ref^2 / sum (ref - est)^2)`` in dB.
    """
    r, e = ref[trim:-trim], est[trim:-trim]
    return 10 * np.log10(np.sum(r**2) / np.sum((r - e) ** 2))


def dominant_freq(y):
    """Frequency (Hz) of the strongest component, from a zero-padded windowed FFT.

    Args:
        y (np.ndarray): Signal.

    Returns:
        float: Frequency of the largest FFT bin in Hz.
    """
    nfft = 1 << 20
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), nfft))
    return np.argmax(spec) * SR / nfft


def test_peak_estimates():
    """An off-bin tone's frequency, amplitude and centre phase are recovered from one frame."""
    f, A, phi_c = 441.0, 0.3, 1.0
    n = np.arange(n_fft) - n_fft // 2  # time measured from the frame centre
    frame = A * np.cos(2 * np.pi * f * n / SR + phi_c)
    X = np.fft.rfft(frame * hann_window(n_fft))
    freq, amp, phase = find_peaks(X, n_fft, 10, -60)
    i = np.argmax(amp)
    f_est = freq[i] * SR / (2 * np.pi)
    dphi = np.angle(np.exp(1j * (phase[i] - phi_c)))
    print(f"  freq {f_est:.3f} Hz, amp {amp[i]:.4f}, phase error {dphi:+.4f} rad")
    assert abs(f_est - f) < 0.5
    assert abs(amp[i] - A) / A < 0.02
    assert abs(dphi) < 0.05


def test_reconstruct_sine():
    """At rate 1 a pure tone is rebuilt almost exactly."""
    x = tone(441.0, 1.0)
    y = sinusoidal_stretch(x, 1.0, sr=SR)
    s = snr_db(x, y, n_fft)
    print(f"  SNR {s:.1f} dB")
    assert len(y) == len(x)
    assert s > 30


def test_reconstruct_chord_with_vibrato():
    """At rate 1 two tones, one with vibrato, are rebuilt well."""
    n = np.arange(SR)
    vib = 330 + 6 * np.sin(2 * np.pi * 5 * n / SR)
    x = 0.4 * np.cos(2 * np.pi * np.cumsum(vib) / SR) + tone(523.25, 1.0, amp=0.3)
    y = sinusoidal_stretch(x, 1.0, sr=SR)
    s = snr_db(x, y, n_fft)
    print(f"  SNR {s:.1f} dB")
    assert s > 20


def test_stretch_keeps_pitch_and_level():
    """Speeding up and slowing down change the length but not the pitch or loudness."""
    x = tone(441.0, 2.0)
    for rate in (1.5, 0.75):
        y = sinusoidal_stretch(x, rate, sr=SR)
        f = dominant_freq(y[n_fft:-n_fft])
        rms = np.sqrt(np.mean(y[n_fft:-n_fft] ** 2)) / np.sqrt(np.mean(x**2))
        print(f"  rate {rate}: {len(x)} -> {len(y)} samples, {f:.2f} Hz, RMS ratio {rms:.3f}")
        assert len(y) == round(len(x) / rate)
        assert abs(f - 441.0) < 1.0
        assert abs(rms - 1) < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
            print("  passed")
