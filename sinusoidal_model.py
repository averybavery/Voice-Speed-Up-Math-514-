"""
Sinusoidal spectral modeling (McAulay & Quatieri 1986) for time stretching.

Analysis: STFT, then pick the spectral peaks of each frame and refine each peak's
frequency, amplitude and phase. Tracking: connect peaks in neighbouring frames into
sinusoidal tracks (births, continuations, deaths). Synthesis: a bank of oscillators,
one per track, with linear amplitude and cubic phase interpolation between frames.
Time stretching changes the synthesis hop while keeping every track's frequency.
"""

import numpy as np
import soundfile as sf

from phase_vocoder import hann_window, stft

# --- Settings: edit these to change what the script does ---
INPUT_FILE = "The Lick.wav"      # audio file to read
OUTPUT_FILE = "output_sms.wav"   # where the stretched audio is written
RATE = 1.5                       # > 1 speeds up, < 1 slows down; pitch unchanged
n_fft = 2048                     # frame length / FFT size in samples
hop = n_fft // 4                 # analysis hop in samples
MAX_PEAKS = 80                   # most sinusoids kept per frame (strongest first)
THRESHOLD_DB = -70.0             # ignore peaks with amplitude below this (dB re 1.0)
MAX_JUMP_HZ = 60.0               # largest frequency change allowed to continue a track

win = hann_window(n_fft)


def find_peaks(X, nfft, max_peaks, threshold_db):
    """Find the sinusoidal peaks of one STFT frame, refined by parabolic interpolation.

    Args:
        X (np.ndarray): One complex STFT column from :func:`stft`, shape ``(nfft // 2 + 1,)``.
        nfft (int): Frame length and FFT size used to make X.
        max_peaks (int): Most peaks to keep; the strongest are kept.
        threshold_db (float): Peaks with an estimated sinusoid amplitude below this many dB
            (relative to an amplitude of 1.0) are dropped.

    Returns:
        tuple: ``(freq, amp, phase)``, each of shape ``(n_peaks,)`` and sorted by frequency.
        ``freq`` is in radians per sample, ``amp`` is the sinusoid's amplitude and ``phase``
        is its phase at the centre of the frame.
    """
    mag_db = 20 * np.log10(np.abs(X) + 1e-12)
    a, b, c = mag_db[:-2], mag_db[1:-1], mag_db[2:]
    k = np.nonzero((b > a) & (b >= c))[0] + 1          # local maxima, bins 1..N/2-1
    a, b, c = mag_db[k - 1], mag_db[k], mag_db[k + 1]
    # parabola through the three dB values gives the true peak position and height
    p = 0.5 * (a - c) / (a - 2 * b + c)
    # a sinusoid of amplitude A that is p bins from bin k gives |X[k]| = (A/2) |W(p)|, with
    # the Hann window's transform |W(p)| = (N/2) sinc(p) / (1 - p^2); invert for A
    amp = 2 * np.abs(X[k]) / (nfft / 2 * np.sinc(p) / (1 - p**2))
    keep = amp >= 10 ** (threshold_db / 20)
    k, p, amp = k[keep], p[keep], amp[keep]
    strongest = np.argsort(amp)[::-1][:max_peaks]
    k, p, amp = k[strongest], p[strongest], amp[strongest]
    order = np.argsort(k + p)
    k, p, amp = k[order], p[order], amp[order]
    freq = 2 * np.pi * (k + p) / nfft
    # the frame's phase reference is its first sample; adding pi*k moves it to the centre
    phase = np.angle(X[k]) + np.pi * k
    return freq, amp, phase


def match_peaks(f_prev, f_cur, max_jump):
    """Connect peaks of one frame to peaks of the next, nearest frequencies first.

    Args:
        f_prev (np.ndarray): Peak frequencies of the earlier frame (rad/sample), shape ``(P,)``.
        f_cur (np.ndarray): Peak frequencies of the later frame (rad/sample), shape ``(Q,)``.
        max_jump (float): Largest frequency difference (rad/sample) that may be connected.

    Returns:
        np.ndarray: For each earlier peak, the index of the later peak it continues into, or
        -1 if its track dies, shape ``(P,)``. Later peaks no earlier peak points to are births.
    """
    link = np.full(len(f_prev), -1)
    if len(f_prev) == 0 or len(f_cur) == 0:
        return link
    dist = np.abs(f_prev[:, None] - f_cur[None, :])
    used = np.zeros(len(f_cur), bool)
    for flat in np.argsort(dist, axis=None):
        i, j = divmod(flat, len(f_cur))
        if dist[i, j] > max_jump:
            break
        if link[i] < 0 and not used[j]:
            link[i], used[j] = j, True
    return link


def synthesize_segments(A0, A1, w0, w1, th0, th1, L):
    """Run the oscillator bank for one frame-to-frame segment and sum the sinusoids.

    Amplitude goes linearly from ``A0`` to ``A1``. Phase is the McAulay-Quatieri cubic
    ``th(m) = th0 + w0 m + alpha m^2 + beta m^3``, chosen so that phase and frequency match
    ``(th0, w0)`` at ``m = 0`` and ``(th1 + 2 pi M, w1)`` at ``m = L``, with the integer M
    picked to make the phase track as smooth as possible.

    Args:
        A0 (np.ndarray): Start amplitudes, shape ``(P,)``.
        A1 (np.ndarray): End amplitudes, shape ``(P,)``.
        w0 (np.ndarray): Start frequencies (rad/sample), shape ``(P,)``.
        w1 (np.ndarray): End frequencies (rad/sample), shape ``(P,)``.
        th0 (np.ndarray): Start phases (rad), shape ``(P,)``.
        th1 (np.ndarray): End phases (rad), known only modulo 2 pi, shape ``(P,)``.
        L (int): Segment length in output samples.

    Returns:
        np.ndarray: Sum of all P sinusoids over the segment, shape ``(L,)``.
    """
    M = np.round(((th0 + w0 * L - th1) + (w1 - w0) * L / 2) / (2 * np.pi))
    e = th1 + 2 * np.pi * M - th0 - w0 * L
    alpha = 3 / L**2 * e - (w1 - w0) / L
    beta = -2 / L**3 * e + (w1 - w0) / L**2
    m = np.arange(L)[None, :]
    theta = th0[:, None] + w0[:, None] * m + alpha[:, None] * m**2 + beta[:, None] * m**3
    amp = A0[:, None] + (A1 - A0)[:, None] * m / L
    return np.sum(amp * np.cos(theta), axis=0)


def sinusoidal_stretch(x, rate, nfft=n_fft, hop=hop, max_peaks=MAX_PEAKS,
                       threshold_db=THRESHOLD_DB, max_jump_hz=MAX_JUMP_HZ, sr=44100):
    """Analyse a signal as sinusoidal tracks and resynthesise it at a new speed, same pitch.

    With ``rate == 1`` every track's phase is matched to the measured phase at every frame
    (McAulay-Quatieri reconstruction). With ``rate != 1`` frames are placed ``hop / rate``
    samples apart and each continuing track's phase is carried forward by integrating its
    frequency, because the measured phases belong to the original timing.

    Args:
        x (np.ndarray): Mono audio signal, shape ``(n_samples,)``.
        rate (float): Speed factor; ``rate > 1`` is faster and shorter, ``rate < 1`` slower and longer.
        nfft (int): Frame length and FFT size in samples.
        hop (int): Analysis hop in samples.
        max_peaks (int): Most sinusoids per frame.
        threshold_db (float): Amplitude floor for peaks, in dB relative to 1.0.
        max_jump_hz (float): Largest frequency change (Hz) that continues a track.
        sr (int): Sample rate, used only to convert ``max_jump_hz``.

    Returns:
        np.ndarray: Resynthesised signal, shape ``(round(n_samples / rate),)``.
    """
    D = stft(x, nfft, hop, hann_window(nfft))
    n_frames = D.shape[1]
    max_jump = 2 * np.pi * max_jump_hz / sr
    pos = np.round(np.arange(n_frames) * hop / rate).astype(int)  # output centre of frame t
    length = int(round(len(x) / rate))
    y = np.zeros(pos[-1] + 1)

    f0, a0, ph0 = find_peaks(D[:, 0], nfft, max_peaks, threshold_db)
    th0 = ph0  # synthesis phase of each current peak
    for t in range(n_frames - 1):
        L = pos[t + 1] - pos[t]
        f1, a1, ph1 = find_peaks(D[:, t + 1], nfft, max_peaks, threshold_db)
        link = match_peaks(f0, f1, max_jump)
        alive = link >= 0
        j = link[alive]

        # synthesis phase at the next frame: measured (rate 1) or integrated frequency (stretch)
        th1 = ph1.copy()
        if rate != 1:
            th1[j] = th0[alive] + (f0[alive] + f1[j]) / 2 * L

        born = np.ones(len(f1), bool)
        born[j] = False
        dead = ~alive
        # continuations, deaths (fade out at constant frequency), births (fade in)
        A0 = np.concatenate((a0[alive], a0[dead], np.zeros(born.sum())))
        A1 = np.concatenate((a1[j], np.zeros(dead.sum()), a1[born]))
        W0 = np.concatenate((f0[alive], f0[dead], f1[born]))
        W1 = np.concatenate((f1[j], f0[dead], f1[born]))
        T0 = np.concatenate((th0[alive], th0[dead], th1[born] - f1[born] * L))
        T1 = np.concatenate((th1[j], th0[dead] + f0[dead] * L, th1[born]))
        if len(A0):
            y[pos[t]:pos[t + 1]] += synthesize_segments(A0, A1, W0, W1, T0, T1, L)

        f0, a0, th0 = f1, a1, th1
    if len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    return y[:length]


if __name__ == "__main__":
    # --- Read ---
    x, sr = sf.read(INPUT_FILE, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)  # mix to mono

    # --- Check: reconstruction at the original speed ---
    x_rec = sinusoidal_stretch(x, 1.0, sr=sr)
    snr = 10 * np.log10(np.sum(x**2) / np.sum((x - x_rec) ** 2))
    print(f"reconstruction SNR at rate 1: {snr:.1f} dB")

    # --- Process ---
    y = sinusoidal_stretch(x, RATE, sr=sr)
    print(f"in: {len(x)/sr:.2f}s  out: {len(y)/sr:.2f}s")

    # --- Write ---
    y = y / max(1.0, np.max(np.abs(y)))  # avoid clipping
    sf.write(OUTPUT_FILE, y, sr)
