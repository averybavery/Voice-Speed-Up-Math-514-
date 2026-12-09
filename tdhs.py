#!/usr/bin/env python3
"""
tdhs.py - Time-Domain Harmonic Scaling (TDHS) time-scale modification.

Shortens or lengthens a recording while preserving its pitch, using
pitch-synchronous crossfades (after Malah, 1979).

Command line:
    python tdhs.py input.wav output.wav --stretch 0.75   # 25% shorter
    python tdhs.py input.wav output.wav --stretch 1.5    # 50% longer
    python tdhs.py input.wav output.wav --speed 2.0      # twice as fast
    python tdhs.py in.wav out.wav --stretch 0.75 --window triangle
    python tdhs.py in.wav out.wav --stretch 0.75 --plot wave.png --verbose

As a library:
    from tdhs import tdhs
    y = tdhs(x, fs, alpha=0.75)   # x: (n,) or (n, channels) float array
    y, info = tdhs(x, fs, 0.75, window="triangle", return_info=True)

alpha = output duration / input duration  (alpha < 1 shortens, > 1 lengthens)

Requires numpy and scipy. matplotlib is optional (only needed for --plot).
Uses the 'soundfile' package for I/O if it is
installed (supports FLAC, OGG, etc.), otherwise falls back to WAV via scipy.
"""

import argparse
import math
import sys
import time

import numpy as np
from scipy.signal import correlate


# ---------------------------------------------------------------------------
# Pitch / period estimation
# ---------------------------------------------------------------------------

def _ncc_over_lags(x, pos, win, lag_lo, lag_hi, direction):
    """Normalised cross-correlation between the window x[pos:pos+win] and
    copies of the signal shifted by tau samples, for tau in [lag_lo, lag_hi].

    direction = +1 compares with the signal tau samples AHEAD (used when
    compressing, since we blend toward a later period); direction = -1
    compares with the signal tau samples BEHIND (used when expanding).

    Returns (lags, ncc) where ncc values lie in [-1, 1].
    """
    a = x[pos:pos + win]
    if direction > 0:
        b = x[pos + lag_lo: pos + lag_hi + win]
        lags = np.arange(lag_lo, lag_hi + 1)
    else:
        b = x[pos - lag_hi: pos - lag_lo + win]
        lags = np.arange(lag_hi, lag_lo - 1, -1)

    # Raw correlation for every lag at once (FFT-based, so it's fast).
    c = correlate(b, a, mode="valid", method="fft")

    # Energy of each shifted window, via a running sum of squares.
    e = np.concatenate(([0.0], np.cumsum(b * b)))
    eb = e[win:] - e[:-win]
    ea = float(np.dot(a, a))

    ncc = c / np.sqrt(ea * eb + 1e-12)
    return lags, ncc


def _best_lag(x, pos, win, lag_lo, lag_hi, direction):
    """Lag with the highest waveform similarity, and that similarity."""
    lags, ncc = _ncc_over_lags(x, pos, win, lag_lo, lag_hi, direction)
    k = int(np.argmax(ncc))
    return int(lags[k]), float(ncc[k])


# ---------------------------------------------------------------------------
# Crossfade windows
# ---------------------------------------------------------------------------

WINDOWS = ("auto", "hann", "triangle", "equalpower")


def _crossfade_weights(F, voiced, window="auto"):
    """Fade-out weight wa (1 -> 0) and fade-in weight wb (0 -> 1).

    window:
      "hann"       raised-cosine, wa + wb = 1 (amplitude-preserving when the
                   two segments are in phase).
      "triangle"   linear ramp, wa + wb = 1.
      "equalpower" cos/sin, wa^2 + wb^2 = 1 (no -3 dB dip on noise).
      "auto"       Hann for voiced (correlated) segments, equal-power for
                   unvoiced ones.
    """
    if window == "auto":
        window = "hann" if voiced else "equalpower"
    t = (np.arange(F) + 0.5) / F
    if window == "hann":
        wa = 0.5 * (1.0 + np.cos(np.pi * t))
        wb = 1.0 - wa
    elif window == "triangle":
        wa = 1.0 - t
        wb = t
    elif window == "equalpower":
        wa = np.cos(0.5 * np.pi * t)
        wb = np.sin(0.5 * np.pi * t)
    else:
        raise ValueError(f"unknown window {window!r}; choose from {WINDOWS}")
    return wa[:, None], wb[:, None]


def _mismatch(a, b):
    """Normalised RMS difference between two segments: 0 = identical,
    ~1 = uncorrelated, up to 2 = opposite sign."""
    num = float(np.sum((a - b) ** 2))
    den = float(np.sum(a * a) + np.sum(b * b)) + 1e-12
    return math.sqrt(num / den)


def _energy_error(a, b, xf):
    """Relative error between the blended RMS and the RMS expected from the
    two inputs. Exposes the mid-fade dip/bump of a window that doesn't match
    the signal (e.g. amplitude-preserving fades on uncorrelated noise)."""
    expected = math.sqrt((np.sum(a * a) + np.sum(b * b)) / (2.0 * a.size))
    actual = math.sqrt(np.sum(xf * xf) / xf.size)
    return abs(actual - expected) / (expected + 1e-12)


def _d2_energy(z):
    """Sum of squared second differences along time (all channels)."""
    if len(z) < 3:
        return 0.0, 0
    d = z[2:] - 2.0 * z[1:-1] + z[:-2]
    return float(np.sum(d * d)), d.size


def _rough_ref(a, b):
    """Mean squared 2nd difference expected from the two input segments."""
    ea, na = _d2_energy(a)
    eb, nb = _d2_energy(b)
    return (ea + eb) / max(na + nb, 1)


def _rough_excess(y, start, F, ref, ctx=2):
    """Excess high-frequency roughness of the output across a crossfade,
    measured with `ctx` samples of context on either side so slope kinks at
    the fade edges (e.g. triangle window) are included. 0 = no extra
    roughness relative to the inputs; 0.5 = 50% rougher."""
    seg = y[max(0, start - ctx): start + F + ctx]
    e, n = _d2_energy(seg)
    if n == 0 or ref < 1e-18:
        return 0.0
    return max(0.0, math.sqrt((e / n) / ref) - 1.0)


# ---------------------------------------------------------------------------
# Main algorithm
# ---------------------------------------------------------------------------

def tdhs(x, fs, alpha, fmin=60.0, fmax=400.0, voiced_threshold=0.5,
         window="auto", return_info=False):
    """Time-scale a signal by factor alpha while preserving pitch.

    Parameters
    ----------
    x : array, shape (n,) or (n, channels)
        Input audio (float, roughly in [-1, 1]).
    fs : int
        Sample rate in Hz.
    alpha : float
        Output duration / input duration. 0.25 <= alpha <= 4.
    fmin, fmax : float
        Pitch search range in Hz. 60-400 suits most speech; for a deep male
        voice try fmin=50, for children or singing try fmax=600-1000.
    voiced_threshold : float
        Normalised-correlation level above which a segment is treated as
        voiced (periodic). Below it, equal-power crossfades are used
        (only relevant when window="auto").
    window : {"auto", "hann", "triangle", "equalpower"}
        Crossfade shape; see _crossfade_weights.
    return_info : bool
        If True, also return a dict of per-iteration diagnostics.

    Returns
    -------
    y : array, same number of channels as x, length round(alpha * n).
    info : dict (only if return_info). Keys: error, dt, D, r, L, out_pos
        (one entry per block, numpy arrays) and runtime (total seconds).
        error = alignment mismatch (window-independent); err_energy and
        err_rough depend on the window (see _energy_error, _rough_excess).
    """
    if not 0.25 <= alpha <= 4.0:
        raise ValueError("alpha must be between 0.25 and 4")

    x = np.asarray(x, dtype=np.float64)
    was_1d = x.ndim == 1
    if was_1d:
        x = x[:, None]
    n, nch = x.shape
    target_len = int(round(alpha * n))
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}; choose from {WINDOWS}")
    t_start = time.perf_counter()
    log = {k: [] for k in ("error", "err_energy", "err_rough", "dt", "D",
                           "r", "L", "out_pos")}
    fades, refs = [], []  # for the post-hoc roughness measurement

    def _finish(y):
        y = y[:, 0] if was_1d else y
        if not return_info:
            return y
        info = {k: np.asarray(v) for k, v in log.items()}
        info["runtime"] = time.perf_counter() - t_start
        return y, info

    if abs(alpha - 1.0) < 1e-3:
        return _finish(x.copy())

    lag_min = max(2, int(fs / fmax))
    lag_max = int(math.ceil(fs / fmin))
    win = lag_max  # analysis window: one longest expected period

    # For strong compression (alpha < 0.5) skip several periods per block,
    # so each crossfade still spans at least about one period.
    m = 1
    if alpha < 1.0:
        m = max(1, math.ceil((1.0 - alpha) / alpha - 1e-9))
    d_max = m * lag_max + lag_max // 2 + 1

    # Pad: in front so we can look backwards, behind so we never run off
    # the end. Nominal block length grows as alpha approaches 1.
    nominal_max = alpha * d_max / abs(1.0 - alpha)
    front = d_max + win
    back = int(2 * nominal_max) + 4 * d_max + win + 1
    xp = np.vstack([np.zeros((front, nch)), x, np.zeros((back, nch))])
    mono = xp.mean(axis=1)  # pitch analysis on a mono mix keeps channels in sync

    ip = front          # read position in padded input
    op = 0              # samples written so far
    end = front + n
    pieces = []

    while ip < end:
        t_iter = time.perf_counter()
        if alpha < 1.0:
            # ---- Compression: blend x(ip + t) into x(ip + D + t) --------
            D, r = _best_lag(mono, ip, win, lag_min, lag_max, +1)
            if m > 1:
                lo = max(lag_min, m * D - D // 3)
                hi = m * D + D // 3
                D, r = _best_lag(mono, ip, win, lo, hi, +1)
            nominal = alpha * D / (1.0 - alpha)
            # Block length that keeps output on track: op + L = alpha*(input used)
            L = (alpha * (ip - front + D) - op) / (1.0 - alpha)
        else:
            # ---- Expansion: blend x(ip + t) into x(ip - D + t) ----------
            D, r = _best_lag(mono, ip, win, lag_min, lag_max, -1)
            nominal = alpha * D / (alpha - 1.0)
            L = (op - alpha * (ip - front - D)) / (alpha - 1.0)

        # Self-correcting length, but kept near nominal so rounding drift
        # is absorbed gradually rather than with one odd block.
        L = int(round(np.clip(L, 0.5 * nominal, 2.0 * nominal)))
        if alpha > 1.0:
            L = max(L, D + max(1, D // 8))  # input must always move forward
        L = max(L, 1)

        # Crossfade over at most two periods (where the pitch estimate is
        # valid), then copy straight through for the rest of the block.
        F = min(L, 2 * D)
        C = L - F

        wa, wb = _crossfade_weights(F, voiced=(r >= voiced_threshold),
                                    window=window)
        seg_a = xp[ip: ip + F]
        if alpha < 1.0:
            seg_b = xp[ip + D: ip + D + F]
            ip_next = ip + D + F
        else:
            seg_b = xp[ip - D: ip - D + F]
            ip_next = ip - D + F
        xf = wa * seg_a + wb * seg_b

        pieces.append(xf)
        if C > 0:
            pieces.append(xp[ip_next: ip_next + C])
        log["error"].append(_mismatch(seg_a, seg_b))
        log["err_energy"].append(_energy_error(seg_a, seg_b, xf))
        fades.append(F)
        refs.append(_rough_ref(seg_a, seg_b))
        log["D"].append(D)
        log["r"].append(r)
        log["L"].append(L)
        log["out_pos"].append(op)
        ip = ip_next + C
        op += L
        log["dt"].append(time.perf_counter() - t_iter)

    y = np.concatenate(pieces, axis=0)
    # Roughness needs the neighbouring output samples, so measure it now
    # that the full output exists. Fade i starts at the sum of earlier lengths.
    start = 0
    for F_i, ref_i, L_i in zip(fades, refs, log["L"]):
        log["err_rough"].append(_rough_excess(y, start, F_i, ref_i))
        start += L_i
    if len(y) < target_len:
        y = np.vstack([y, np.zeros((target_len - len(y), nch))])
    return _finish(y[:target_len])


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def read_audio(path):
    try:
        import soundfile as sf
        x, fs = sf.read(path, dtype="float64", always_2d=False)
        return x, fs
    except ImportError:
        pass
    from scipy.io import wavfile
    fs, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        if info.min == 0:  # unsigned 8-bit WAV
            x = (x.astype(np.float64) - 128.0) / 128.0
        else:
            x = x.astype(np.float64) / max(abs(info.min), info.max)
    else:
        x = x.astype(np.float64)
    return x, fs


def write_audio(path, y, fs):
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        print(f"note: peak {peak:.2f} exceeds full scale; normalising.",
              file=sys.stderr)
        y = y / peak
    try:
        import soundfile as sf
        sf.write(path, y, fs, subtype="PCM_16")
        return
    except ImportError:
        pass
    from scipy.io import wavfile
    wavfile.write(path, fs, np.int16(np.round(np.clip(y, -1, 1) * 32767)))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _envelope(sig, max_points=4000):
    """Min/max envelope so long signals plot quickly. Returns (idx, lo, hi)."""
    n = len(sig)
    if n <= max_points:
        idx = np.arange(n)
        return idx, sig, sig
    k = int(math.ceil(n / max_points))
    m = n // k
    blocks = sig[: m * k].reshape(m, k)
    return (np.arange(m) * k + k // 2, blocks.min(axis=1), blocks.max(axis=1))


def plot_results(path, x, y, fs, info, window):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xm = x if x.ndim == 1 else x.mean(axis=1)
    ym = y if y.ndim == 1 else y.mean(axis=1)

    fig, ax = plt.subplots(4, 1, figsize=(11, 10))
    for a, sig, title in ((ax[0], xm, "Input"), (ax[1], ym, "Output")):
        idx, lo, hi = _envelope(sig)
        a.fill_between(idx / fs, lo, hi, linewidth=0.5)
        a.set_title(f"{title} waveform ({len(sig) / fs:.2f} s)")
        a.set_ylabel("amplitude")
        a.set_xlim(0, len(sig) / fs)
    t_blocks = info["out_pos"] / fs
    ax[2].plot(t_blocks, info["error"], linewidth=0.8)
    ax[2].set_title(f"Alignment mismatch per block "
                    f"(mean={info['error'].mean():.3f}; window-independent)")
    ax[2].set_ylabel("norm. RMS error")
    ax[3].plot(t_blocks, info["err_energy"], linewidth=0.8,
               label=f"energy (mean={info['err_energy'].mean():.3f})")
    ax[3].plot(t_blocks, info["err_rough"], linewidth=0.8,
               label=f"roughness (mean={info['err_rough'].mean():.3f})")
    ax[3].set_title(f"Blend error per block (window={window})")
    ax[3].set_xlabel("output time (s)")
    ax[3].set_ylabel("relative error")
    ax[3].legend(loc="upper right", fontsize=8)
    for a in ax[2:]:
        a.set_xlim(0, len(ym) / fs)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Change the duration of a recording without changing "
                    "its pitch, using Time-Domain Harmonic Scaling.")
    p.add_argument("input")
    p.add_argument("output")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--stretch", type=float,
                   help="output duration / input duration "
                        "(0.5 = half as long, 2 = twice as long)")
    g.add_argument("--speed", type=float,
                   help="playback speed (2 = twice as fast, 0.5 = half speed)")
    p.add_argument("--fmin", type=float, default=60.0,
                   help="lowest expected pitch in Hz (default 60)")
    p.add_argument("--fmax", type=float, default=400.0,
                   help="highest expected pitch in Hz (default 400)")
    p.add_argument("--window", choices=WINDOWS, default="auto",
                   help="crossfade shape (default auto: Hann when voiced, "
                        "equal-power when unvoiced)")
    p.add_argument("--plot", metavar="FILE",
                   help="save a PNG of input/output waveforms and "
                        "per-block error")
    p.add_argument("--verbose", action="store_true",
                   help="print time and error for every block")
    args = p.parse_args()

    alpha = args.stretch if args.stretch is not None else 1.0 / args.speed
    x, fs = read_audio(args.input)
    y, info = tdhs(x, fs, alpha, fmin=args.fmin, fmax=args.fmax,
                   window=args.window, return_info=True)
    write_audio(args.output, y, fs)
    print(f"{args.input}: {len(x) / fs:.2f}s -> {args.output}: "
          f"{len(y) / fs:.2f}s (x{alpha:.3f})")

    nb = len(info["error"])
    if args.verbose:
        for i in range(nb):
            print(f"  block {i:5d}  D={info['D'][i]:4d}  r={info['r'][i]:.3f}  "
                  f"err={info['error'][i]:.4f}  "
                  f"en={info['err_energy'][i]:.4f}  "
                  f"rough={info['err_rough'][i]:.4f}  "
                  f"dt={info['dt'][i] * 1e3:.3f} ms")
    if nb:
        print(f"window={args.window}  blocks={nb}  "
              f"runtime={info['runtime']:.3f}s  "
              f"mean/block={info['dt'].mean() * 1e3:.3f} ms")
        for name, key in (("mismatch", "error"), ("energy  ", "err_energy"),
                          ("rough   ", "err_rough")):
            e = info[key]
            print(f"{name}: mean={e.mean():.4f}  "
                  f"rms={math.sqrt(np.mean(e ** 2)):.4f}  max={e.max():.4f}")
    else:
        print(f"runtime={info['runtime']:.3f}s (no blocks processed)")
    if args.plot:
        if nb:
            plot_results(args.plot, x, y, fs, info, args.window)
            print(f"plot saved to {args.plot}")
        else:
            print("nothing to plot (alpha ~ 1)", file=sys.stderr)


if __name__ == "__main__":
    main()
