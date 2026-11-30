"""
Phase vocoder
"""

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

# --- Settings: edit these to change what the script does ---
INPUT_FILE = "The Lick.wav"   # audio file to read
OUTPUT_FILE = "output.wav"    # where the stretched audio is written
RATE = 1.5                    # > 1 speeds up, < 1 slows down; pitch unchanged
n_fft = 2048                  # frame length / FFT size in samples
hop = n_fft // 4              # how far apart frames start


def hann_window(n_fft):
    """Build a periodic Hann window that tapers each STFT frame to zero at its edges.

    Args:
        n_fft (int): Window length in samples, the same as the FFT frame length.

    Returns:
        np.ndarray: ``w[n] = 0.5 - 0.5 * cos(2 pi n / n_fft)``, shape ``(n_fft,)``. Dividing by
        ``n_fft`` (periodic) rather than ``n_fft - 1`` (symmetric) makes overlapping windows
        sum to a constant.
    """
    return .5 - .5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)


def plot_window(win):
    """Plot a window, save it to ``test.png`` and show it; not called by the main script.

    Args:
        win (np.ndarray): Window samples to plot, shape ``(n_fft,)``.
    """
    fig, ax = plt.subplots()
    ax.plot(np.arange(len(win)), win)
    ax.set(xlabel='n', ylabel='hann_window', title='Hann Window')
    ax.grid()
    fig.savefig("test.png")
    plt.show()


win = hann_window(n_fft)


def stft(x, nfft, hop, win):
    """Short-time Fourier transform: FFT of overlapping, windowed frames of the signal.

    Args:
        x (np.ndarray): Mono audio signal, shape ``(n_samples,)``.
        nfft (int): Frame length and FFT size in samples.
        hop (int): Samples between the starts of consecutive frames.
        win (np.ndarray): Analysis window applied to each frame, shape ``(nfft,)``.

    Returns:
        np.ndarray: Complex spectrogram, shape ``(nfft // 2 + 1, n_frames)``; rows are frequency
        bins and columns are frames. The signal is zero-padded by ``nfft // 2`` on each side so
        frame t is centred on sample ``t * hop``, as with librosa's ``center=True``.
    """
    x_padded = np.pad(x, nfft // 2)
    no_of_frames = 1 + (len(x_padded) - nfft) // hop
    x_stft = []
    for t in range(no_of_frames):
        frame = x_padded[t * hop:t * hop + nfft] * win
        x_stft.append(np.fft.rfft(frame))
    return np.array(x_stft).T  # shape (bins, frames)


def istft(D, nfft, hop, win, length):
    """Inverse STFT: inverse FFT of each frame, windowing and overlap-add.

    Args:
        D (np.ndarray): Complex spectrogram from :func:`stft`, shape ``(nfft // 2 + 1, n_frames)``.
        nfft (int): Frame length and FFT size used to make D.
        hop (int): Hop size used to make D.
        win (np.ndarray): Synthesis window, the same as the analysis window, shape ``(nfft,)``.
        length (int): Number of output samples; the result is trimmed or zero-padded to it.

    Returns:
        np.ndarray: Reconstructed signal, shape ``(length,)``, normalised by the summed squared
        window and with the ``nfft // 2`` centre padding removed.
    """
    n_frames = D.shape[1]
    total = nfft + hop * (n_frames - 1)
    y = np.zeros(total)
    win_sum = np.zeros(total)
    for t in range(n_frames):
        frame = np.fft.irfft(D[:, t], n=nfft) * win
        y[t * hop:t * hop + nfft] += frame
        win_sum[t * hop:t * hop + nfft] += win ** 2
    nonzero = win_sum > 1e-10
    y[nonzero] /= win_sum[nonzero]
    y = y[nfft // 2:]  # undo the centre padding
    if len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    return y[:length]


def phase_vocoder(D, rate, hop):
    """Time-stretch a spectrogram, keeping each bin's phase advance consistent so pitch is preserved.

    Args:
        D (np.ndarray): Complex spectrogram from :func:`stft`, shape ``(n_bins, n_frames)``.
        rate (float): Speed factor; ``rate > 1`` speeds up and ``rate < 1`` slows down.
        hop (int): Hop size used to make D; sets the expected phase advance per frame.

    Returns:
        np.ndarray: Complex stretched spectrogram, shape ``(n_bins, ceil(n_frames / rate))``.
        Magnitudes are interpolated linearly between neighbouring input frames, and phases are
        accumulated from each bin's measured instantaneous frequency.
    """
    n_bins, n_frames = D.shape
    time_steps = np.arange(0, n_frames, rate)
    # expected phase advance per hop for each bin: 2*pi*k*hop/nfft
    phi_advance = np.linspace(0, np.pi * hop, n_bins)

    D = np.pad(D, ((0, 0), (0, 2)))  # so t0 + 1 always exists
    out = np.zeros((n_bins, len(time_steps)), dtype=complex)
    phase_acc = np.angle(D[:, 0])

    for s, t in enumerate(time_steps):
        t0 = int(t)
        alpha = t - t0
        col0 = D[:, t0]
        col1 = D[:, t0 + 1]

        mag = (1 - alpha) * np.abs(col0) + alpha * np.abs(col1)
        out[:, s] = mag * np.exp(1j * phase_acc)

        dphase = np.angle(col1) - np.angle(col0) - phi_advance
        dphase = dphase - 2 * np.pi * np.round(dphase / (2 * np.pi))  # wrap to [-pi, pi]
        phase_acc += phi_advance + dphase

    return out


def time_stretch(x, rate):
    """Change the speed of a signal without changing its pitch (stft, phase vocoder, istft).

    Uses the module's ``n_fft``, ``hop`` and ``win``.

    Args:
        x (np.ndarray): Mono audio signal, shape ``(n_samples,)``.
        rate (float): Speed factor; ``rate > 1`` is faster and shorter, ``rate < 1`` slower and longer.

    Returns:
        np.ndarray: Time-stretched signal, shape ``(round(n_samples / rate),)``.
    """
    D = stft(x, n_fft, hop, win)
    D_stretched = phase_vocoder(D, rate, hop)
    length = int(round(len(x) / rate))
    return istft(D_stretched, n_fft, hop, win, length)


if __name__ == "__main__":
    # --- Read ---
    x, sr = sf.read(INPUT_FILE, dtype="float32")  # (n_samples,) or (n_samples, n_channels)
    if x.ndim > 1:
        x = x.mean(axis=1)  # mix to mono

    # --- Check: STFT -> ISTFT round trip ---
    x_rt = istft(stft(x, n_fft, hop, win), n_fft, hop, win, len(x))
    print("round-trip max error:", np.max(np.abs(x - x_rt)))

    # --- Process ---
    y = time_stretch(x, RATE)
    print(f"in: {len(x)/sr:.2f}s  out: {len(y)/sr:.2f}s")

    # --- Write ---
    y = y / max(1.0, np.max(np.abs(y)))  # avoid clipping
    sf.write(OUTPUT_FILE, y, sr)
