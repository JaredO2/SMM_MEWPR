"""Generated-only terminal decay cutoff; absolute RMS dBFS, never a noise gate."""
import math
import numpy as np

THRESHOLD_DBFS = -55.0
WINDOW_MS = 50
FADE_MS = 10


## @brief End of last non-overlapping window at/above threshold, max channel RMS. Windows start at protected boundary. Scan all windows including final partial.
# @param x Input value or array.
# @param rate Sample rate or rate parameter.
# @param threshold_dbfs Threshold dbfs.
# @param start Starting index or time.
# @return Result of envelope endpoint.
def envelope_endpoint(x, rate, threshold_dbfs=THRESHOLD_DBFS, start=0):
    """End of last non-overlapping window at/above threshold, max channel RMS.
    Windows start at protected boundary. Scan all windows including final partial.
    """
    hop = max(1, round(rate * WINDOW_MS / 1000))
    threshold = 10 ** (threshold_dbfs / 20)
    end = start
    for a in range(start, len(x), hop):
        b = min(len(x), a + hop)
        power = np.mean(x[a:b] ** 2, axis=0)
        if float(np.max(power)) >= threshold ** 2:
            end = b
    return end


## @brief Handle trim terminal.
# @param x Input value or array.
# @param rate Sample rate or rate parameter.
# @param protected_frames Protected frames.
# @return Tuple containing the resulting values.
def trim_terminal(x, rate, protected_frames):
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all() or rate <= 0 or not 0 <= protected_frames <= len(x):
        raise ValueError('Invalid terminal-tail clock or PCM')
    original = len(x)
    last = envelope_endpoint(x, rate, start=protected_frames)


    end = min(original, last + max(1, round(rate * FADE_MS / 1000)))
    y = x[:end].copy()
    fade = 0
    if last < original and end > last:
        fade = end - last
        y[last:end] *= np.linspace(1, 0, fade)[:, None] if fade > 1 else 0.
    return y, dict(threshold_dbfs=THRESHOLD_DBFS, window_ms=WINDOW_MS,
                   metric='maximum per-channel RMS', protected_frames=protected_frames,
                   input_frames=original, last_retained_window_end=last,
                   output_frames=end, removed_frames=original-end, safety_fade_frames=fade,
                   threshold_reached=last<original, sample_rate=rate)
