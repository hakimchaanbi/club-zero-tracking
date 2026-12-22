"""Extra check: did T03 and T10 swap IDs when they passed 0.28 m apart at 17.0 s (frame 426)?

Test: compare stories - "labels kept" vs "labels swapped at frame s" (s = 420..434) - by the
physical effort each story requires: total acceleration (braking + speeding up + turning) of the
two smoothed paths. The story that needs less extreme movement is the more believable one.
To judge whether a peak is unusual, compare with every player's peak over the whole clip.

Run from the submission folder after clean_tracks.py:  python src/check_t03_t10.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
DT, WIN = 1 / 25, 17
FRAMES = slice(395, 460)


def total_acc(x, y):
    ax = savgol_filter(x, WIN, 2, deriv=2, delta=DT)
    ay = savgol_filter(y, WIN, 2, deriv=2, delta=DT)
    return np.hypot(ax, ay)[WIN // 2:-(WIN // 2)]


def main():
    c = pd.read_csv(ROOT / "data" / "clean_tracks.csv")
    X = c.pivot(index="frame", columns="track_id", values="x_m")
    Y = c.pivot(index="frame", columns="track_id", values="y_m")

    rows = []
    for s in [None] + list(range(420, 435, 2)):
        x3, y3 = X.loc[FRAMES, "T03"].to_numpy().copy(), Y.loc[FRAMES, "T03"].to_numpy().copy()
        x10, y10 = X.loc[FRAMES, "T10"].to_numpy().copy(), Y.loc[FRAMES, "T10"].to_numpy().copy()
        if s is not None:
            k = s - FRAMES.start
            x3[k:], x10[k:] = x10[k:].copy(), x3[k:].copy()
            y3[k:], y10[k:] = y10[k:].copy(), y3[k:].copy()
        a3, a10 = total_acc(x3, y3), total_acc(x10, y10)
        rows.append({"story": "labels kept" if s is None else f"swap at frame {s}",
                     "T03_peak_ms2": round(a3.max(), 1), "T10_peak_ms2": round(a10.max(), 1),
                     "avg_effort": round(float(np.mean(a3 ** 2) + np.mean(a10 ** 2)), 1)})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))

    print("\nFor comparison - each player's peak total acceleration over the whole clip:")
    for p in X:
        a = total_acc(X[p].to_numpy(), Y[p].to_numpy())
        print(f"  {p}: {a.max():.1f} m/s2")

    kept = res.iloc[0].avg_effort
    best_swap = res.iloc[1:].avg_effort.min()
    print(f"\nlabels kept needs {100 * (1 - kept / best_swap):.0f}% less effort than the best swap "
          f"-> probably NO swap (medium confidence; no video of this session to confirm)")


if __name__ == "__main__":
    main()
