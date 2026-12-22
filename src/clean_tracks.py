"""Step 1 - find and repair tracking faults in club_zero_football_tracks.csv.

Faults searched for (each one is detected from the data, not hard-coded):
  1. gaps      - frames where a track has no row
  2. ID swaps  - two tracks pass close together and their IDs are exchanged
  3. glitches  - points that jump far from the track's local median path
  4. jitter    - frame-to-frame noise present in every track (handled later by smoothing)

Output: data/clean_tracks.csv, data/tracking_faults.json and figures in figures/.
Run from the submission folder:  python src/clean_tracks.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.signal import medfilt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
FPS = 25

CLOSE_M = 1.0          # pair counts as "crossing" below this distance
SWAP_RATIO = 0.5       # swap if swapped prediction error < half of kept error
GLITCH_M = 0.8         # point is a glitch if > 0.8 m from 9-frame median path
MAX_FILL_FRAMES = 25   # interpolate gaps up to 1 s, leave longer ones empty


def load():
    d = pd.read_csv(DATA / "club_zero_football_tracks.csv")
    frames = np.arange(d.frame.min(), d.frame.max() + 1)
    X = d.pivot(index="frame", columns="track_id", values="x_m").reindex(frames)
    Y = d.pivot(index="frame", columns="track_id", values="y_m").reindex(frames)
    return X, Y


def find_gaps(X):
    gaps = []
    for t in X:
        miss = X.index[X[t].isna()].to_numpy()
        if len(miss) == 0:
            continue
        # split into runs of consecutive frames
        runs = np.split(miss, np.where(np.diff(miss) > 1)[0] + 1)
        for r in runs:
            gaps.append({"track": t, "first_frame": int(r[0]), "last_frame": int(r[-1]),
                         "n_frames": len(r)})
    return gaps


def _lin_vel(X, Y, t, a, b):
    """Mean velocity (m/frame) and last position from a line fit on frames a..b."""
    f = np.arange(a, b + 1)
    x, y = X.loc[a:b, t].to_numpy(), Y.loc[a:b, t].to_numpy()
    m = ~np.isnan(x)
    vx = np.polyfit(f[m], x[m], 1)[0]
    vy = np.polyfit(f[m], y[m], 1)[0]
    return vx, vy, x[m][-1], y[m][-1], f[m][-1]


def _pred_err(X, Y, a, b, f):
    """Error when the path of `a` before f is extrapolated and compared to `b` after f."""
    vx, vy, x0, y0, f0 = _lin_vel(X, Y, a, f - 15, f - 3)
    fs = np.arange(f + 3, f + 15)
    px, py = x0 + vx * (fs - f0), y0 + vy * (fs - f0)
    return float(np.nanmean(np.hypot(X.loc[fs, b] - px, Y.loc[fs, b] - py)))


def _swap_from(X, Y, a, b, f):
    for M in (X, Y):
        M.loc[f:, [a, b]] = M.loc[f:, [b, a]].to_numpy()


def _jerk(X, Y, t, f, w=4):
    seg = slice(f - w, f + w)
    return float(np.nansum(np.hypot(X.loc[seg, t].diff().diff(), Y.loc[seg, t].diff().diff())))


def find_and_fix_swaps(X, Y):
    swaps, checked = [], []
    ids = list(X.columns)
    n = len(X)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            dist = np.hypot(X[a] - X[b], Y[a] - Y[b])
            close = dist < CLOSE_M
            if not close.any():
                continue
            # one encounter per run of close frames, at the closest frame
            fr = dist.index[close].to_numpy()
            for run in np.split(fr, np.where(np.diff(fr) > 1)[0] + 1):
                f = int(dist.loc[run].idxmin())
                if f < 20 or f > n - 20:
                    continue
                keep = _pred_err(X, Y, a, a, f) + _pred_err(X, Y, b, b, f)
                swap = _pred_err(X, Y, a, b, f) + _pred_err(X, Y, b, a, f)
                rec = {"tracks": [a, b], "closest_frame": f, "closest_m": round(float(dist[f]), 2),
                       "keep_err_m": round(keep, 2), "swap_err_m": round(swap, 2)}
                checked.append(rec)
                if swap < SWAP_RATIO * keep:
                    # choose the exact switch frame that gives the smoothest paths
                    best = min(range(f - 3, f + 4), key=lambda s: _trial_jerk(X, Y, a, b, s, f))
                    _swap_from(X, Y, a, b, best)
                    swaps.append({**rec, "swap_from_frame": best})
    return swaps, checked


def _trial_jerk(X, Y, a, b, s, f):
    X2, Y2 = X.copy(), Y.copy()
    _swap_from(X2, Y2, a, b, s)
    return _jerk(X2, Y2, a, f) + _jerk(X2, Y2, b, f)


def find_glitches(X, Y):
    glitches, mask = [], pd.DataFrame(False, index=X.index, columns=X.columns)
    for t in X:
        x = X[t].interpolate(limit_direction="both").to_numpy()
        y = Y[t].interpolate(limit_direction="both").to_numpy()
        r = np.hypot(x - medfilt(x, 9), y - medfilt(y, 9))
        bad = (r > GLITCH_M) & X[t].notna().to_numpy()
        if not bad.any():
            continue
        idx = X.index[bad].to_numpy()
        # widen each burst by 1 frame each side (edges are usually corrupted too)
        for run in np.split(idx, np.where(np.diff(idx) > 3)[0] + 1):
            lo, hi = run[0] - 1, run[-1] + 1
            mask.loc[lo:hi, t] = True
            raw_v = np.hypot(X[t].diff(), Y[t].diff()).loc[lo:hi] * FPS
            glitches.append({"track": t, "first_frame": int(lo), "last_frame": int(hi),
                             "max_jump_m": round(float(r[bad].max()), 2),
                             "max_raw_speed_ms": round(float(raw_v.max()), 1)})
    return glitches, mask


def fill(X, Y):
    filled = []
    for M in (X, Y):
        for t in M:
            s = M[t]
            ok = s.notna()
            if ok.all():
                continue
            interp = PchipInterpolator(s.index[ok], s[ok], extrapolate=False)(s.index)
            # only fill runs short enough
            miss = s.index[~ok].to_numpy()
            for run in np.split(miss, np.where(np.diff(miss) > 1)[0] + 1):
                if len(run) <= MAX_FILL_FRAMES:
                    M.loc[run, t] = interp[np.isin(s.index, run)]
                elif M is X:
                    filled.append({"track": t, "left_empty": [int(run[0]), int(run[-1])]})
    return filled


def jitter_report(X, Y):
    # with white noise of std s on each coordinate, the 2nd difference has std 2.45*s per axis;
    # median of a 2-D Rayleigh magnitude ~ 1.177*std  -> s ~ med / (1.177*2.45)
    out = {}
    for t in X:
        d2 = np.hypot(X[t].diff().diff(), Y[t].diff().diff()).median()
        out[t] = round(float(d2 / (1.177 * 2.449)), 3)
    return out


def raw_speed(X, Y):
    return np.hypot(X.diff(), Y.diff()) * FPS


def plots(X0, Y0, X, Y, faults):
    FIG.mkdir(exist_ok=True)
    # 1. overview
    fig, ax = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for t in X:
        ax[0].plot(X0[t], Y0[t], lw=0.6)
        l, = ax[1].plot(X[t], Y[t], lw=0.8)
        ax[1].text(X[t].iloc[-1], Y[t].iloc[-1], t, fontsize=7, color=l.get_color())
    ax[0].set_title("Raw tracks (as exported)")
    ax[1].set_title("Cleaned tracks (swap fixed, glitch removed, gap filled)")
    for a in ax:
        a.set_aspect("equal"); a.set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    fig.tight_layout(); fig.savefig(FIG / "01_paths_raw_vs_clean.png", dpi=120); plt.close(fig)

    # 2. swaps
    for s in faults["id_swaps"]:
        a, b = s["tracks"]; f = s["swap_from_frame"]
        seg = slice(f - 40, f + 40)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
        for k, (MX, MY, ttl) in enumerate([(X0, Y0, "raw"), (X, Y, "fixed")]):
            for t, c in ((a, "tab:red"), (b, "tab:blue")):
                ax[k].plot(MX.loc[seg, t], MY.loc[seg, t], "-o", ms=2, c=c, label=t)
                ax[k].plot(MX.loc[f - 40, t], MY.loc[f - 40, t], "s", c=c, ms=8)
            ax[k].set_title(f"{ttl}: {a} / {b} around frame {f} ({f / FPS:.2f} s)\nsquare = start of window")
            ax[k].set_aspect("equal"); ax[k].legend()
        fig.tight_layout(); fig.savefig(FIG / f"02_swap_{a}_{b}.png", dpi=120); plt.close(fig)

    # 3. glitches and gaps: raw frame-to-frame speed
    v0 = raw_speed(X0, Y0)
    items = [(g["track"], g["first_frame"], g["last_frame"], "glitch") for g in faults["glitches"]]
    items += [(g["track"], g["first_frame"], g["last_frame"], "gap") for g in faults["gaps"]]
    for t, lo, hi, kind in items:
        seg = slice(lo - 30, hi + 30)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        vs = v0.loc[seg, t]
        ax[0].plot(vs.index / FPS, vs, label="raw frame-to-frame speed")
        ax[0].axvspan(lo / FPS, hi / FPS, color="orange", alpha=0.3, label=kind)
        ax[0].axhline(10, ls="--", c="k", lw=0.8, label="10 m/s (elite sprint limit)")
        ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("m/s"); ax[0].legend()
        ax[1].plot(X0.loc[seg, t], Y0.loc[seg, t], "o-", ms=2, c="tab:red", lw=0.6, label="raw")
        ax[1].plot(X.loc[seg, t], Y.loc[seg, t], "-", c="k", lw=1.2, label="cleaned")
        ax[1].set_aspect("equal"); ax[1].legend()
        ax[0].set_title(f"{t}: {kind} frames {lo}-{hi} ({lo / FPS:.2f}-{hi / FPS:.2f} s)")
        fig.tight_layout(); fig.savefig(FIG / f"03_{kind}_{t}.png", dpi=120); plt.close(fig)


def main():
    X0, Y0 = load()
    X, Y = X0.copy(), Y0.copy()
    faults = {"gaps": find_gaps(X)}
    faults["id_swaps"], faults["crossings_checked"] = find_and_fix_swaps(X, Y)
    faults["glitches"], mask = find_glitches(X, Y)
    X[mask] = np.nan; Y[mask] = np.nan
    faults["left_empty"] = fill(X, Y)
    faults["jitter_std_m"] = jitter_report(X0, Y0)
    v0, v1 = raw_speed(X0, Y0), raw_speed(X, Y)
    faults["max_raw_step_speed_ms"] = {"before": round(float(v0.max().max()), 1),
                                       "after": round(float(v1.max().max()), 1)}

    out = (pd.concat({"x_m": X, "y_m": Y}, axis=1).stack(level=1, future_stack=True)
           .reset_index().rename(columns={"level_1": "track_id"}))
    out.insert(1, "time_s", out.frame / FPS)
    out.round(3).to_csv(DATA / "clean_tracks.csv", index=False)
    (DATA / "tracking_faults.json").write_text(json.dumps(faults, indent=2))
    plots(X0, Y0, X, Y, faults)
    print(json.dumps({k: v for k, v in faults.items() if k != "jitter_std_m"}, indent=1))
    print("jitter std per axis (m):", faults["jitter_std_m"])


if __name__ == "__main__":
    main()
