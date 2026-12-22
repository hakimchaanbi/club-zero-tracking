"""Steps 2-4 - speed, acceleration, hard speed-ups / slow-downs, risky movement, results.json.

Input : data/clean_tracks.csv (from clean_tracks.py), data/tracking_faults.json
Output: results.json, data/events.csv, data/sensitivity.csv, figures/04_*.png, figures/05_*.png
Run from the submission folder:  python src/kinematics.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG = ROOT / "data", ROOT / "figures"
FPS, DT = 25, 1 / 25

# --- chosen settings (see README "Decision log" and data/sensitivity.csv) ---
WINDOW = 17          # Savitzky-Golay window, frames (0.68 s). Noise-only accel stays < 1.5 m/s^2
THRESH = 3.0         # m/s^2, hard speed-up / slow-down
MIN_DUR = 0.2        # s, the acceleration must stay beyond the threshold this long
EDGE = WINDOW // 2   # frames at start/end where the filter is unreliable: ignored


def load():
    d = pd.read_csv(DATA / "clean_tracks.csv")
    X = d.pivot(index="frame", columns="track_id", values="x_m")
    Y = d.pivot(index="frame", columns="track_id", values="y_m")
    return X, Y


def kinematics(X, Y, window=WINDOW):
    vx = savgol_filter(X.to_numpy(), window, 2, deriv=1, delta=DT, axis=0)
    vy = savgol_filter(Y.to_numpy(), window, 2, deriv=1, delta=DT, axis=0)
    speed = np.hypot(vx, vy)
    acc = np.gradient(savgol_filter(speed, window, 2, axis=0), DT, axis=0)  # along-path accel
    heading = np.unwrap(np.arctan2(vy, vx), axis=0)
    cols, idx = X.columns, X.index
    return (pd.DataFrame(speed, idx, cols), pd.DataFrame(acc, idx, cols),
            pd.DataFrame(heading, idx, cols))


def find_events(acc, thresh=THRESH, min_dur=MIN_DUR, edge=EDGE):
    min_f = max(1, int(round(min_dur * FPS)))
    rows = []
    for t in acc:
        a = acc[t].to_numpy()
        for sign, kind in ((1, "speed_up"), (-1, "slow_down")):
            above = sign * a >= thresh
            above[:edge] = above[-edge:] = False
            f = 0
            while f < len(a):
                if above[f]:
                    g = f
                    while g < len(a) and above[g]:
                        g += 1
                    if g - f >= min_f:
                        pk = f + int(np.argmax(sign * a[f:g]))
                        rows.append({"track": t, "type": kind, "start_frame": f, "end_frame": g - 1,
                                     "peak_frame": pk, "time_s": round(pk / FPS, 2),
                                     "duration_s": round((g - f) / FPS, 2),
                                     "peak_acc_ms2": round(float(a[pk]), 2)})
                    f = g
                else:
                    f += 1
    return pd.DataFrame(rows)


def sensitivity(X, Y):
    rows = []
    for w in (9, 13, 17, 25):
        _, acc, _ = kinematics(X, Y, w)
        for th in (2.5, 3.0, 4.0):
            for md in (0.2, 0.5):
                ev = find_events(acc, th, md, w // 2)
                n = ev.type.value_counts() if len(ev) else pd.Series(dtype=int)
                rows.append({"window_frames": w, "thresh_ms2": th, "min_dur_s": md,
                             "speed_ups": int(n.get("speed_up", 0)),
                             "slow_downs": int(n.get("slow_down", 0))})
    return pd.DataFrame(rows)


def noise_floor(window=WINDOW, sigma=0.07, n_sim=200):
    """Largest |accel| produced by tracker jitter alone (player running straight at 4 m/s)."""
    rng = np.random.default_rng(0)
    peaks = []
    for _ in range(n_sim):
        tt = np.arange(625) * DT
        x = 4 * tt + rng.normal(0, sigma, 625)
        y = rng.normal(0, sigma, 625)
        s, a, _ = kinematics(pd.DataFrame({"p": x}), pd.DataFrame({"p": y}), window)
        peaks.append(np.abs(a["p"].to_numpy()[EDGE:-EDGE]).max())
    return float(np.percentile(peaks, 95))


def risky_candidates(ev, speed, heading):
    """Score each hard slow-down: braking from high speed + change of direction = high risk."""
    rows = []
    for _, e in ev[ev.type == "slow_down"].iterrows():
        t = e.track
        lo, hi = max(e.start_frame - 12, 0), min(e.end_frame + 12, len(speed) - 1)
        v_in = float(speed[t].iloc[lo:e.peak_frame + 1].max())
        v_min = float(speed[t].iloc[e.peak_frame:hi + 1].min())
        turn = abs(np.degrees(heading[t].iloc[min(hi + 6, len(speed) - 1)] - heading[t].iloc[max(lo - 6, 0)]))
        score = abs(e.peak_acc_ms2) * v_in / 10 * (1 + turn / 90)
        rows.append({**e.to_dict(), "entry_speed_ms": round(v_in, 1), "min_speed_ms": round(v_min, 1),
                     "turn_deg": round(turn), "late_in_clip": e.time_s > 20, "risk_score": round(score, 2)})
    return pd.DataFrame(rows).sort_values("risk_score", ascending=False)


def plot_profiles(speed, acc, ev):
    fig, axs = plt.subplots(len(speed.columns), 1, figsize=(13, 22), sharex=True)
    t = speed.index / FPS
    for ax, c in zip(axs, speed.columns):
        ax.plot(t, speed[c], "k", lw=1.2, label="speed (m/s)")
        ax.plot(t, acc[c], "tab:red", lw=1, label="accel (m/s²)")
        for th in (THRESH, -THRESH):
            ax.axhline(th, ls=":", c="grey", lw=0.8)
        for _, e in ev[ev.track == c].iterrows():
            col = "tab:green" if e.type == "speed_up" else "tab:purple"
            ax.axvspan(e.start_frame / FPS, (e.end_frame + 1) / FPS, color=col, alpha=0.25)
        nu = ((ev.track == c) & (ev.type == "speed_up")).sum()
        nd = ((ev.track == c) & (ev.type == "slow_down")).sum()
        ax.set_ylabel(f"{c}\n↑{nu} ↓{nd}", rotation=0, labelpad=25, va="center")
        ax.grid(alpha=0.3)
    axs[0].legend(loc="upper right", fontsize=8)
    axs[0].set_title(f"Speed and along-path acceleration (Savitzky-Golay {WINDOW} frames). "
                     f"Green = hard speed-up, purple = hard slow-down (|a| ≥ {THRESH} m/s² for ≥ {MIN_DUR} s)")
    axs[-1].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(FIG / "04_speed_accel_all_players.png", dpi=100); plt.close(fig)


def plot_risky(X, Y, speed, acc, r):
    t, pk = r.track, int(r.peak_frame)
    lo, hi = max(pk - 50, 0), min(pk + 50, len(speed) - 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    tt = speed.index[lo:hi] / FPS
    ax[0].plot(tt, speed[t].iloc[lo:hi], "k", label="speed (m/s)")
    ax[0].plot(tt, acc[t].iloc[lo:hi], "tab:red", label="accel (m/s²)")
    ax[0].axvline(pk / FPS, c="orange", ls="--", label=f"peak braking {r.time_s:.2f} s")
    ax[0].axhline(-THRESH, ls=":", c="grey")
    ax[0].legend(); ax[0].set_xlabel("time (s)"); ax[0].grid(alpha=0.3)
    sc = ax[1].scatter(X[t].iloc[lo:hi], Y[t].iloc[lo:hi], c=speed[t].iloc[lo:hi], cmap="plasma", s=12)
    ax[1].plot(X[t].iloc[pk], Y[t].iloc[pk], "x", c="k", ms=14, mew=3)
    ax[1].annotate("start", (X[t].iloc[lo], Y[t].iloc[lo]))
    ax[1].set_aspect("equal"); plt.colorbar(sc, ax=ax[1], label="speed (m/s)")
    ax[0].set_title(f"Risky movement: {t} at {r.time_s:.2f} s - brakes {r.entry_speed_ms} → "
                    f"{r.min_speed_ms} m/s, peak {r.peak_acc_ms2} m/s², turn {r.turn_deg}°")
    ax[1].set_title("path (x = peak braking), colour = speed")
    fig.tight_layout(); fig.savefig(FIG / f"05_risky_{t}.png", dpi=110); plt.close(fig)


def main():
    X, Y = load()
    speed, acc, heading = kinematics(X, Y)
    ev = find_events(acc)
    ev.to_csv(DATA / "events.csv", index=False)
    sens = sensitivity(X, Y)
    sens.to_csv(DATA / "sensitivity.csv", index=False)
    floor = noise_floor()
    risky = risky_candidates(ev, speed, heading)
    risky.to_csv(DATA / "risky_candidates.csv", index=False)
    plot_profiles(speed, acc, ev)

    counts = (ev.groupby(["track", "type"]).size().unstack(fill_value=0)
              .reindex(index=X.columns, columns=["speed_up", "slow_down"], fill_value=0))
    summary = pd.DataFrame({"max_speed_ms": speed.max().round(1),
                            "distance_m": (speed.sum() * DT).round(0),
                            "hard_speed_ups": counts.speed_up, "hard_slow_downs": counts.slow_down})
    print(summary.to_string())
    print(f"\nnoise floor (95th pct of max |a| from jitter only): {floor:.2f} m/s^2")
    print("\nTop risky candidates:\n", risky.head(8).to_string(index=False))
    print("\nSensitivity:\n", sens.to_string(index=False))

    # --- what the counts would be WITHOUT cleaning (only the T04 gap filled, so the filter can run)
    raw = pd.read_csv(DATA / "club_zero_football_tracks.csv")
    Xr = raw.pivot(index="frame", columns="track_id", values="x_m").interpolate(limit_direction="both")
    Yr = raw.pivot(index="frame", columns="track_id", values="y_m").interpolate(limit_direction="both")
    _, acc_r, _ = kinematics(Xr, Yr)
    ev_r = find_events(acc_r)
    cr = (ev_r.groupby(["track", "type"]).size().unstack(fill_value=0)
          .reindex(index=X.columns, columns=["speed_up", "slow_down"], fill_value=0))
    cmp_ = pd.concat({"raw": cr, "clean": counts}, axis=1)
    cmp_.to_csv(DATA / "counts_raw_vs_clean.csv")
    print("\nCounts raw vs clean:\n", cmp_.to_string())
    # raw frame-to-frame differences (what the 'mistakes' answer would do)
    vr = np.hypot(Xr.diff(), Yr.diff()) * FPS
    ar = vr.diff() * FPS
    print("\nNaive 2-frame method: changes > 3 m/s^2 per player:", (ar.abs() > 3).sum().to_dict())

    # --- flagged risky movement: Yassine (T07), see README for why T07 over T03
    t07 = risky[risky.track == "T07"].iloc[0]
    plot_risky(X, Y, speed, acc, t07)
    t03 = risky.iloc[0]
    plot_risky(X, Y, speed, acc, t03)

    # --- did T07 move differently after the braking? (possible sign of injury)
    tt = speed.index / FPS
    after = (tt >= t07.time_s + 0.56) & (tt <= (len(speed) - EDGE) / FPS)
    calm = (acc["T07"].abs() < 1) & (speed["T07"] < 4) & (tt < t07.time_s - 0.3)
    print(f"\nT07 after braking ({after.sum() / FPS:.1f} s of data): mean {speed['T07'][after].mean():.2f} m/s, "
          f"min {speed['T07'][after].min():.2f}; his usual easy jog {speed['T07'][calm].median():.2f} m/s; "
          f"teammates same window {speed[after].drop(columns='T07').mean().min():.2f}-"
          f"{speed[after].drop(columns='T07').mean().max():.2f} m/s")

    faults = json.loads((DATA / "tracking_faults.json").read_text())
    sw = faults["id_swaps"][0]; gl = faults["glitches"][0]; gp = faults["gaps"][0]
    sprint = speed["T07"].iloc[int(t07.peak_frame) - 200:int(t07.peak_frame)]
    risky_moves = {
        "T07": [{
            "time_s": float(t07.time_s),
            "what": (f"hard braking at the end of a sprint: {t07.entry_speed_ms} -> {t07.min_speed_ms} m/s, "
                     f"peak {t07.peak_acc_ms2} m/s2 for {t07.duration_s} s, {t07.turn_deg} deg turn, "
                     f"{t07.time_s - sprint.idxmax() / FPS:.1f} s after his {sprint.max():.1f} m/s top-speed run "
                     f"(peak at {sprint.idxmax() / FPS:.1f} s, his fastest of the clip). "
                     "Biggest speed drop and longest hard braking of any player, straight after his sprint: "
                     "hamstring strains happen mostly in sprinting and hard braking, and this combines both - "
                     "the same pattern as his two right-hamstring strains (register #31 'sprint, end of session', "
                     "#39 re-injury). Ranks 6th on the turn-weighted score (a knee/ankle measure); chosen for "
                     "hamstring relevance. After it he keeps moving at ~1.85 m/s (normal jog), so no visible "
                     "sign of injury in the 1.9 s left, though that is too short to judge."),
            "confidence": "medium-high: clean track at this moment; this event sits after the T07/T09 swap, "
                          "so it is only attributed to T07 once the swap is fixed",
        }],
        "T03": [{
            "time_s": float(t03.time_s),
            "what": (f"hairpin cut at the touchline: ~{t03.entry_speed_ms} m/s into a {t03.turn_deg} deg turn, "
                     f"smoothed braking peak {t03.peak_acc_ms2} m/s2 (largest in the clip; knee/ankle load)"),
            "confidence": "low-medium: happens 0.1 s after T03 passes 0.3 m from T10, and smoothing exaggerates "
                          "braking in sharp turns - the size of the peak is uncertain",
        }],
    }
    players = []
    for t in X.columns:
        p = {"id": t, "hard_speed_ups": int(counts.loc[t, "speed_up"]),
             "hard_slow_downs": int(counts.loc[t, "slow_down"]),
             "max_speed_ms": float(summary.loc[t, "max_speed_ms"]),
             "distance_m": float(summary.loc[t, "distance_m"]), "risky_moves": risky_moves.get(t, [])}
        players.append(p)
    result = {"case_1_football": {
        "data": "club_zero_football_tracks.csv", "fps": FPS,
        "method": (f"IDs repaired, glitch removed, gap filled (src/clean_tracks.py); Savitzky-Golay smoothing "
                   f"{WINDOW} frames ({WINDOW / FPS:.2f} s); along-path acceleration; hard = |a| >= {THRESH} m/s2 "
                   f"for >= {MIN_DUR} s; tracker-noise floor {floor:.1f} m/s2; first/last {EDGE} frames ignored"),
        "players": players,
        "flagged_risky_move": {"id": "T07", **risky_moves["T07"][0]},
        "tracking_fails": [
            f"T07 and T09 swap IDs when they cross at {sw['swap_from_frame'] / FPS:.2f} s (frame {sw['swap_from_frame']}, "
            f"{sw['closest_m']} m apart): both tracks 'reverse' 180 deg in one frame; a constant-velocity "
            f"prediction fits the swapped IDs {sw['keep_err_m'] / sw['swap_err_m']:.0f}x better "
            f"({sw['swap_err_m']} m vs {sw['keep_err_m']} m error). Fixed by swapping the IDs back from that frame.",
            f"T11 glitch {gl['first_frame'] / FPS:.2f}-{gl['last_frame'] / FPS:.2f} s (frames {gl['first_frame']}-{gl['last_frame']}): "
            f"points jump up to {gl['max_jump_m']} m off the path, raw speed {gl['max_raw_speed_ms']} m/s (impossible), "
            "scattered randomly around T11's own path (not onto another player: T10 is 2-4 m from most bad "
            "points, 0.46 m only at frame 380, so occlusion by T10 is possible but unproven). "
            "Removed and interpolated.",
            f"T04 lost for {gp['n_frames']} frames ({gp['first_frame'] / FPS:.2f}-{gp['last_frame'] / FPS:.2f} s): no rows in the "
            "export. Filled with a smooth (PCHIP) curve; the 5.2 m covered gives a plausible 7 m/s, but the exact "
            "path and any speed change in that 0.7 s are unknown.",
            f"Jitter on every track: about {np.mean(list(faults['jitter_std_m'].values())) * 100:.0f} cm noise per axis "
            "per frame. Raw frame-to-frame speed swings 2-11 m/s for a player jogging at 5 m/s; differentiating "
            "raw positions twice gives hundreds of fake 'hard accelerations'.",
            "Uncertain (not changed): T03 and T10 pass 0.3 m apart at 17.0 s, right before T03's sharp turn. "
            "Probably no swap: keeping the labels needs 30% less total acceleration than the best swap "
            "(src/check_t03_t10.py), and the turn's peak is similar to other players' turns. Medium confidence; "
            "no video of this session to confirm.",
        ],
    }}
    (ROOT / "results.json").write_text(json.dumps(result, indent=2))
    print("\nwrote results.json")
    return X, Y, speed, acc, ev, risky, summary


if __name__ == "__main__":
    main()
