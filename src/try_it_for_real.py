"""Step 6 - "Try it for real": YOLOv8 + ByteTrack on 10 s of a Mixkit match clip.

Usage (from the submission folder):
    python src/try_it_for_real.py <video.mp4> [start_s] [duration_s]

Writes:
  tracker_out/tracks.csv         frame, id, box centre/size for every detection
  tracker_out/annotated.mp4      the 10 s clip with boxes and IDs drawn
  tracker_out/id_events.csv      automatically found ID problems (jumps, hand-overs)
  tracker_out/frames/            annotated stills of each candidate event (before / after)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tracker_out"


def colour(i):
    rng = np.random.default_rng(int(i) * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw(frame, dets, highlight=()):
    img = frame.copy()
    for _, d in dets.iterrows():
        x1, y1, x2, y2 = map(int, (d.x1, d.y1, d.x2, d.y2))
        hl = int(d.id) in highlight
        c = (0, 0, 255) if hl else colour(d.id)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 4 if hl else 2)
        label = f"ID {int(d.id)}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), c, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return img


def run(video, start_s=0.0, dur_s=10.0):
    global OUT
    OUT = ROOT / "tracker_out" / video.stem.split("-full")[0].replace("mixkit-", "")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    n = int(dur_s * fps)
    print(f"{video.name}: {W}x{H} @ {fps:.2f} fps, frames {int(start_s * fps)}-{int(start_s * fps) + n}")

    model = YOLO("yolov8n.pt")
    rows, frames = [], []
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        r = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0],
                        conf=0.25, imgsz=1280, verbose=False)[0]
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), i, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                              r.boxes.conf.tolist()):
                rows.append({"frame": k, "time_s": round(start_s + k / fps, 3), "id": i, "conf": round(c, 3),
                             "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "cx": (x1 + x2) / 2, "cy": y2, "h": y2 - y1})
        frames.append(frame)
        if k % 50 == 0:
            print(f"  frame {k}/{n}")
    cap.release()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tracks.csv", index=False)

    vw = cv2.VideoWriter(str(OUT / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for k, f in enumerate(frames):
        img = draw(f, df[df.frame == k])
        cv2.putText(img, f"t={start_s + k / fps:.2f}s  frame {k}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (255, 255, 255), 3)
        vw.write(img)
    vw.release()

    ev = find_id_events(df, fps)
    ev.to_csv(OUT / "id_events.csv", index=False)
    print(f"{df.id.nunique()} track IDs for ~{df.groupby('frame').id.count().median():.0f} people per frame")
    print(ev.head(30).to_string(index=False))
    for j, e in ev.head(12).iterrows():
        f0, f1 = int(e.frame_before), int(e.frame_after)
        ids = [int(e.id_a), int(e.id_b)] if pd.notna(e.id_b) else [int(e.id_a)]
        a = draw(frames[f0], df[df.frame == f0], ids)
        b = draw(frames[f1], df[df.frame == f1], ids)
        cv2.imwrite(str(OUT / "frames" / f"ev{j:02d}_{e.kind}_f{f0}.jpg"), np.hstack([a, b]))
    return df, ev


def find_id_events(df, fps):
    """Two signatures of an ID problem:
    jump    - same ID, centre moves > 1 box height in one frame (box hopped to another person)
    handover- ID A ends and ID B starts within 0.5 s, close to where A was (a new ID for the
              same person = fragmentation, or A's ID was taken by someone else)
    """
    ev = []
    g = df.sort_values(["id", "frame"])
    for i, t in g.groupby("id"):
        d = np.hypot(t.cx.diff(), t.cy.diff())
        jumps = t[(d > t.h.rolling(5, min_periods=1).median()) & (t.frame.diff() <= 2)]
        for _, r in jumps.iterrows():
            ev.append({"kind": "jump", "id_a": i, "id_b": np.nan, "time_s": r.time_s,
                       "frame_before": int(r.frame) - 1, "frame_after": int(r.frame),
                       "dist_px": round(float(d.loc[r.name])), "box_h": round(r.h)})
    ends = g.groupby("id").tail(1)
    starts = g.groupby("id").head(1)
    last_f, first_f = df.frame.max(), df.frame.min()
    for _, a in ends[ends.frame < last_f - 2].iterrows():
        cand = starts[(starts.frame > a.frame) & (starts.frame <= a.frame + fps * 0.5) & (starts.id != a.id)]
        if len(cand) == 0:
            continue
        dist = np.hypot(cand.cx - a.cx, cand.cy - a.cy)
        b = cand.loc[dist.idxmin()]
        if dist.min() < 1.0 * a.h:
            ev.append({"kind": "handover", "id_a": a.id, "id_b": b.id, "time_s": b.time_s,
                       "frame_before": int(a.frame), "frame_after": int(b.frame),
                       "dist_px": round(float(dist.min())), "box_h": round(a.h)})
    return pd.DataFrame(ev).sort_values("time_s").reset_index(drop=True) if ev else pd.DataFrame()


if __name__ == "__main__":
    v = Path(sys.argv[1])
    s = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    run(v, s, dur)
