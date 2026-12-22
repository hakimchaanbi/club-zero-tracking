"""Build the 'Try it for real' screenshot: 3 frames (before / merge / after), IDs drawn, the switch marked.

python src/make_screenshot.py <video.mp4> <tracker_out/<clip>/tracks.csv> <f_before> <f_merge> <f_after>
Hard-coded labels describe the event found in 'play-between-two-teams' (frames 60 / 71 / 77).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from try_it_for_real import draw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def grab(video, k):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    cap.release()
    return f, fps


def label(img, text, org, scale=1.4, col=(255, 255, 255), bg=(0, 0, 0)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    x, y = org
    cv2.rectangle(img, (x - 8, y - th - 12), (x + tw + 8, y + 12), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 3)


def box(df, fr, i):
    r = df[(df.frame == fr) & (df.id == i)].iloc[0]
    return int(r.x1), int(r.y1), int(r.x2), int(r.y2)


def arrow_to(img, b, txt, dx=-420, dy=230, bg=(0, 0, 160)):
    x1, y1, x2, y2 = b
    tip = ((x1 + x2) // 2, y2 - 10)
    start = (tip[0] + dx, y2 + dy)
    cv2.arrowedLine(img, start, tip, (0, 0, 255), 7, tipLength=0.12)
    label(img, txt, (max(start[0] - 200, 15), start[1] + 55), bg=bg)


def main(video, tracks, f0, fm, f1):
    df = pd.read_csv(tracks)
    hl = (1, 2, 46)
    panels = []
    for k, title in ((f0, "1. BEFORE"), (fm, "2. OVERLAP"), (f1, "3. AFTER")):
        img, fps = grab(video, k)
        img = draw(img, df[df.frame == k], hl)
        label(img, f"{title}   frame {k}   t = {k / fps:.2f} s", (30, 65), scale=1.6)
        panels.append(img)
    A, M, B = panels
    b2, b1 = box(df, f0, 2), box(df, f0, 1)
    label(A, "maroon = ID 2", (b2[0] - 150, b2[3] + 70), bg=(60, 0, 110))
    label(A, "blue bib = ID 1", (b1[2] + 20, b1[1] + 220), bg=(150, 90, 0))
    arrow_to(M, box(df, fm, 1), "ONE box (ID 1) around TWO players")
    bb, bm = box(df, f1, 2), box(df, f1, 46)
    label(B, "blue bib is now ID 2", (bb[0] - 330, bb[1] - 40), bg=(150, 90, 0))
    label(B, "maroon is now ID 46", (bm[2] + 20, bm[3] - 40), bg=(60, 0, 110))
    arrow_to(B, bb, "ID SWITCH: blue bib took the maroon player's ID", dx=-300, dy=260)
    sep = np.full((A.shape[0], 14, 3), 255, np.uint8)
    out = np.hstack([A, sep, M, sep, B])
    path = ROOT / "figures" / "06_try_it_for_real_id_switch.jpg"
    cv2.imwrite(str(path), cv2.resize(out, None, fx=0.45, fy=0.45), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:6]))
