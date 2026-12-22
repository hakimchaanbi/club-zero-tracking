# Try it for real: YOLOv8 + ByteTrack on the Mixkit clips

![ID switch](figures/06_try_it_for_real_id_switch.jpg)

## The moment an ID jumps to another player
Clip: *Play between two teams in a soccer match* (Mixkit 43481), **2.5 s to 3.2 s**.

1. **Frame 60 (2.50 s):** two players run side by side. The **maroon** player is **ID 2** and the **blue-bib** player is **ID 1**.
2. **Frame 71 (2.96 s):** the blue-bib player passes in front of the maroon one. The detector now draws **one box around both players**, and it keeps ID 1. ID 2 is lost from frame 63 to 71.
3. **Frame 77 (3.21 s):** they separate again. ByteTrack recovers ID 2 from its buffer of lost tracks, **but gives it to the blue-bib player**. The maroon player, the real owner of ID 2, gets a brand-new **ID 46**.

In 0.7 s, both players' identities are wrong. If we counted speed-ups per ID, the maroon player's history would continue on the blue-bib player, and the maroon player would restart from zero as "ID 46". This is the same failure as T07/T09 in the club's CSV.

## What I ran
- **Detector and tracker:** YOLOv8n (COCO "person" class, confidence 0.25, input size 1280) with ByteTrack, the default in `ultralytics` 8.4. It ran on CPU only.
- **Clip length:** both Mixkit clips are shorter than 10 s (5.2 s and 7.9 s at 23.98 fps), so I ran the tracker on **both whole clips, 13.1 s in total**.
- **Automatic search** in `src/try_it_for_real.py`:
  - a **jump**: one ID moving more than one box height in a single frame;
  - a **hand-over**: one ID ends and a new ID starts within 0.5 s at the same place.
- Then I **checked the candidates by eye**. The automatic search only flagged "ID 1 ends, ID 46 starts". It took looking at the frames to see that ID 2 had changed owner, which is the real problem.

| Clip | Length | People visible (median) | IDs used | Median ID lifetime |
|---|---|---|---|---|
| Play between two teams | 5.2 s | 4 | **16** | 0.9 s |
| Semi-professional match | 7.9 s | 2 | **14** | 1.3 s |

## Other failures seen
- **ID flicker:** the dribbling player on the left is ID 3, then ID 37 at 2.5 s, then ID 3 again.
- **Fragmentation:** the goalkeeper on the right is ID 39 and becomes **ID 45** at 3.2 s while the camera pans. The tracker found 5 hand-overs like this in the first clip and 2 in the second.
- **Camera motion:** the camera follows the play (compare the background in panels 1 and 3). In raw pixels every player "moves" with the camera, which is mistake #4 in `spot_the_mistakes.md`.
- **Hand-held, low camera:** players hide each other often, so the merged box in panel 2 is a common event here, not a rare one.

## What would make this usable for injury work
1. Keep tracks alive through overlaps: a re-identification model (BoT-SORT or StrongSORT) and a longer buffer for lost tracks.
2. Use a fixed, high camera, or remove camera motion with a homography per frame.
3. Map foot points to pitch metres.
4. Have a person check every crossing before any per-player metric is computed.

**Outputs:** `tracker_out/<clip>/tracks.csv` (every box with its ID), `id_events.csv` (the candidates found automatically) and `frames/` (stills of each candidate). The annotated videos are not in the repo because of their size; rerun `src/try_it_for_real.py` to produce them.
