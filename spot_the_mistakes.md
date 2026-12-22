# Spot the mistakes

> *To count hard accelerations, run YOLOv8 on every frame and track players with DeepSORT. Convert speed to metres per second by dividing the pixel speed by the frame rate. A hard speed-up is any change above 3 m/s² between two frames. DeepSORT keeps the same ID for each player during the whole clip, so you can add up the speed-ups per ID. Camera movement does not matter, because we measure how players move relative to each other.*

I found 4 clear mistakes and 1 smaller one.

## 1. "Divide the pixel speed by the frame rate": wrong in two ways
- **Why it's wrong:**
  - **Wrong operation.** Pixels per frame × frames per second = pixels per second. You *multiply* by the frame rate; dividing gives a number 625 times too small at 25 fps.
  - **Wrong unit.** Pixels are not metres. With a broadcast camera, one pixel near the camera covers a few centimetres, but one pixel on the far side covers much more, so no single scale factor works.
- **Fix:** map each player's foot point (bottom-centre of the box) to pitch coordinates with a **homography**. Use at least 4 known pitch landmarks, such as line intersections and the corners of the box. Then speed = distance in metres between frames × fps.

## 2. "Any change above 3 m/s² between two frames": the data is too noisy
- **Why it's wrong:**
  - Tracker positions jitter. In our CSV the jitter is about **7 cm per axis per frame**. Differentiating twice across one frame (Δt = 0.04 s) multiplies that noise by about 1/Δt² ≈ 625.
  - On our data this naive rule finds **591–613 "hard accelerations" per player in 625 frames**, so nearly every frame is "hard" (see `src/kinematics.py`). A person cannot change speed meaningfully in 0.04 s anyway.
  - Also, "a change above 3 m/s²" between two frames mixes units: a change in speed is in m/s, not m/s².
- **Fix:**
  - Smooth positions first. We use a Savitzky–Golay filter over 17 frames (0.68 s), which brings the noise floor down to about 1.7 m/s². Shorter windows are not enough: 9 frames still leaves 8.3 m/s² of pure noise.
  - Then compute acceleration in m/s².
  - Count one event per *continuous* period above the threshold, with a minimum duration. We use |a| ≥ 3 m/s² for at least 0.2 s.
  - Report how sensitive the counts are to these choices (`data/sensitivity.csv`).

## 3. "DeepSORT keeps the same ID for each player during the whole clip": it doesn't
- **Why it's wrong:**
  - Trackers lose and swap IDs whenever players cross, overlap or leave the frame. Players in the same kit look alike, so DeepSORT's appearance features don't help much.
  - Our own CSV shows this three times: **T07 and T09 swap IDs at 19.0 s**, **T11's position turns into random noise at 15.0–15.4 s** (up to 131 m/s), and **T04 is lost for 0.7 s**.
  - Adding up events per raw ID gives wrong totals. The raw T07 track gains a fake −20.9 m/s² "slow-down" at the swap, and his real braking at 22.2 s is credited to T09.
  - In our own YOLOv8 + ByteTrack run, the 5.2 s Mixkit clip needed **16 IDs for about 4 players**. At 3.2 s, a player in a blue bib takes over a maroon player's ID after they overlap (see `try_it_for_real.md`).
- **Fix:**
  - Detect ID breaks: speeds above about 10–12 m/s, a gap in a track, or a sudden 180° reversal where two players cross.
  - Repair them: swap the IDs back, re-link broken pieces using motion and appearance, or check by hand.
  - Count per *player*, not per tracker ID.

## 4. "Camera movement does not matter, because we measure how players move relative to each other": wrong twice
- **Why it's wrong:**
  - **Camera motion does matter.** In pixel space, a camera pan or zoom moves every player at once. A 1-second pan across the pitch looks like everyone sprinting.
  - **We do not measure relative movement.** Acceleration load is about a player's movement **over the ground**. If two players sprint side by side, their relative speed is zero, yet both are doing a high-load sprint.
  - Relative distances are not safe either, because zoom changes the pixel scale.
- **Fix:**
  - Estimate the camera motion every frame (a homography per frame from pitch lines, or global motion compensation as in BoT-SORT).
  - Express every position in fixed pitch coordinates, in metres, before differentiating.

## 5. (Smaller) "Run YOLOv8 on every frame": not needed for this task
- **Why it's wrong:** we already receive tracks in metres. Running a detector and tracker again adds new errors (points 1–4) and does not answer the question.
- **Fix:** start from the given tracks. Use video of the session (if the club has it) only to **check** the doubtful moments, such as the crossings at 15.0 s, 17.0 s and 19.0 s.

## Extra note: "track players", but YOLO finds every *person*
- **Why it's a problem:** YOLOv8's "person" class also detects the **referee, coaches, substitutes and spectators** near the pitch. The answer never says how to keep only the players, so their movements would be counted too.
- **Fix:** keep only boxes inside the pitch lines (after the homography). Separate players from referees by shirt colour or a small classifier, and map track IDs to the squad list.

## Corrected answer, in short
> Start from player positions in pitch metres: the given tracks, or detections mapped through a per-frame homography that removes camera motion. Keep only the players (not referees or people beside the pitch). Fix ID swaps, gaps and jumps first, and count per player, not per tracker ID. Smooth the positions (about 0.5–0.7 s window), compute speed in m/s and its rate of change in m/s², and count a hard speed-up or slow-down each time |a| stays ≥ 3 m/s² for a minimum time. Check that the result does not depend heavily on the smoothing and threshold choices.
