# Club Zero: football tracking, hard accelerations and one risky movement

25 s of training-session tracking: 12 players (T01–T12), 25 fps, positions in metres. The focus is **Yassine (T07)**, who has had two right-hamstring strains this season (register #31 and #39).

| Deliverable | File |
|---|---|
| Results in the requested JSON format | [`results.json`](results.json) |
| Code | [`src/clean_tracks.py`](src/clean_tracks.py), [`src/kinematics.py`](src/kinematics.py), [`src/check_t03_t10.py`](src/check_t03_t10.py), [`src/try_it_for_real.py`](src/try_it_for_real.py), [`src/make_screenshot.py`](src/make_screenshot.py) |
| Spot the mistakes | [`spot_the_mistakes.md`](spot_the_mistakes.md) |
| Try it for real | [`try_it_for_real.md`](try_it_for_real.md) |
| Evidence plots | [`figures/`](figures) |

```bash
pip install numpy pandas scipy matplotlib        # analysis
python src/clean_tracks.py                        # -> data/clean_tracks.csv, data/tracking_faults.json, figures 01-03
python src/kinematics.py                          # -> results.json, data/events.csv, data/sensitivity.csv, figures 04-05
pip install ultralytics                           # only for "try it for real"
python src/try_it_for_real.py <mixkit_clip.mp4> 0 10   # -> tracker_out/<clip>/
python src/make_screenshot.py <43481 clip.mp4> tracker_out/play-between-two-teams-in-a-soccer-match-43481/tracks.csv 60 71 77
```

**Try it for real, in one line:** with YOLOv8n + ByteTrack, the blue-bib player takes over the maroon player's ID at **3.2 s** of the "Play between two teams" clip, after one box covers both players. See [`try_it_for_real.md`](try_it_for_real.md) and the image below.

![ID switch](figures/06_try_it_for_real_id_switch.jpg)

---

## 1. Rebuilding the paths: where the tracker fails and how I noticed

| # | Failure | When | How I noticed | What I did |
|---|---|---|---|---|
| 1 | **T07 and T09 swap IDs** | 19.0 s (frame 475) | The two players come within 0.19 m, and *both* tracks then "reverse" by 180° in one frame. A constant-velocity prediction matches the swapped IDs 6× better (1.5 m vs 10.0 m error). | Swapped the IDs back from frame 475. The frame is chosen as the smoothest join. |
| 2 | **T11 glitch** (the position becomes random noise for 0.5 s) | 15.0–15.4 s (frames 374–385) | Raw speed reaches **131 m/s**. Points scatter 2–3 m around T11's own path in every direction. They do **not** land on T10: T10 is 2–4 m from most of them and is close (0.46 m) only at frame 380. T10 blocking the view is a possible cause, not a proven one. | Removed those 12 frames and refilled them by interpolation. |
| 3 | **T04 lost** | 6.0–6.7 s (frames 150–167) | 18 frames have no rows in the export. | Filled with a smooth curve (PCHIP). The 5.2 m covered gives a plausible 7 m/s, but what happened inside the gap is unknown. |
| 4 | **Jitter on every track** | whole clip | Taking the second difference of position shows noise of about **7 cm per axis per frame**. Raw frame-to-frame speed swings between 2 and 11 m/s for a player jogging at 5 m/s. | Smoothed before differentiating (see 2). |
| ? | T03 and T10 cross 0.3 m apart (**probably no swap, medium confidence**) | 17.0 s | The prediction test leans slightly toward "kept" (3.0 vs 3.7 m error). A second test ([`check_t03_t10.py`](src/check_t03_t10.py)) measures the movement each story would require: "labels kept" needs **30% less total effort** than the best possible swap. T03's hairpin turn peaks at 24.7 m/s², similar to other players' sharp turns with nobody nearby (T04 27.8, T05 24.7). So the turn is not a sign of a swap. | Kept the IDs. There is no video of this session, so this cannot be confirmed; it would be the first moment to check if footage existed. |

The checks are automatic, not hand-picked. [`clean_tracks.py`](src/clean_tracks.py) tests **every** pair of players that comes within 1 m (7 crossings) and only swaps where the evidence is strong. For example, T01 and T04 cross at 0.14 m, the swap test says to keep the IDs, and they are kept. After cleaning, the fastest frame-to-frame step drops from 131 m/s to 15.7 m/s; what is left is jitter, which smoothing removes. The smoothed top speed in the clip is 8.2 m/s.

Evidence: [`figures/02_swap_T07_T09.png`](figures/02_swap_T07_T09.png), [`03_glitch_T11.png`](figures/03_glitch_T11.png), [`03_gap_T04.png`](figures/03_gap_T04.png), [`01_paths_raw_vs_clean.png`](figures/01_paths_raw_vs_clean.png).

## 2. Hard speed-ups and slow-downs

**Method:**
- Smoothing: a Savitzky–Golay filter over **17 frames (0.68 s)**, order 2, giving speed.
- Acceleration: the change in speed along the direction of travel (dv/dt).
- **Hard** means |a| ≥ **3 m/s²** sustained for ≥ **0.2 s**. Each continuous period counts once.
- The first and last 8 frames are ignored, because the filter is unreliable at the edges.

**Why these settings:**
- I added 7 cm of noise to a simulated player running at a constant 4 m/s. Shorter windows produced *fake* accelerations from noise alone: **8.3 m/s²** with 9 frames and **3.3 m/s²** with 13 frames (95th percentile), both above the threshold. With 17 frames, noise stays below **1.7 m/s²**, well under 3 m/s².
- I first tried a 0.5 s minimum duration, but hard slow-downs in this clip last only 0.2–0.4 s, so 0.5 s threw almost all of them away (2 in total instead of 15).

| Player | Hard speed-ups | Hard slow-downs | Range over settings ↑ / ↓ | Top speed (m/s) | Distance (m) |
|---|---|---|---|---|---|
| T01 | 4 | 2 | 3–4 / 1–4 | 6.7 | 74 |
| T02 | 1 | 0 | 1 / 0–1 | 6.0 | 58 |
| T03 | 2 | 1 | 2 / 1–2 | 6.8 | 73 |
| T04 | 3 | 0 | 3–4 / 0–5 | 7.1 | 86 |
| T05 | 2 | 1 | 1–2 / 0–1 | 4.9 | 42 |
| T06 | 2 | 1 | 2–3 / 1–2 | 6.9 | 74 |
| **T07** | **4** | **4** | 3–5 / 2–7 | 7.7 | **94** |
| T08 | 1 | 2 | 1–2 / 1–2 | 8.2 | 81 |
| T09 | 3 | 2 | 2–4 / 0–5 | 7.7 | 94 |
| T10 | 2 | 0 | 2–3 / 0–2 | 5.8 | 59 |
| T11 | 3 | 2 | 2–4 / 1–4 | 6.7 | 73 |
| T12 | 2 | 0 | 2–3 / 0–4 | 6.6 | 74 |

The "range" column comes from rerunning with windows of 13, 17 and 25 frames and thresholds of 2.5, 3 and 3.5 m/s². **Speed-up counts are robust (±1). Slow-down counts are not**, because decelerations are short and sit close to the threshold. Treat ↓ counts as ±2. In every setting, **T07 is at or near the top for both**. Full grid: [`data/sensitivity.csv`](data/sensitivity.csv). Plots: [`figures/04_speed_accel_all_players.png`](figures/04_speed_accel_all_players.png).

**Why cleaning mattered** ([`data/counts_raw_vs_clean.csv`](data/counts_raw_vs_clean.csv)):
- On the raw data, T09 gets 5↑/3↓ instead of 3↑/2↓, and T11 gets 3↓ instead of 2↓.
- The raw T07 track contains a fake −20.9 m/s² "slow-down" and a fake +15.8 m/s² "speed-up", which are the swap itself. His real braking at 22.2 s is credited to T09.
- T07's total happens to stay 4/4 because two fake events replaced two real ones. *The right total for the wrong reasons.*

## 3. Flagged risky movement: T07 (Yassine) at 22.24 s

At 17.6 s he reaches his top speed for the clip, 7.7 m/s. At **22.24 s** he **brakes from 6.2 to 1.1 m/s**, with a peak of **−6.7 m/s² sustained for 0.7 s**, while curving about 50°. See [`figures/05_risky_T07.png`](figures/05_risky_T07.png).

**Why it is risky:**
- Hamstring strains happen mostly during sprinting and hard braking. This moment combines both: his fastest run of the clip, followed by the **biggest speed drop (5.1 m/s)** and the **longest hard braking (0.72 s)** of any player.
- It comes right after his longest, fastest run, so the muscle has just been working hard. (We can't claim fatigue: we don't know where these 25 s fall in the whole session.)
- It is in a player with **two right-hamstring strains in 6 weeks**. Entry #31 is literally "sprint, end of session", and entry #39 is a re-injury that the register itself questions as "came back too early?".

**Confidence: medium-high.** The track is clean at that moment, and the braking is smooth and sustained over 0.7 s, not a one-frame spike.
- **What I can't tell:** which leg was planted or how the hamstring was actually loaded. Positions from a 2D tracker carry no joint information.
- This event is attributed to T07 **only after the swap is fixed**.

**Why T07 and not the top of my own score.** The script scores every hard slow-down as peak braking × entry speed × turning ([`data/risky_candidates.csv`](data/risky_candidates.csv)). On that score **T07 ranks only 6th of 15**. The score rewards *turning*, which is mainly a knee and ankle risk. The players ranked 2–5 (T08, T05, T01, T11) turn sharply but at only 2.8–5.2 m/s and lose just 2.3–2.9 m/s of speed. For the **hamstring**, the speed lost and how long the braking lasts matter more, and on both T07's event is first. It also matches the injury the register points to. The choice is a judgement, and this is the reasoning behind it.

**Did anything change after the braking?** In the 1.9 s left before the clip ends, T07 never stops (slowest 1.1 m/s). He moves at 1.85 m/s on average, close to his usual easy jog (2.2 m/s) and in the middle of his teammates at the same moment (1.4–3.8 m/s). He is speeding up again at the very end. So there is **no sign of an injury**, but 1.9 s is too short to be sure. A limp or a guarded stride would not show in centre-of-body positions with 7 cm of noise.

**Runner-up (lower confidence):** T03 at 17.1 s makes a hairpin cut at the touchline at about 6 m/s, turning about 105°. Its smoothed braking peak of −11.7 m/s² is the largest in the clip, which mainly means knee and ankle load. I trust the number less for two reasons:
- Smoothing through a sharp turn cuts the corner, which exaggerates the braking.
- It happens 0.1 s after T03 passes 0.3 m from T10.

## 4. Decision log

**What I did first, and why.**
- I plotted raw speed per track before computing anything. The brief said "the tracker is not perfect", and every result depends on positions. A 131 m/s point, a 0.7 s hole and two players "bouncing off" each other were visible in minutes.
- I fixed those before counting anything, because acceleration (the second derivative) amplifies every position error.
- Then I measured the jitter (7 cm) and *simulated* its effect to choose the smoothing window. I did this instead of picking a window by eye, which would have quietly created or removed events.

**Choices I made.**
- The threshold is 3 m/s², a common hard-acceleration threshold in GPS and tracking work.
- The minimum duration is 0.2 s, not 0.5 s: decelerations here are short, and 0.5 s deleted almost all of them.
- I report the count ranges rather than pretending the numbers are exact.
- I flagged T07 rather than the numerically larger T03 event. T07's event is cleaner, and it matches the injury mechanism in the club's own register, so it is the one the board can act on.

**What I left out.**
- **Matching the tracks to the video:** we have no video of this exact session.
- **Lateral (sideways) acceleration and change-of-direction load:** I used heading change only to score risk.
- **Metabolic power and fatigue models.**
- **Cases 2–5 in `output_formats.json`** (tennis, rugby, basketball, running): no data was provided for them.

**What I would do next.**
1. **Ask the club for the session's video**, and check the 3 doubtful moments on it: 15.0 s, 17.0 s and 19.0 s. The Mixkit clips are different games, so they can't be used for this.
2. **Track this over weeks, not 25 s.** For T07, follow high-speed running, the number of hard slow-downs, and the acute:chronic ratio (last week vs the 4-week average), and compare them with his pre-injury baseline.
3. **For the board, as a plan rather than a list:**
   - a hamstring return-to-play rule: back only when sprint and braking exposure reach the pre-injury level, as a gradual build;
   - Nordic hamstring exercises for the football squad;
   - a weekly flag when anyone's hard-braking count jumps more than 30%.
   - Football has the most entries on the register (14 of 41), so this is where a tracking-based approach pays off first.
4. **Make the tracker part reliable:** a confidence score per track, with automatic swap and glitch detection before any metric reaches a coach.

## 5. Score guess and AI use

**My score guess: 15 / 20.** Result 4, Thinking 4, Honesty 4, Craft 3. The main risks are that the slow-down counts depend on my settings, and that I have no ground truth or video for this session to confirm the fixes.

**Did you use AI?** Yes. I worked with Claude (an AI assistant) to write the code and draft the text. I checked the plots and numbers and made the decisions on the method and the risky-move choice.
