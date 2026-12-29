# Offside line

Add a picture or a video and tap the attacker. The page finds the pitch, the two teams and the last
defender by itself, and answers **offside**, **not offside**, or **too close to call from this shot**, with
the margin of error.

Everything runs inside the browser: the Python checks on Pyodide, and YOLO11 on ONNX Runtime Web.
There is no server, and no picture leaves the visitor's device.

## How it works
1. **Paint.** Long thin filters at 18 angles find bright bars with darker grass on both sides.
2. **Camera.** About 15,000 cameras (zoom, place, direction) are compared with that paint: the drawn
   pitch must lie on the paint and the paint on the drawn pitch. The best are improved with
   Levenberg-Marquardt. The result is drawn over the picture, so a wrong one is seen at once, and the
   page says so when no camera fits.
3. **Teams.** YOLO finds the players, and their shirts are put into two groups; an odd shirt in the
   penalty area is the goalkeeper. The user can choose another defender.
4. **Answer.** The gap is computed 4000 times with other cameras that also fit the paint, and other
   places of the arm and the foot in the player's box. A side is named only when 99% agree.

### Measured
70 pictures made from one match (118575 of SoccerTrack v2) that were not used for any setting, 40 of them
turned to the usual places of TV cameras. The page accepted 51 and said "pitch not found" for 19. All of
the accepted ones were in the right place on the pitch. The mistake in the gap between two places was 11 to
12 cm in the middle case. The stated margin held for 96% of the pairs, both from TV places and from
the low camera of the match; in the worst single picture for only 60%, so look at the drawn lines.
Real TV footage: one shot, right against a camera fitted by hand. Teams: checked by eye on five pictures.

## Marking by hand
When the pitch is not found, the lines and feet can be tapped one by one.
1. Lines that are parallel on the pitch meet in one point of the picture (the vanishing point). The
   offside line of a player goes through that point, so the camera does not need calibration.
2. One tap on a line is enough: the page looks for the best direction through the tap, follows the
   paint both ways, and moves the line onto its middle (ridge filter and RANSAC). If there is no
   paint, it says so. Without painted lines, two edges between light and dark grass can be used.
3. YOLO finds everybody nearer to the goal than the marked defender and asks who they are, because
   the offside line belongs to the second-last opponent.
4. With a video, the frames 0.04 s before and after are checked too.
5. The result is computed again for 2000 slightly moved sets of marks. A side is named only when
   99% of them agree.

### Measured by hand marks
One match (118575 of SoccerTrack v2, first half), both penalty areas, straightened pictures 1920
pixels wide, three lines on the paint, marks wrong by about 2 pixels, 60 tries per row. The two
spots compared are computed, not real players.

| True gap | Right | Wrong | Too close to call |
|---|---|---|---|
| 10 cm | 0 | 1 | 59 |
| 30 cm | 1 | 0 | 59 |
| 50 cm | 8 | 0 | 52 |
| 1 m | 16 | 0 | 44 |
| 2 m | 43 | 0 | 17 |
| 3 m | 59 | 0 | 1 |

The margin is about 1.15 m because that camera is far away, and the true gap was inside it in 56 of 60
tries. It has not been measured on real TV footage yet.

One tap found the whole line, within 20 cm at both ends, in 60 of 60 tries for the penalty area, 51 of
60 for the 6-yard line and 45 of 60 for the goal line (same match, taps wrong by about 3 pixels). Most of the
others were 20 to 50 cm off at one end; some goal line taps caught the goal itself.

**Known limits:** a line marked 3 m away from the right one passed unnoticed in 3 of 60 tries. YOLO
missed roughly 5 to 8 of about 250 players, counted by eye, mostly behind another player. One camera
is not a replacement for VAR.

## Files
- `match_vision/pitch.py`: the sizes and lines of a pitch
- `match_vision/offside/camera.py`: finds the pitch and the camera
- `match_vision/offside/scene.py`: teams, last defender, and the answer after one tap
- `match_vision/offside/marks.py`: the geometry of the marks by hand
- `match_vision/offside/paint.py`: moves a line onto the paint
- `match_vision/offside/referee.py`: the checks and the final answer
- `match_vision/detection/onnx.py`: what goes into YOLO and what comes out
- `match_vision/bridge.py`, `worker.js`, `engine.js`: Python and YOLO inside the browser
- `index.html`: the page

Run it with any static file server that sends the headers in `vercel.json`.

## Credits and licence
AGPL-3.0 (see `LICENSE`), as required by [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics),
whose `yolo11n` weights are included as `yolo11n.onnx`. The example shot is from SoccerTrack v2
(Scott et al., CC BY 4.0), cropped and corrected for the lens.
