# Offside line

Tap the pitch lines, the attacker's foot and the last defender's foot on a picture or a video. The page
answers **offside**, **not offside**, or **too close to call from this shot**, with the margin of error.

Everything runs inside the browser: the Python checks on Pyodide, and YOLO11 on ONNX Runtime Web.
There is no server, and no picture leaves the visitor's device.

## How it works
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

## Measured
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

The margin is about 1.15 m because that camera is far away. With a simulated camera in front of the
penalty area it is about 17 cm; this has not been measured on real TV footage yet.

One tap found the whole line, within 20 cm at both ends, in 60 of 60 tries for the penalty area, 51 of
60 for the 6-yard line and 45 of 60 for the goal line (same match, taps wrong by about 3 pixels). Most of the
others were 20 to 50 cm off at one end; some goal line taps caught the goal itself.

**Known limits:** a line marked 3 m away from the right one passed unnoticed in 3 of 60 tries. YOLO
missed roughly 5 to 8 of about 250 players, counted by eye, mostly behind another player. One camera
is not a replacement for VAR.

## Files
- `etv/offside.py`: the geometry
- `etv/paint.py`: moves a line onto the paint
- `etv/referee.py`: the checks and the final answer
- `etv/people.py`: what goes into YOLO and what comes out
- `etv/bridge.py`, `worker.js`, `engine.js`: Python and YOLO inside the browser
- `index.html`: the page

Run it with any static file server that sends the headers in `vercel.json`.

## Credits and licence
AGPL-3.0 (see `LICENSE`), as required by [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics),
whose `yolo11n` weights are included as `yolo11n.onnx`. The example shot is from SoccerTrack v2
(Scott et al., CC BY 4.0), cropped and corrected for the lens.
