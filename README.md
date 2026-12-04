# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within the next 30 days.

## How it works

For each eligible game, `main.py` fits the log-linear growth slope of its
daily visits, projects the next 30 days as a geometric series from a
spike-proof recent level (median of the last 3 days), and compares the
projection with the visits still needed to reach 100,000. One-day spikes
(a single-day jump of 3x or more — never seen before a breakout in the
practice data), fading trends, release age, favorites share, session
length, and launch-ramp shape adjust the score. Week strength is read
from the platform itself (share of games still growing, overall drift):
strong weeks get up to 10 picks, weak weeks only a few, and a week that
looks like a no-breakout week yields an empty list — the only passing
answer there.

Python 3.13, standard library only, fully deterministic, no network.

## Run locally

```sh
INPUT_DIR=/path/to/dir/with/case.in OUTPUT_DIR=/tmp/out python3 main.py
# writes /tmp/out/<case>.out  as  {"ranked": ["g123", ...]}
```

The grader runs it as `python3 main.py` with no arguments, reading the
single `*.in` file from `/input` and writing `<id>.out` to `/output`.
