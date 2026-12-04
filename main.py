#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) from INPUT_DIR (default /input), ranks the
eligible games (< 25,000 visits) most likely to pass 100,000 visits
within the next 30 days, and writes {"ranked": [...]} to OUTPUT_DIR
(default /output) under the same case id.

Method (fitted on the 12 public practice snapshots):
  * For each game, fit the log-linear growth slope of its daily visits
    over the recent window and project its next-30-day visits as a
    geometric series from a robust recent level (median of the last
    3 days). The ratio projected / required is the core score.
  * One-day spikes are the main trap: no breakout in the practice data
    ever had a single-day jump of 3x or more, so such games are
    crushed; a fading recent trend (last-3 median below the previous
    4 days) and a spiky last week are penalised too.
  * Staying power (favorites share, session length), release age
    (15-40 days is the sweet spot) and a launch ramp check for games
    with only a few days of history adjust the score.
  * Week strength is read from the platform itself (share of games
    still growing, overall drift): strong weeks get up to 10 picks,
    weak weeks only a few, and a week that looks like a no-breakout
    week (drift down, almost nothing growing, no standout game)
    yields an empty list, which is the only passing answer there.

Deterministic: pure arithmetic, no randomness, no clock, no I/O
besides the snapshot. Standard library only.
"""

import json
import math
import os
import statistics

ELIGIBLE_MAX = 25000
TARGET = 100000
DAYS = 30

# --- fitted constants (see module docstring) ---
S_LAUNCH = 0.12        # assumed log/day slope for a 1-2 day old game
R_MAX = 1.13           # cap on the daily growth factor
PERSIST = 0.7          # growth is assumed to partly decay over 30 days
ACC_LO, ACC_MID, ACC_HI = 0.05, 0.4, 1.25
SPK_HI, SPK_MID, SPK_SWEET = 0.2, 0.6, 1.3
JUMP_HI = 0.02
AGE_OLD, AGE_MIDOLD, AGE_PRIME, AGE_NEW = 0.3, 0.8, 1.3, 0.7
A_FAV, A_SESS = 2.0, 0.3
RAMP_FLAT, RAMP_MID = 0.4, 0.7
T_PICK, T_PICK_WEAK = 0.5, 0.9
NONE_DRIFT, NONE_FRAC, NONE_TOP = 1.09, 0.17, 2.6


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def _log_slope(values):
    """OLS slope of log(v + 1) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _launch_mults(frac_growing):
    """How much to trust 1-2 day launches / 3-4 day ramps, by week."""
    if frac_growing < 0.15:
        return 0.20, 0.55
    if frac_growing < 0.22:
        return 0.45, 0.70
    if frac_growing < 0.27:
        return 0.70, 0.85
    return 1.0, 1.0


def _game_score(game, launch_mult, short_mult):
    daily = list(game.get("daily_visits") or [])
    visits = game.get("visits", 0)
    required = TARGET - visits
    if required <= 0 or not daily:
        return 0.0
    nonzero = [i for i, v in enumerate(daily) if v > 0]
    if not nonzero:
        return 0.0
    span = daily[nonzero[0]:]
    m = len(span)

    # Recent level: median of the last 3 days (spike-proof).
    level = _median(span[-3:])
    # Recent trend: log-linear slope over the last week, blended with
    # the slope over the whole active span for stability.
    recent = span[-7:] if m >= 7 else span
    slope = 0.6 * _log_slope(recent) + 0.4 * _log_slope(span)
    # Deceleration: last-3 median vs the 4 days before them.
    prev = span[-7:-3] if m >= 7 else span[:-3]
    prev_med = _median(prev)
    accel = _median(span[-3:]) / prev_med if prev_med > 0 else 9.9
    # Last-week spikiness and the largest single-day jump.
    last7 = daily[-7:]
    last7_med = _median(last7)
    spike7 = max(last7) / last7_med if last7_med > 0 else None
    jump = 0.0
    for k in range(1, len(nonzero)):
        i = nonzero[k]
        if i - 1 == nonzero[k - 1] and daily[i - 1] >= 10:
            jump = max(jump, daily[i] / daily[i - 1])

    is_launch = m <= 2
    if is_launch:
        slope = S_LAUNCH
        level = span[-1]
        accel = 9.9
        spike7 = None
        jump = 0.0

    # Project 30 days as a geometric series from the recent level.
    r = math.exp(min(max(slope, math.log(0.95)), math.log(R_MAX)))
    r_eff = 1.0 + (r - 1.0) * PERSIST
    if abs(r_eff - 1.0) < 1e-9:
        projected = 30.0 * level
    else:
        projected = level * (r_eff ** DAYS - 1.0) / (r_eff - 1.0)
    score = projected / required

    # A single-day jump of 3x or more never preceded a breakout.
    if jump >= 3.0:
        score *= JUMP_HI
    # Fading games: recent days below the days before them.
    if accel < 0.7:
        score *= ACC_LO
    elif accel < 0.95:
        score *= ACC_MID
    elif accel >= 1.4:
        score *= ACC_HI
    # Spiky last week: a moderate max/median is healthy growth,
    # a wild one is a spike that fades.
    if spike7 is not None:
        if spike7 >= 3.5:
            score *= SPK_HI
        elif spike7 >= 2.5:
            score *= SPK_MID
        elif spike7 >= 2.0:
            score *= SPK_SWEET
    # Release age: 15-40 days is the sustained-growth sweet spot.
    days = game.get("days_since_release", 0)
    if days >= 100:
        score *= AGE_OLD
    elif days >= 40:
        score *= AGE_MIDOLD
    elif days >= 15:
        score *= AGE_PRIME
    elif days < 5:
        score *= AGE_NEW
    # Staying power: favorites share and session length.
    fav = game.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = min(game.get("avg_session_min", 10.0), 30.0)
    score *= 1.0 + A_FAV * (fav - 0.05)
    score *= 1.0 + A_SESS * (sess - 12.0) / 20.0
    # Short history: trust launches less in weak weeks, and distrust
    # a launch that starts high and stays flat (a spike, not a ramp).
    if is_launch:
        score *= launch_mult
    elif m <= 4:
        score *= short_mult
    if m <= 4 and span[0] > 0:
        ramp = span[-1] / span[0]
        if ramp < 1.25:
            score *= RAMP_FLAT
        elif ramp < 1.45:
            score *= RAMP_MID
    return score


def _week_stats(games):
    """Share of eligible games still growing + platform-wide drift."""
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    slopes = []
    for game in eligible:
        daily = list(game.get("daily_visits") or [])
        nonzero = [i for i, v in enumerate(daily) if v > 0]
        if not nonzero:
            continue
        span = daily[nonzero[0]:]
        slopes.append(_log_slope(span[-7:] if len(span) >= 7 else span))
    frac = sum(1 for s in slopes if s > 0.08) / len(slopes) if slopes else 0.0
    # Platform drift: second half of each series vs its first half.
    # (Split by length, so 7-day example series work the same way.)
    first = 0
    last = 0
    for g in games:
        daily = list(g.get("daily_visits") or [])
        half = len(daily) // 2
        first += sum(daily[:half])
        last += sum(daily[half:])
    drift = last / first if first else 0.0
    return frac, drift


def rank(snapshot):
    games = snapshot.get("games", [])
    frac, drift = _week_stats(games)
    launch_mult, short_mult = _launch_mults(frac)
    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_MAX:
            continue
        s = _game_score(game, launch_mult, short_mult)
        scored.append((s, game["id"]))
    # Deterministic order: score desc, then id asc as tie-break.
    scored.sort(key=lambda t: (-t[0], t[1]))
    top = scored[0][0] if scored else 0.0
    # No-breakout week: weak drift, almost nothing growing, and no
    # standout game -> the only passing answer is the empty list.
    if drift < NONE_DRIFT and frac < NONE_FRAC and top < NONE_TOP:
        return []
    if frac >= 0.27:
        kmax, threshold = 10, T_PICK
    elif frac >= 0.22:
        kmax, threshold = 6, T_PICK
    elif frac >= 0.12:
        kmax, threshold = 3, T_PICK
    else:
        kmax, threshold = 2, T_PICK_WEAK
    return [gid for s, gid in scored if s >= threshold][:kmax]


def main():
    input_dir = os.environ.get("INPUT_DIR", "/input")
    output_dir = os.environ.get("OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    if not names:
        return
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(input_dir, name), "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank(snapshot)
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, case_id + ".out"), "w",
              encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
