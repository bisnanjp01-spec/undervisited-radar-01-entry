"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [game ids]} — the eligible games (visits < 25,000) most likely to
pass 100,000 visits within the 30 days after the snapshot, likeliest first.

Method: gradient-boosted trees (150 rounds, lr 0.1, depth 3, min_leaf 20,
log-loss), three seeds averaged, fitted offline on the 12 public practice
weeks and shipped as trees.json. 27 features per game; the strongest signal
is the log-slope of daily visits over the nonzero run (a slope over 14 days
including zeros is useless — every new launch looks the same). Picks are the
games whose averaged breakout probability is >= 0.30, at most 10; an empty
list is the answer when nothing clears the bar (no-breakout weeks).

Pure standard library, deterministic, no randomness, no wall clock.
Invocation: `python3 main.py` reads every *.in in /input and writes the
matching *.out in /output (one case per run on the grader); with two
arguments it reads argv[1] and writes argv[2]; with no /input it reads
stdin and writes stdout.
"""

import json
import math
import os
import sys

THRESHOLD = 0.30
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
GROWTH_DAYS = 30


def logfit(values):
    """Slope and R^2 of the log-linear fit of log(v + 1) against day index."""
    n = len(values)
    if n < 2:
        return 0.0, 0.0
    ys = [math.log(v + 1.0) for v in values]
    xm = (n - 1) / 2.0
    ym = sum(ys) / n
    den = sum((i - xm) ** 2 for i in range(n))
    if den == 0:
        return 0.0, 0.0
    slope = sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / den
    ss_res = sum((y - (ym + slope * (i - xm))) ** 2 for i, y in enumerate(ys))
    ss_tot = sum((y - ym) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def pstdev(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / n)


def features(game, drift):
    dv = game["daily_visits"]
    nz = [v for v in dv if v > 0]
    nzn = len(nz)
    last3 = sum(dv[-3:]) / 3.0
    last7 = sum(dv[-7:]) / 7.0
    if nzn >= 2:
        sl_nz, r2_nz = logfit(nz)
    else:
        sl_nz, r2_nz = 0.0, 0.0
    sl7, r2_7 = logfit(dv[-7:])
    sl14, r2_14 = logfit(dv)
    if nzn >= 2:
        prev = nz[-4:-1]
        mom = math.log((dv[-1] + 1) / (sum(prev) / max(len(prev), 1) + 1))
    else:
        mom = 0.0
    ratios = [math.log((nz[i] + 1) / (nz[i - 1] + 1)) for i in range(1, len(nz))]
    rstd = pstdev(ratios) if len(ratios) >= 2 else 0.0
    fav = game["favorites"] / max(game["visits"], 1)
    session = game["avg_session_min"] / 20.0
    need = (TARGET_VISITS - game["visits"]) / 30.0
    # Projected total if the nonzero-run growth rate holds for D days, then
    # stays flat; the rate is clipped to [-0.05, 0.35] per day.
    r = min(max(sl_nz, -0.05), 0.35)
    growth = 1.0 + r

    def projected(days):
        total = float(game["visits"])
        for k in range(1, 31):
            total += last3 * (growth ** min(k, days))
        return total

    p10 = projected(10)
    p20 = projected(20)
    p30 = projected(30)
    log_last3 = math.log1p(last3)
    return [
        log_last3,
        math.log1p(last7),
        math.log1p(dv[-1]),
        sl_nz,
        r2_nz,
        sl7,
        r2_7,
        sl14,
        r2_14,
        mom,
        rstd,
        fav,
        session,
        math.log(game["days_since_release"]),
        math.log1p(game["visits"]),
        math.log(last3 / need + 1e-9),
        nzn / 14.0,
        math.log1p(max(dv)),
        math.log1p(median(dv)),
        drift,
        sl_nz * log_last3,
        fav * sl_nz,
        math.log(p10 / 100000.0),
        math.log(p20 / 100000.0),
        math.log(p30 / 100000.0),
        fav * session,
        log_last3 * r2_nz,
    ]


def predict_tree(node, feats):
    while "feat" in node:
        node = node["left"] if feats[node["feat"]] <= node["thr"] else node["right"]
    return node["value"]


def sigmoid(score):
    """Logistic function, overflow-safe for extreme scores."""
    if score <= -30:
        return 0.0
    if score >= 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-score))


def predict(model, feats):
    total = 0.0
    for seed in model["seeds"]:
        score = seed["base"]
        for tree in seed["trees"]:
            score += 0.1 * predict_tree(tree, feats)
        total += sigmoid(score)
    return total / len(model["seeds"])


def rank_snapshot(snapshot, model):
    games = snapshot["games"]
    ineligible = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]
    first7 = sum(sum(g["daily_visits"][:7]) for g in ineligible)
    rest = sum(sum(g["daily_visits"][7:]) for g in ineligible)
    drift = rest / max(first7, 1)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = predict(model, features(g, drift))
        scored.append((p, g["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for p, gid in scored if p >= THRESHOLD][:MAX_PICKS]


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "trees.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_file(in_path, out_path, model):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot, model)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    model = load_model()
    if len(argv) >= 3:
        run_file(argv[1], argv[2], model)
        return 0
    input_dir = "/input"
    output_dir = "/output"
    if os.path.isdir(input_dir):
        names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
        os.makedirs(output_dir, exist_ok=True)
        for name in names:
            run_file(
                os.path.join(input_dir, name),
                os.path.join(output_dir, name[:-3] + ".out"),
                model,
            )
        return 0
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot, model)}))
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
