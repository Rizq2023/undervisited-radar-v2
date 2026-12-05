"""Quiet Meridian v2 — compact Undervisited Radar forecaster.

Reads a snapshot ($MAKEFUN_INPUT_DIR/<id>.in), writes the ranked
shortlist ($MAKEFUN_OUTPUT_DIR/<id>.out): eligible games (<25k
visits) likeliest to pass 100k visits in 30 days. A 16-feature
logistic model scores each game on P(breakout | speed + staying
power); the week kind (none / quiet / normal / viral) comes from
platform drift by nearest centroid, and the pick count follows the
kind (0 / 3 / 6 / 10). One-day spikes are clipped first. Pure
standard library, fully deterministic.
"""

import json
import math
import os

# Fitted logistic model (l2 = 0.5, trained on the 12 public practice
# snapshots). Feature order: log_late, growth, slope, jump, fav, sess,
# log_age, log_visits, log_proj, req_mult, n_act, up_frac,
# late_xyoung, nclip, y2_drift, y4_drift.
BETA = [-6.389953300385701, 0.3845480799008028, 0.5075635758101611,
        0.6961876996963062, 0.19600301250522956, 0.4725311420929757,
        0.594539215593528, -0.004841384939513134, 0.5408654539365203,
        0.8620797554877311, -0.29062894634172515, 0.1274306560839112,
        0.08624229578122188, 0.06782135982263099, -0.537896128487465,
        0.12933088170763726, 0.4716679332365878]
MEAN = [4.610355496638777, 0.09934165007198659, 0.004172546009123503,
        0.18363049025287928, 0.05138678707290292, 12.732774193548396,
        3.5727746340272803, 8.06029058782559, -3.2838921837796535,
        3.4666506888807147, 11.931612903225806, 0.46250303459980846,
        0.7401334268604716, 0.2589247311827957, -0.00021464767327327035,
        -0.0005152887914114018]
SCALE = [1.474064015906736, 0.6471870146574453, 0.05004904892403199,
         0.6306781902784788, 0.026867568259224425, 5.646227121028627,
         1.5817431165028097, 1.3149902108839395, 1.755309373712073,
         1.5456659729427544, 4.027759935096761, 0.19240440091791752,
         1.9725970147839018, 0.8249150665081768, 0.004702361359588743,
         0.007085382291744282]

# Week-kind centroids (standardised week features, same 12 snapshots).
# Week features: median slope (established), median slope (eligible),
# share of positive slopes, drift (all), drift (established).
WMEAN = [-0.00284911668740778, 0.019689758930191575, 0.581783952702623,
         0.2373399464544328, 0.08644156732062262]
WSCALE = [0.019873385159479295, 0.02314861760504783, 0.10007370186722798,
          0.20965694378364455, 0.15942682202539002]
CENTRE = {
    "none": [-1.2705477789762136, -1.0878239086297279, -1.147010162521391, -1.0152759690984896, -1.031063464307901],
    "quiet": [-0.37222353443079603, -0.71206982121388, -0.6650083589379777, -0.2892890264986921, -0.02941630206965552],
    "normal": [0.22584608811799142, 0.3961480822737182, 0.46439243740120223, -0.06200690308236204, -0.22870666860636116],
    "viral": [1.4169252252890183, 1.403745647569889, 1.3476260840581709, 1.3665718986795443, 1.2891864349839168],
}
KINDS = ["none", "quiet", "normal", "viral"]
TAKE = {"none": 0, "quiet": 3, "normal": 6, "viral": 10}


def mid(vals):
    """Median of a list (0.0 when empty)."""
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def lslope(seq):
    """Least-squares slope of log1p(values) against the day index."""
    n = len(seq)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log1p(float(v)) for v in seq]
    xm = sum(xs) / n
    ym = sum(ys) / n
    den = sum((x - xm) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def despike(seq):
    """Replace one-day spikes (>4x the median of the prior nonzero
    days) with that median. Returns the cleaned series and how many
    days were clipped."""
    out = list(seq)
    nclip = 0
    for t in range(len(seq)):
        prev = [v for v in seq[max(0, t - 7):t] if v > 0]
        if not prev:
            continue
        base = mid(prev)
        if base > 0 and seq[t] > 4 * base:
            out[t] = base
            nclip += 1
    return out, nclip


def platform(games):
    """Five platform-drift features for the whole snapshot."""
    elig = [g for g in games if g["visits"] < 25000]
    est = [g for g in games if g["visits"] >= 25000]
    n = len(games[0]["daily_visits"]) if games else 0
    half = max(1, n // 2)

    def drift(group):
        if not group:
            return 0.0
        first = sum(sum(g["daily_visits"][:half]) for g in group)
        second = sum(sum(g["daily_visits"][half:]) for g in group)
        return (second - first) / first if first > 0 else 0.0

    se = [lslope(g["daily_visits"][-7:]) for g in elig]
    ss = [lslope(g["daily_visits"][-7:]) for g in est]
    pos = sum(1 for s in se if s > 0) / len(se) if se else 0.0
    return [mid(ss), mid(se), pos, drift(games), drift(est)]


def kind_of(feats):
    """Nearest-centroid week kind; ties resolve to the earlier kind."""
    z = [(f - m) / s for f, m, s in zip(feats, WMEAN, WSCALE)]
    best = KINDS[0]
    bestd = None
    for k in KINDS:
        d = sum((a - b) ** 2 for a, b in zip(z, CENTRE[k]))
        if bestd is None or d < bestd:
            bestd = d
            best = k
    return best


def features(game, drift):
    """Sixteen features for one eligible game."""
    daily = game["daily_visits"]
    visits = game["visits"]
    clean, nclip = despike(daily)
    act = [v for v in clean if v > 0]
    nact = len(act)
    late = mid(act[-3:]) if act else 0.0

    half = len(act) // 2
    first = mid(act[:half]) if half >= 1 else 0.0
    second = mid(act[half:]) if act[half:] else 0.0
    growth = math.log((second + 10.0) / (first + 10.0))

    idx = [i for i, v in enumerate(clean) if v > 0]
    if len(idx) >= 2:
        ys = [math.log1p(float(clean[i])) for i in idx]
        xs = [float(i) for i in idx]
        xm = sum(xs) / len(xs)
        ym = sum(ys) / len(ys)
        den = sum((x - xm) ** 2 for x in xs)
        raw = (sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den
               if den > 0 else 0.0)
    else:
        raw = 0.0
    slope = min(0.5, max(-0.5, raw * nact / (nact + 5.0)))

    nraw = sum(1 for v in daily if v > 0)
    if nraw >= 8:
        base = mid(daily[:12])
        jump = math.log((sum(daily[-2:]) / 2.0 + 10.0) / (base + 10.0))
    else:
        jump = 0.0

    fav = min(0.11, game["favorites"] / max(1, visits))
    sess = min(20.0, game["avg_session_min"])

    rate = min(0.15, max(-0.02, raw * nact / (nact + 8.0)))
    if abs(rate) < 1e-6:
        proj = late * 30.0
    else:
        proj = late * ((1.0 + rate) ** 30 - 1.0) / rate * (1.0 + rate)
    gap = max(1, 100000 - visits)
    lproj = math.log(max(1e-6, proj / gap))
    req = math.log(gap / 30.0 / max(1.0, late))

    if len(act) >= 2:
        up = (sum(1 for i in range(len(act) - 1)
                   if act[i + 1] > act[i]) / (len(act) - 1))
    else:
        up = 0.0

    young = 1.0 if nact <= 4 else 0.0
    return [
        math.log1p(late),
        growth,
        slope,
        jump,
        fav,
        sess,
        math.log(max(1, game["days_since_release"])),
        math.log1p(visits),
        lproj,
        req,
        float(nact),
        up,
        math.log1p(late) * young,
        float(nclip),
        (1.0 if nact <= 2 else 0.0) * drift,
        young * drift,
    ]


def p_out(feats):
    """Logistic P(breakout) from the sixteen standardised features."""
    z = BETA[0]
    for w, x, m, s in zip(BETA[1:], feats, MEAN, SCALE):
        z += w * (x - m) / s
    z = min(30.0, max(-30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def pick(snapshot):
    """Ranked shortlist (at most ten ids) for one snapshot."""
    games = snapshot["games"]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    wk = platform(games)
    drift = wk[0]
    scored = sorted(
        ((p_out(features(g, drift)), g["id"]) for g in elig),
        key=lambda t: (-t[0], t[1]),
    )
    total = sum(p for p, _ in scored)

    if len(elig) <= 10:
        picks = [gid for p, gid in scored if p >= 0.15]
        if not picks and scored and scored[0][0] >= 0.3:
            picks = [scored[0][1]]
        return picks[:10]

    kind = kind_of(wk)
    if kind == "none":
        if scored and scored[0][0] >= 0.5:
            return [scored[0][1]]
        return []
    count = 10 if total >= 8.0 else TAKE[kind]
    return [gid for _, gid in scored[:count]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = pick(snapshot)
        with open(os.path.join(out_dir, name[:-3] + ".out"),
                  "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
