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

# Fitted logistic model, one (weight, mean, scale) row per feature,
# intercept first. Feature order: log_late, growth, slope, jump,
# fav, sess, log_age, log_visits, log_proj, req_mult, n_act,
# up_frac, late_xyoung, nclip, y2_drift, y4_drift. Trained l2 = 0.5
# on the 12 public practice snapshots.
INTERCEPT = -6.389953300385701
MODEL = [
    (0.3845480799008028, 4.610355496638777, 1.474064015906736),
    (0.5075635758101611, 0.09934165007198659, 0.6471870146574453),
    (0.6961876996963062, 0.004172546009123503, 0.05004904892403199),
    (0.19600301250522956, 0.18363049025287928, 0.6306781902784788),
    (0.4725311420929757, 0.05138678707290292, 0.026867568259224425),
    (0.594539215593528, 12.732774193548396, 5.646227121028627),
    (-0.004841384939513134, 3.5727746340272803, 1.5817431165028097),
    (0.5408654539365203, 8.06029058782559, 1.3149902108839395),
    (0.8620797554877311, -3.2838921837796535, 1.755309373712073),
    (-0.29062894634172515, 3.4666506888807147, 1.5456659729427544),
    (0.1274306560839112, 11.931612903225806, 4.027759935096761),
    (0.08624229578122188, 0.46250303459980846, 0.19240440091791752),
    (0.06782135982263099, 0.7401334268604716, 1.9725970147839018),
    (-0.537896128487465, 0.2589247311827957, 0.8249150665081768),
    (0.12933088170763726, -0.00021464767327327035, 0.004702361359588743),
    (0.4716679332365878, -0.0005152887914114018, 0.007085382291744282),
]

# Week kinds: (name, centroid in standardised week-feature space,
# picks). Week features: median slope (established), median slope
# (eligible), share of positive slopes, drift (all), drift
# (established). Standardised by WMEAN / WSCALE below.
WMEAN = [-0.00284911668740778, 0.019689758930191575, 0.581783952702623,
         0.2373399464544328, 0.08644156732062262]
WSCALE = [0.019873385159479295, 0.02314861760504783, 0.10007370186722798,
          0.20965694378364455, 0.15942682202539002]
WEEKS = [
    ("none", [-1.2705477789762136, -1.0878239086297279, -1.147010162521391, -1.0152759690984896, -1.031063464307901], 0),
    ("quiet", [-0.37222353443079603, -0.71206982121388, -0.6650083589379777, -0.2892890264986921, -0.02941630206965552], 3),
    ("normal", [0.22584608811799142, 0.3961480822737182, 0.46439243740120223, -0.06200690308236204, -0.22870666860636116], 6),
    ("viral", [1.4169252252890183, 1.403745647569889, 1.3476260840581709, 1.3665718986795443, 1.2891864349839168], 10),
]


def med(vals):
    """Median of a list (0.0 when empty)."""
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def lslope(seq):
    """Least-squares slope of log1p(values) against the day index."""
    n = len(seq)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = []
    for v in seq:
        ys.append(math.log1p(float(v)))
    xm = 0.0
    for x in xs:
        xm += x
    xm /= n
    ym = 0.0
    for y in ys:
        ym += y
    ym /= n
    den = 0.0
    for x in xs:
        den += (x - xm) ** 2
    if den <= 0:
        return 0.0
    num = 0.0
    for x, y in zip(xs, ys):
        num += (x - xm) * (y - ym)
    return num / den


def despike(seq):
    """Replace one-day spikes (>4x the median of the prior nonzero
    days) with that median. Returns the cleaned series and how many
    days were clipped."""
    out = list(seq)
    nclip = 0
    for t in range(len(seq)):
        prev = []
        for v in seq[max(0, t - 7):t]:
            if v > 0:
                prev.append(v)
        if not prev:
            continue
        base = med(prev)
        if base > 0 and seq[t] > 4 * base:
            out[t] = base
            nclip += 1
    return out, nclip


def platform(games):
    """Five platform-drift features for the whole snapshot."""
    elig = []
    est = []
    for g in games:
        if g["visits"] < 25000:
            elig.append(g)
        else:
            est.append(g)
    n = len(games[0]["daily_visits"]) if games else 0
    half = max(1, n // 2)

    def drift(group):
        if not group:
            return 0.0
        first = 0
        second = 0
        for g in group:
            first += sum(g["daily_visits"][:half])
            second += sum(g["daily_visits"][half:])
        return (second - first) / first if first > 0 else 0.0

    se = []
    for g in elig:
        se.append(lslope(g["daily_visits"][-7:]))
    ss = []
    for g in est:
        ss.append(lslope(g["daily_visits"][-7:]))
    npos = 0
    for s in se:
        if s > 0:
            npos += 1
    pos = npos / len(se) if se else 0.0
    return [med(ss), med(se), pos, drift(games), drift(est)]


def kind_of(feats):
    """Nearest-centroid week kind and its pick count; ties resolve
    to the earlier kind."""
    z = []
    for f, m, s in zip(feats, WMEAN, WSCALE):
        z.append((f - m) / s)
    best = WEEKS[0][0]
    bestn = WEEKS[0][2]
    bestd = None
    for name, centre, npick in WEEKS:
        d = 0.0
        for a, b in zip(z, centre):
            d += (a - b) ** 2
        if bestd is None or d < bestd:
            bestd = d
            best = name
            bestn = npick
    return best, bestn


def features(game, drift):
    """Sixteen features for one eligible game, in MODEL order."""
    daily = game["daily_visits"]
    visits = game["visits"]
    clean, nclip = despike(daily)
    act = []
    for v in clean:
        if v > 0:
            act.append(v)
    nact = len(act)
    late = med(act[-3:]) if act else 0.0

    half = len(act) // 2
    first = med(act[:half]) if half >= 1 else 0.0
    second = med(act[half:]) if act[half:] else 0.0
    growth = math.log((second + 10.0) / (first + 10.0))

    idx = []
    for i, v in enumerate(clean):
        if v > 0:
            idx.append(i)
    if len(idx) >= 2:
        ys = []
        xs = []
        for i in idx:
            ys.append(math.log1p(float(clean[i])))
            xs.append(float(i))
        xm = 0.0
        for x in xs:
            xm += x
        xm /= len(xs)
        ym = 0.0
        for y in ys:
            ym += y
        ym /= len(ys)
        den = 0.0
        for x in xs:
            den += (x - xm) ** 2
        if den > 0:
            num = 0.0
            for x, y in zip(xs, ys):
                num += (x - xm) * (y - ym)
            raw = num / den
        else:
            raw = 0.0
    else:
        raw = 0.0
    slope = raw * nact / (nact + 5.0)
    if slope > 0.5:
        slope = 0.5
    elif slope < -0.5:
        slope = -0.5

    nraw = 0
    for v in daily:
        if v > 0:
            nraw += 1
    if nraw >= 8:
        base = med(daily[:12])
        jump = math.log((sum(daily[-2:]) / 2.0 + 10.0) / (base + 10.0))
    else:
        jump = 0.0

    fav = game["favorites"] / max(1, visits)
    if fav > 0.11:
        fav = 0.11
    sess = game["avg_session_min"]
    if sess > 20.0:
        sess = 20.0

    rate = raw * nact / (nact + 8.0)
    if rate > 0.15:
        rate = 0.15
    elif rate < -0.02:
        rate = -0.02
    if abs(rate) < 1e-6:
        proj = late * 30.0
    else:
        proj = late * ((1.0 + rate) ** 30 - 1.0) / rate * (1.0 + rate)
    gap = 100000 - visits
    if gap < 1:
        gap = 1
    lproj = math.log(max(1e-6, proj / gap))
    req = math.log(gap / 30.0 / max(1.0, late))

    if len(act) >= 2:
        ups = 0
        for i in range(len(act) - 1):
            if act[i + 1] > act[i]:
                ups += 1
        up = ups / (len(act) - 1)
    else:
        up = 0.0

    young = 1.0 if nact <= 4 else 0.0
    out = []
    out.append(math.log1p(late))
    out.append(growth)
    out.append(slope)
    out.append(jump)
    out.append(fav)
    out.append(sess)
    out.append(math.log(max(1, game["days_since_release"])))
    out.append(math.log1p(visits))
    out.append(lproj)
    out.append(req)
    out.append(float(nact))
    out.append(up)
    out.append(math.log1p(late) * young)
    out.append(float(nclip))
    out.append((1.0 if nact <= 2 else 0.0) * drift)
    out.append(young * drift)
    return out


def p_out(feats):
    """Logistic P(breakout) from the sixteen standardised features."""
    z = INTERCEPT
    for (w, m, s), x in zip(MODEL, feats):
        z += w * (x - m) / s
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def pick(snapshot):
    """Ranked shortlist (at most ten ids) for one snapshot."""
    games = snapshot["games"]
    elig = []
    for g in games:
        if g["visits"] < 25000:
            elig.append(g)
    if not elig:
        return []
    wk = platform(games)
    drift = wk[0]
    scored = []
    for g in elig:
        scored.append((p_out(features(g, drift)), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    total = 0.0
    for p, _ in scored:
        total += p

    if len(elig) <= 10:
        picks = []
        for p, gid in scored:
            if p >= 0.15:
                picks.append(gid)
        if not picks and scored and scored[0][0] >= 0.3:
            picks = [scored[0][1]]
        return picks[:10]

    kind, npick = kind_of(wk)
    if kind == "none":
        if scored and scored[0][0] >= 0.5:
            return [scored[0][1]]
        return []
    count = 10 if total >= 8.0 else npick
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
