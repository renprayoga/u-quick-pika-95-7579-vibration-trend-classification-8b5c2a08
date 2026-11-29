"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...days...], "values": [...amplitudes...]}
Writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13 standard library only.

Method (log-space, robust to irregular sampling, floor readings, glitches
and cycles):
  1. Split off low "floor" readings logged while the machine is inactive:
     the largest log-gap whose lower value is still floor-sized (< 0.22),
     so a genuine small step is never mistaken for floor.
  2. Remove isolated glitches (deviate from both neighbours' medians).
  3. Rules A/B on active readings (floor excluded, glitches counted).
  4. Step change-point search in O(n) via prefix sums of log values,
     plus a hinge (flat then linear rise) fit per candidate onset, also
     O(n). Significance by z-score and amplitude.
  5. Shape: spike if the level recovers toward the pre level after a
     clear peak; rise if the post segment keeps climbing (robust slope
     over the post span, or late level above mid-post level); else a
     stable step.
  6. Onset: for a rise, a quadratic hinge (flat, then a quadratic rise)
     fitted in log space with the pre level fixed -- the quadratic post
     segment covers linear, accelerating, two-stage and slowing rises,
     where a plain linear hinge is biased early or late by the shape.
     For step/spike the onset is walked back from the split to where
     the smoothed series first clears half the step (handles ramps and
     steps across gaps).
  7. Rule C: a clear upward departure only at the very end, 2-5 elevated
     readings, observed for < 7 days since the gap midpoint, is
     insufficient_data (restart transients, returns to an earlier high
     regime and lone glitches do not trigger it).
"""

import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

FLOOR_MAX = 0.22      # a floor cluster's top never reaches this value
                        # (dev floors top out at 0.20; active baselines
                        # start at 0.25); a gap whose lower value is at
                        # or above this is a genuine level, not floor
MIN_ACTIVE = 15       # rule A
MIN_SPAN = 14.0       # rule B, days
MIN_PRE = 6           # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0   # confirmed change: pre-onset span, days
MIN_POST = 7          # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0  # confirmed change: post-onset span, days


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def active_mask(values, logs):
    """True for active readings; False for low inactive floor readings."""
    n = len(logs)
    if n == 0:
        return []
    s = sorted(logs)
    # Spread check on the 5th/95th percentiles: floor readings can be
    # under 10% of the series, so p10 would already sit in the active
    # cluster and hide the bimodality.
    p05 = s[int(0.05 * (n - 1))]
    p95 = s[int(0.95 * (n - 1))]
    if p95 - p05 < math.log(3.0):
        return [True] * n
    # Largest log-gap whose lower value is still floor-sized (< FLOOR_MAX),
    # searched over the lower 70% of values so a genuine step or a rise's
    # upper tail is never mistaken for floor. Intermediate values (a
    # floor reading's upper tail, ~0.15-0.20) sit below the gap to the
    # active cluster and are treated as floor with it.
    best_gap = 0.0
    best_i = -1
    lim = max(1, int(0.70 * n))
    for i in range(min(n - 1, lim)):
        if math.exp(s[i]) >= FLOOR_MAX:
            break
        gap = s[i + 1] - s[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap < 0.35:
        return [True] * n
    lo = s[:best_i + 1]
    hi = s[best_i + 1:]
    if hi[len(hi) // 2] - lo[len(lo) // 2] < math.log(3.0):
        return [True] * n
    thr = math.exp(0.5 * (s[best_i] + s[best_i + 1]))
    return [v > thr for v in values]


def glitch_flags(ts, ys):
    """True where a reading is an isolated glitch (spike or dip).

    A reading is a glitch when it deviates strongly from the medians on
    both sides, so the first reading of a genuine step or ramp is kept.
    """
    m = len(ys)
    bad = [False] * m
    for i in range(m):
        left = ys[max(0, i - 3):i]
        right = ys[i + 1:i + 4]
        if not left and not right:
            continue
        lo = min(median(left), median(right)) if left and right else \
            median(left or right)
        hi = max(median(left), median(right)) if left and right else \
            median(left or right)
        if ys[i] > hi + 0.8 and ys[i] - lo > 0.8:
            bad[i] = True
        elif ys[i] < lo - 0.8 and hi - ys[i] > 0.8:
            bad[i] = True
    return bad


def robust_sigma(ys):
    """Noise scale of log values from successive differences."""
    if len(ys) < 3:
        return 0.05
    d = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    dm = median(d)
    mad = median([abs(x - dm) for x in d])
    sig = 1.4826 * mad / math.sqrt(2.0)
    return max(sig, 0.01)


def prefix(ys):
    n = len(ys)
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    for i, y in enumerate(ys):
        s1[i + 1] = s1[i] + y
        s2[i + 1] = s2[i] + y * y
    return s1, s2


def seg_sse(s1, s2, a, b):
    n = b - a
    if n <= 0:
        return 0.0
    m1 = s1[b] - s1[a]
    m2 = s2[b] - s2[a]
    v = m2 - m1 * m1 / n
    return v if v > 0.0 else 0.0


def smooth(ys, half=2):
    m = len(ys)
    out = []
    for i in range(m):
        out.append(median(ys[max(0, i - half):min(m, i + half + 1)]))
    return out


def quad_hinge(ct, cy, pre, s1, s2):
    """Best quadratic hinge: flat at `pre`, then pre + a*u + b*u^2 with
    u the scaled time since the kink. Returns (t0, a, b) or None.

    Time is scaled by 30 days so the t^4 prefix sums stay precise.
    All candidate kinks are O(1) each via prefix sums.
    """
    m = len(ct)
    if m < MIN_PRE + MIN_POST:
        return None
    t0ref = ct[0]
    tau = [(t - t0ref) / 30.0 for t in ct]
    # prefix sums of tau^k and tau^k * y
    tp = [[0.0] * (m + 1) for _ in range(5)]
    tq = [[0.0] * (m + 1) for _ in range(3)]
    for i in range(m):
        p = 1.0
        for k in range(5):
            tp[k][i + 1] = tp[k][i] + p
            if k < 3:
                tq[k][i + 1] = tq[k][i] + p * cy[i]
            p *= tau[i]
    best = None
    for k in range(MIN_PRE, m - MIN_POST + 1):
        if not (ct[k - 1] - ct[0] >= MIN_PRE_SPAN
                and ct[-1] - ct[k] >= MIN_POST_SPAN):
            continue
        t0 = tau[k]
        npost = m - k
        s_1 = tp[1][m] - tp[1][k]
        s_2 = tp[2][m] - tp[2][k]
        s_3 = tp[3][m] - tp[3][k]
        s_4 = tp[4][m] - tp[4][k]
        s_y = s1[m] - s1[k]
        s_yy = s2[m] - s2[k]
        s_ty = tq[1][m] - tq[1][k]
        s_t2y = tq[2][m] - tq[2][k]
        suu = s_2 - 2 * t0 * s_1 + npost * t0 * t0
        suuu = s_3 - 3 * t0 * s_2 + 3 * t0 * t0 * s_1 - npost * t0 ** 3
        suuuu = (s_4 - 4 * t0 * s_3 + 6 * t0 * t0 * s_2
                 - 4 * t0 ** 3 * s_1 + npost * t0 ** 4)
        suy = s_ty - t0 * s_y - pre * s_1 + pre * npost * t0
        suuy = (s_t2y - 2 * t0 * s_ty + t0 * t0 * s_y - pre * s_2
                + 2 * pre * t0 * s_1 - pre * npost * t0 * t0)
        det = suu * suuuu - suuu * suuu
        if det <= 1e-12:
            continue
        a = (suy * suuuu - suuy * suuu) / det
        b = (suu * suuy - suuu * suy) / det
        if a < 0:
            continue
        umax = tau[-1] - t0
        if umax <= 0:
            continue
        if b < 0 and -a / (2 * b) < umax:
            continue  # turns down inside the post range: not a rise
        if a * umax + b * umax * umax < 0.15:
            continue  # no meaningful total rise
        sse_pre = s2[k] - 2 * pre * s1[k] + k * pre * pre
        sse_post = (s_yy - 2 * pre * s_y + npost * pre * pre
                    - 2 * a * suy - 2 * b * suuy + a * a * suu
                    + 2 * a * b * suuu + b * b * suuuu)
        sse = sse_pre + sse_post
        if sse < 0.0:
            sse = 0.0
        if best is None or sse < best[0]:
            best = (sse, ct[k], a, b)
    if best is None:
        return None
    return best[1], best[2], best[3]


def post_slope(ct, cy, k0):
    """Robust slope of the post segment (log space), skipping the first
    20% of the post time span (ramp/transient zone). Returns the total
    log rise over the fitted post span."""
    m = len(ct)
    t0 = ct[k0]
    span = ct[-1] - t0
    if span <= 0:
        return 0.0
    xs = []
    ys = []
    for i in range(k0, m):
        if ct[i] >= t0 + 0.2 * span:
            xs.append(ct[i])
            ys.append(cy[i])
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return num / den * (xs[-1] - xs[0])


def classify(ts, vs):
    n = len(ts)
    if n < MIN_ACTIVE:
        return "insufficient_data", None
    logs = [math.log(v) if v > 0 else -30.0 for v in vs]
    act = active_mask(vs, logs)
    at = [ts[i] for i in range(n) if act[i]]
    ay = [logs[i] for i in range(n) if act[i]]
    # Rule A: fewer than 15 active readings (glitches count, floor not).
    if len(at) < MIN_ACTIVE:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitch timestamps count).
    if at[-1] - at[0] < MIN_SPAN:
        return "insufficient_data", None

    bad = glitch_flags(at, ay)
    ct = [at[i] for i in range(len(at)) if not bad[i]]
    cy = [ay[i] for i in range(len(at)) if not bad[i]]
    m = len(ct)
    if m < MIN_ACTIVE:
        return "insufficient_data", None
    sigma = robust_sigma(cy)
    s1, s2 = prefix(cy)
    st1 = [0.0] * (m + 1)
    st2 = [0.0] * (m + 1)
    sty = [0.0] * (m + 1)
    for i in range(m):
        st1[i + 1] = st1[i] + ct[i]
        st2[i + 1] = st2[i] + ct[i] * ct[i]
        sty[i + 1] = sty[i] + ct[i] * cy[i]
    sse0 = seg_sse(s1, s2, 0, m)
    total_y = s1[m]

    def ok_split(k):
        return (k >= MIN_PRE and m - k >= MIN_POST
                and ct[k - 1] - ct[0] >= MIN_PRE_SPAN
                and ct[-1] - ct[k] >= MIN_POST_SPAN)

    # --- best step split (two constant levels) ---
    # Track both the best split overall and the best UPWARD split: for a
    # spike the best overall split is often the downward recovery split,
    # while the change starts at the best upward split.
    best_k = -1
    best_sse = None
    best_up_k = -1
    best_up_sse = None
    for k in range(MIN_PRE, m - MIN_POST + 1):
        if not ok_split(k):
            continue
        sse = seg_sse(s1, s2, 0, k) + seg_sse(s1, s2, k, m)
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_k = k
        pre_mean = s1[k] / k
        post_mean = (total_y - s1[k]) / (m - k)
        if post_mean > pre_mean and (best_up_sse is None
                                     or sse < best_up_sse):
            best_up_sse = sse
            best_up_k = k
    step_ok = False
    step_amp = 0.0
    step_z = 0.0
    if best_up_k > 0:
        pre_mean = s1[best_up_k] / best_up_k
        post_mean = (total_y - s1[best_up_k]) / (m - best_up_k)
        step_amp = post_mean - pre_mean
        step_z = step_amp / (sigma * math.sqrt(1.0 / best_up_k
                                               + 1.0 / (m - best_up_k)))
        step_ok = step_amp > 0.08 and step_z > 8.0

    # --- best hinge fit: flat, then linear rise from t0 = ct[k] ---
    best_h = -1
    best_hsse = None
    best_slope = 0.0
    for k in range(MIN_PRE, m - MIN_POST + 1):
        if not ok_split(k):
            continue
        t0 = ct[k]
        npost = m - k
        sum_t = st1[m] - st1[k]
        sum_t2 = st2[m] - st2[k]
        sum_ty = sty[m] - sty[k]
        sum_u = sum_t - npost * t0
        sum_u2 = sum_t2 - 2.0 * t0 * sum_t + npost * t0 * t0
        sum_uy = sum_ty - t0 * (total_y - s1[k])
        det = m * sum_u2 - sum_u * sum_u
        if det <= 0:
            continue
        slope = (m * sum_uy - sum_u * total_y) / det
        if slope <= 0:
            continue
        c0 = (total_y - slope * sum_u) / m
        sse = s2[m] - c0 * total_y - slope * sum_uy
        if sse < 0.0:
            sse = 0.0
        if best_hsse is None or sse < best_hsse:
            best_hsse = sse
            best_h = k
            best_slope = slope
    hinge_ok = False
    hinge_rise = 0.0
    if best_h > 0:
        hinge_rise = best_slope * (ct[-1] - ct[best_h])
        hinge_ok = ((sse0 - best_hsse) / (sigma * sigma) > 40.0
                    and hinge_rise > 0.25)

    if not step_ok and not hinge_ok:
        return tail_or_none(ts, vs, at, ay, bad, sigma)

    # --- shape from segment levels around the chosen change ---
    if hinge_ok and (not step_ok or best_hsse < 0.8 * best_sse):
        k0 = best_h
        rise_shape = True
    elif best_k > 0 and best_up_k > 0 and best_k != best_up_k:
        # best overall split is a downward (recovery) split: the change
        # starts at the best upward split (spike onset)
        k0 = best_up_k
        rise_shape = False
    else:
        k0 = best_k if best_k > 0 else best_up_k
        rise_shape = False
    t0 = ct[k0]
    pre_level = median(cy[:k0])
    post = cy[k0:]
    npost = len(post)
    early = median(post[:min(4, npost)])
    late = median(post[-min(7, npost):])
    t_end = ct[-1]
    span = t_end - t0
    mid_vals = [cy[i] for i in range(k0, m)
                if t0 + span / 3.0 <= ct[i] <= t0 + 2.0 * span / 3.0]
    mid_level = median(mid_vals) if mid_vals else median(post)
    sm = smooth(cy)
    peak = max(sm[k0:]) if npost else late

    is_spike = (early - pre_level > 0.2 and peak - late > 0.3
                and late - pre_level < 0.35)
    if not is_spike and late - pre_level <= 0.08:
        # The level at the end is not elevated: the "change" is only a
        # short elevated tail inflating the post mean (rule C territory),
        # not a confirmed lasting change.
        return tail_or_none(ts, vs, at, ay, bad, sigma)
    if is_spike:
        label = "spike_recovery"
    elif (rise_shape or late - mid_level > 0.15
          or post_slope(ct, cy, k0) > 0.2):
        label = "sustained_rise"
    else:
        label = "step_stable"

    # --- onset ---
    if label == "sustained_rise":
        qh = quad_hinge(ct, cy, pre_level, s1, s2)
        onset = qh[0] if qh else t0
    else:
        onset = walk_back(ct, sm, k0, pre_level, step_amp, sigma)
    onset = min(max(onset, ts[0]), ts[-1])
    return label, onset


def walk_back(ct, sm, k, pre_level, amp, sigma):
    """First time the smoothed series clears half the step, walking back
    from the split: handles ramps and steps across gaps. The noise floor
    keeps a pre-step drift or cycle bump from dragging the onset back."""
    if amp is None or amp <= 0:
        return ct[k]
    thr = pre_level + max(0.5 * amp, 3.0 * sigma)
    j = k
    while j > 0 and sm[j - 1] > thr:
        j -= 1
    if j >= k - 1:
        return ct[j]
    # Gradual transition (a finite ramp): fit a line to the smoothed
    # values over the transition zone and intersect it with the pre
    # level, which recovers the ramp start instead of its midpoint.
    xs = []
    ys = []
    for i in range(j, min(len(ct), k + 3)):
        xs.append(ct[i])
        ys.append(sm[i])
    if len(xs) < 3:
        return ct[j]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0 or num <= 0:
        return ct[j]
    onset = mx + (pre_level - my) * den / num
    return min(max(onset, ct[0]), ct[k])


def tail_or_none(ts, vs, at, ay, bad, sigma):
    """Rule C: a clear upward departure only at the very end."""
    m = len(at)
    if m < MIN_ACTIVE:
        return "insufficient_data", None
    base = median(ay[:-5]) if m > 10 else median(ay)
    thr = base + max(0.15, 4.0 * sigma)
    # longest elevated suffix of clean active readings, length 2..5+
    j = m - 1
    while j >= 0 and not bad[j] and ay[j] > thr:
        j -= 1
    tail_len = m - 1 - j
    if tail_len < 2:
        return "no_change", None
    tail = ay[j + 1:]
    tail_med = median(tail)
    # a restart transient decays back toward base inside the tail
    if ay[-1] <= base + 0.3 * (tail_med - base):
        return "no_change", None
    # a return to an earlier high regime is not a new departure
    early_level = median(ay[:max(1, m // 2)])
    if abs(tail_med - early_level) < max(0.15, 3.0 * sigma):
        return "no_change", None
    # midpoint between last pre-departure and first elevated tail reading
    # (full active timestamps, glitches included)
    first_tail = j + 1
    if first_tail == 0:
        return "no_change", None
    mid = 0.5 * (at[first_tail - 1] + at[first_tail])
    if at[-1] - mid < 7.0:
        if tail_len <= 5:
            return "insufficient_data", None
        return "no_change", None
    # observed for >= 7 days but too few readings to confirm: still a
    # clear persistent departure, report it as a step at the midpoint
    if tail_len < MIN_POST:
        return "insufficient_data", None
    onset = min(max(mid, ts[0]), ts[-1])
    return "step_stable", onset


def solve_case(data):
    ts = data.get("timestamps") or []
    vs = data.get("values") or []
    if len(ts) != len(vs) or len(ts) == 0:
        return {"label": "insufficient_data", "onset_time": None}
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "insufficient_data", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = float(onset)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(in_dir):
        return 0
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            data = {}
        ans = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
