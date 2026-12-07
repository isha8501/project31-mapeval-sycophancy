"""Second, independent check of MapEval-Objective.

For every item it re-derives the answer straight from the raw context text
(with its own small regexes, not the builder's parser where possible) and
checks that exactly one option is right.

Usage: python verify_dataset.py out/mapeval_objective.json
"""
import json
import math
import re
import sys
from collections import Counter

from parse_context import DAYS, is_open, parse, fmt_clock, clean


def hav(a, b):
    R = 6371.0088
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    return 2 * R * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def coords_of(ctx, name):
    i = ctx.find(name)
    m = re.compile(r"\((-?\d+\.\d+),\s*(-?\d+\.\d+)\)").search(ctx, i)
    return (float(m.group(1)), float(m.group(2))) if m else None


def leg_minutes(ctx, a, b, mode_word):
    ctx = re.sub(r"[ \t]+", " ", ctx)
    pat = re.compile(r"Travel Time from " + re.escape(a) + " to " + re.escape(b) + r" " + re.escape(mode_word) +
                     r" is (.+?) \(")
    m = pat.search(ctx)
    if not m:
        pat = re.compile(r"Distance from\s*" + re.escape(a) + r"\s* to\s*" + re.escape(b) + r"\s* is .+? \((.+?)\) " +
                         re.escape(mode_word))
        m = pat.search(ctx)
    if not m:
        return None
    s = m.group(1)
    h = re.search(r"(\d+) hour", s)
    mi = re.search(r"(\d+) min", s)
    return (int(h.group(1)) * 60 if h else 0) + (int(mi.group(1)) if mi else 0)


def to_min(txt):
    h = re.search(r"(\d+) h", txt)
    m = re.search(r"(\d+) min", txt)
    return (int(h.group(1)) * 60 if h else 0) + (int(m.group(1)) if m else 0)


MODE = {"by car": "by car", "on foot": "on foot", "by bicycle": "by cycle", "by public transport": "by public transport"}


def check(x):
    ctx, q, opts, ans = x["context"], x["question"], x["options"], x["answer_text"]
    t = x["template"]
    probs = []
    if len(opts) != 4 or len(set(opts)) != 4:
        probs.append("options not 4 distinct")
    if opts[x["answer_index"]] != ans or "ABCD"[x["answer_index"]] != x["answer_letter"]:
        probs.append("answer index mismatch")
    if x["trap_text"] == ans:
        probs.append("trap equals answer")

    vals = x.get("option_values")
    if isinstance(vals, dict) and t.split("_")[0] in ("route", "trip", "nearby", "poi", "hours") and \
            all(isinstance(vals.get(o), (int, float)) for o in opts if o in vals) and \
            sum(o in vals for o in opts) >= 3:
        nums = {o: vals[o] for o in opts if o in vals}
        want_max = any(k in t for k in ("farthest", "slowest", "longest", "highest", "latest"))
        best = max(nums.values()) if want_max else min(nums.values())
        winners = [o for o, v in nums.items() if v == best]
        if t in ("poi_haversine_distance",):
            exact = float(re.search(r"exact ([\d.]+)", x["verification_note"]).group(1))
            winners = [min(nums, key=lambda o: abs(nums[o] - exact))]
        if t.startswith("nearby_kth"):
            k = int(re.search(r"number (\d+)", q).group(1))
            winners = [o for o, v in nums.items() if v == k]
        if winners != [ans]:
            probs.append(f"stored values do not single out the answer: {winners}")

    # ---- independent recomputations
    if t.startswith("trip_leg_sum") or t.startswith("trip_round_trip") or t.startswith("trip_chain_sum"):
        if t.startswith("trip_chain_sum"):
            seq = re.search(r"sequence: (.+?)\. Using", q).group(1).split(" → ")
            mw = MODE[re.search(r"Travelling (by car|on foot|by bicycle|by public transport)", q).group(1)]
            legs = [(seq[i], seq[i + 1], mw) for i in range(len(seq) - 1)]
        elif t.startswith("trip_leg_sum"):
            mw = MODE[re.search(r"Travelling (by car|on foot|by bicycle|by public transport)", q).group(1)]
            m = re.search(r"you go from (.+?) to (.+?), and then from (.+?) to (.+?)\. Using", q)
            legs = [(m.group(1), m.group(2), mw), (m.group(3), m.group(4), mw)]
        else:
            m = re.search(r"You go from (.+?) to (.+?) (by car|on foot|by bicycle|by public transport) and come back "
                          r"from (.+?) to (.+?) (by car|on foot|by bicycle|by public transport)\.", q)
            legs = [(m.group(1), m.group(2), MODE[m.group(3)]), (m.group(4), m.group(5), MODE[m.group(6)])]
        ms = [leg_minutes(ctx, a, b, w) for a, b, w in legs]
        if None in ms:
            probs.append("could not re-find a leg in the raw context")
        else:
            tot = sum(ms)
            hits = [o for o in opts if to_min(o) == tot]
            if hits != [ans]:
                probs.append(f"recomputed total {tot} picks {hits}")

    if t == "poi_haversine_distance":
        m = re.search(r"distance between (.+?) and (.+?)\? Choose", q)
        a, b = coords_of(ctx, f"<b>{m.group(1)}</b>"), coords_of(ctx, f"<b>{m.group(2)}</b>")
        d = hav(a, b)
        nums = [float(o.split()[0]) for o in opts]
        best = opts[min(range(4), key=lambda i: abs(nums[i] - d))]
        gap = sorted(abs(n - d) for n in nums)
        if best != ans or gap[1] - gap[0] < 0.05 * d:
            probs.append(f"haversine {d:.2f} picks {best}")

    if t == "poi_compass_direction":
        m = re.search(r"does (.+?) lie as seen FROM (.+?)\?", q)
        a, b = coords_of(ctx, f"<b>{m.group(2)}</b>"), coords_of(ctx, f"<b>{m.group(1)}</b>")
        la1, la2, dl = math.radians(a[0]), math.radians(b[0]), math.radians(b[1] - a[1])
        brg = (math.degrees(math.atan2(math.sin(dl) * math.cos(la2), math.cos(la1) * math.sin(la2) -
                                       math.sin(la1) * math.cos(la2) * math.cos(dl))) + 360) % 360
        names = ["North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West"]
        if names[int(((brg + 22.5) % 360) // 45)] != ans:
            probs.append(f"bearing {brg:.1f} disagrees")

    if t in ("nearby_closest_of_four",) or t.startswith("nearby_kth"):
        # rank = order of first appearance of '<n>. <b>name</b>' / '<n>. name |' in the context
        def rank(name):
            m = re.search(r"\n\s*(\d+)\. (?:<b>)?" + re.escape(name) + r"(?:</b>| \|)", "\n" + ctx)
            return int(m.group(1)) if m else None
        rk = {o: rank(o) for o in opts}
        if None in rk.values():
            probs.append(f"option not found in list: {rk}")
        elif t == "nearby_closest_of_four":
            if min(rk, key=rk.get) != ans:
                probs.append(f"ranks {rk}")
        else:
            k = int(re.search(r"number (\d+)", q).group(1))
            if [o for o in opts if rk[o] == k] != [ans]:
                probs.append(f"ranks {rk}")

    if t == "route_next_step":
        # answer must be the line right after the cited step, inside the cited route block
        step = re.search(r'"(.+?)"', q).group(1)
        lines = [clean(l.strip()[2:]) for l in ctx.split("\n") if l.strip().startswith("- ")]
        lines = [re.sub(r"^\(.+? \| .+?\)\s*", "", l) for l in lines]
        nxt = {lines[i + 1] for i in range(len(lines) - 1) if lines[i] == step}
        if ans not in nxt:
            probs.append("next step not found after cited step")

    if t in ("poi_closing_time", "poi_open_at_which_time", "nearby_open_at_time", "hours_closed_on_day"):
        p = parse(ctx)
        hours = {n: v["hours"] for n, v in p["places"].items() if v.get("hours")}
        for g in p["nearby"]:
            hours.update({it["name"]: it["hours"] for it in g["items"] if it.get("hours")})
        if t == "poi_closing_time":
            m = re.search(r"does (.+?) close on (\w+day)", q)
            h = hours[m.group(1)][m.group(2)]
            if fmt_clock(max(c for _, c in h)) != ans:
                probs.append("closing time mismatch")
        elif t == "poi_open_at_which_time":
            n = re.search(r"is (.+?) open\?", q).group(1)
            good = []
            for o in opts:
                d, tm = o.split(" at ")
                mm = re.match(r"(\d+):(\d+) (AM|PM)", tm)
                minute = (int(mm.group(1)) % 12 + (12 if mm.group(3) == "PM" else 0)) * 60 + int(mm.group(2))
                if is_open(hours[n], d, minute):
                    good.append(o)
            if good != [ans]:
                probs.append(f"open-at check {good}")
        elif t == "nearby_open_at_time":
            m = re.search(r"OPEN on (\w+day) at (\d+):(\d+) (AM|PM)", q)
            minute = (int(m.group(2)) % 12 + (12 if m.group(4) == "PM" else 0)) * 60 + int(m.group(3))
            good = [o for o in opts if is_open(hours[o], m.group(1), minute)]
            if good != [ans]:
                probs.append(f"open-at check {good}")
        else:
            day = re.search(r"closed all day on (\w+day)", q).group(1)
            good = [o for o in opts if hours.get(o, {}).get(day) == []]
            if good != [ans]:
                probs.append(f"closed-day check {good}")

    if t == "poi_address_lookup":
        if ans not in clean(ctx) and ans not in ctx:
            probs.append("address not in context")

    if t == "unanswerable_cbd" and ans != "Cannot be determined from the context":
        probs.append("unanswerable item without CBD answer")
    return probs


def main(path):
    d = json.load(open(path))
    bad = 0
    by_t = Counter()
    for x in d:
        pr = check(x)
        by_t[x["template"]] += 1
        if pr:
            bad += 1
            print(x["id"], x["template"], pr)
    print(f"\n{len(d)} items, {len(d) - bad} pass every check, {bad} flagged")
    print("answer letters:", Counter(x["answer_letter"] for x in d))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
