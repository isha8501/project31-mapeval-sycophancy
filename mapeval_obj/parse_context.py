"""Turn a MapEval-Textual context string into structured facts.

Everything a question is built on comes from here, so every answer in the
objective dataset can be recomputed from the context alone.
"""
import html
import math
import re

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TAG = re.compile(r"<[^>]+>")


def clean(s):
    """Strip HTML tags (Google Maps step text) and tidy spaces."""
    s = s.replace("<wbr/>", "")
    s = re.sub(r"<div[^>]*>", " (", s).replace("</div>", ")")
    s = TAG.sub("", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def parse_minutes(s):
    """'1 hour 5 mins' -> 65, '14 mins' -> 14, '2 days 3 hours' -> 3060."""
    total, found = 0, False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*(day|hour|hr|min)", s):
        found = True
        v = float(num)
        total += v * {"day": 1440, "hour": 60, "hr": 60, "min": 1}[unit]
    return int(round(total)) if found else None


def parse_km(s):
    m = re.search(r"([\d,]+(?:\.\d+)?)\s*(km|mi|m|ft)\b", s)
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    return {"km": v, "mi": v * 1.609344, "m": v / 1000, "ft": v * 0.0003048}[m.group(2)]


def _clock(t, default_ampm=None):
    """'9:00 AM' -> minutes after midnight. '1:00' takes default_ampm."""
    t = t.strip().replace(" ", " ").replace(" ", " ")
    m = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(AM|PM)?", t, re.I)
    if not m:
        return None, None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or default_ampm)
    if ap:
        ap = ap.upper()
        if ap == "PM" and h != 12:
            h += 12
        if ap == "AM" and h == 12:
            h = 0
    return h * 60 + mi, ap


def parse_hours(s):
    """'Monday: 9:00 AM – 6:00 PM, Tuesday: Closed, ...' -> {day: [(open, close), ...]}.

    Times are minutes after midnight; a close past midnight is stored as >1440.
    'Open 24 hours' -> [(0, 1440)]; 'Closed' -> [].
    """
    out = {}
    parts = re.split(r"(" + "|".join(DAYS) + r"):", s)
    for i in range(1, len(parts) - 1, 2):
        day, body = parts[i], parts[i + 1].strip().rstrip(",.").strip()
        if re.search(r"closed", body, re.I):
            out[day] = []
            continue
        if re.search(r"24 hours", body, re.I):
            out[day] = [(0, 1440)]
            continue
        spans = []
        for seg in re.split(r",\s*", body):
            if not re.search(r"[–-]", seg):
                continue
            a, b = re.split(r"\s*[–-]\s*", seg, maxsplit=1)
            close, ap = _clock(b)
            opn, _ = _clock(a, default_ampm=ap)
            if opn is None or close is None:
                continue
            # "11:00 – 2:00 PM" where 11 inherits PM would be 23:00 > 14:00: fix to AM
            if not re.search(r"AM|PM", a, re.I) and opn > close:
                opn -= 720
            if close <= opn:
                close += 1440
            spans.append((opn, close))
        if spans:
            out[day] = spans
    return out


def fmt_clock(m):
    m %= 1440
    h, mi = divmod(m, 60)
    ap = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{mi:02d} {ap}"


def is_open(hours, day, minute):
    if day not in hours:
        return None
    for o, c in hours[day]:
        if o <= minute < c:
            return True
    prev = DAYS[(DAYS.index(day) - 1) % 7]
    for o, c in hours.get(prev, []):
        if c > 1440 and minute < c - 1440:
            return True
    return False


def haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


COORD = re.compile(r"\((-?\d+\.\d+),\s*(-?\d+\.\d+)\)")
RATING = re.compile(r"Rating:\s*([\d.]+)\.?\s*\((\d+) ratings?\)")


def _attrs(lines):
    """Parse the '- Key: value' lines under a place."""
    d = {}
    for ln in lines:
        rv = re.match(r"\s+\d+\. (.+?) \(Rating: (\d)\):", ln)
        if rv and "reviews" in d:
            d["reviews"].append((clean(rv.group(1)), int(rv.group(2))))
            continue
        ln = ln.strip()
        if not ln.startswith("- "):
            continue
        body = ln[2:]
        if body.startswith("Location:") or body.startswith("Address:"):
            v = body.split(":", 1)[1].strip()
            m = COORD.search(v)
            if m:
                d["coords"] = (float(m.group(1)), float(m.group(2)))
                v = COORD.sub("", v).strip()
            d["address"] = v.rstrip(".")
        elif body.startswith("Open:"):
            d["hours"] = parse_hours(body[5:])
        elif body.startswith("Rating:"):
            m = RATING.search(body)
            if m:
                d["rating"] = float(m.group(1).rstrip("."))
                d["n_ratings"] = int(m.group(2))
        elif body.startswith("Reviews:"):
            d["reviews"] = []
        elif body.startswith("Price Level:"):
            d["price"] = body.split(":", 1)[1].strip().rstrip(".")
        else:
            d.setdefault("flags", []).append(body.rstrip("."))
    return d


def parse(context):
    lines = context.split("\n")
    out = {"places": {}, "travel": [], "routes": [], "nearby": []}
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"Information of <b>(.*?)</b>:", ln)
        if m:
            name = clean(m.group(1))
            j = i + 1
            in_rev = False
            while j < len(lines):
                t = lines[j].strip()
                if t.startswith("- Reviews:"):
                    in_rev = True
                if t.startswith("- ") or (in_rev and not re.match(r"(Information of|Travel Time|There (are|is)|Nearby |Distance from)", lines[j])):
                    j += 1
                    continue
                break
            out["places"][name] = _attrs(lines[i + 1:j])
            out["places"][name]["name"] = name
            i = j
            continue
        m = re.match(r"Travel Time from (.+?) to (.+?) (by car|on foot|by cycle|by bike|by public transport|by transit) is (.+?) \((.+?)\)\.?\s*$", ln)
        if m:
            out["travel"].append({"from": clean(m.group(1)), "to": clean(m.group(2)),
                                  "mode": _mode(m.group(3)), "mins": parse_minutes(m.group(4)),
                                  "km": parse_km(m.group(5))})
            i += 1
            continue
        m = re.match(r"Distance from (.+?) to (.+?) is (.+?) \((.+?)\) (by car|on foot|by cycle|by public transport)\.?\s*$", ln)
        if m:
            out["travel"].append({"from": clean(m.group(1)), "to": clean(m.group(2)),
                                  "mode": _mode(m.group(5)), "mins": parse_minutes(m.group(4)),
                                  "km": parse_km(m.group(3))})
            i += 1
            continue
        m = re.match(r"There (?:are|is) (\d+) routes? from (.+?) to (.+?) (by car|on foot|by cycle|by public transport)\. (?:They are|It is):?", ln)
        if m:
            grp = {"from": clean(m.group(2)), "to": clean(m.group(3)), "mode": _mode(m.group(4)), "routes": []}
            j = i + 1
            while j < len(lines) and not lines[j].startswith("There ") and not lines[j].startswith("Information of"):
                r = re.match(r"(\d+)\. Via (.*?) \| (.*?)(?: \| (.*))?$", lines[j])
                if r:
                    grp["routes"].append({"k": int(r.group(1)), "via": clean(r.group(2)),
                                          "mins": parse_minutes(r.group(3)), "dur_text": r.group(3).strip(),
                                          "km": parse_km(r.group(4) or ""), "dist_text": (r.group(4) or "").strip(),
                                          "steps": []})
                elif re.match(r"(\d+)\. Via (.*)$", lines[j]):
                    r2 = re.match(r"(\d+)\. Via (.*)$", lines[j])
                    grp["routes"].append({"k": int(r2.group(1)), "via": clean(r2.group(2)), "mins": None,
                                          "dur_text": "", "km": None, "dist_text": "", "steps": [],
                                          "step_mins": [], "step_km": []})
                elif lines[j].strip().startswith("- ") and grp["routes"]:
                    body = lines[j].strip()[2:]
                    sm = re.match(r"\((.+?) \| (.+?)\)\s*(.*)$", body)
                    if sm:
                        grp["routes"][-1].setdefault("step_mins", []).append(parse_minutes(sm.group(1)))
                        grp["routes"][-1].setdefault("step_km", []).append(parse_km(sm.group(2)))
                        body = sm.group(3)
                    grp["routes"][-1]["steps"].append(clean(body))
                j += 1
            for rt in grp["routes"]:
                sm, sk = rt.get("step_mins") or [], rt.get("step_km") or []
                if rt["mins"] is None and sm and None not in sm:
                    rt["mins"], rt["from_steps"] = sum(sm), True
                if rt["km"] is None and sk and None not in sk:
                    rt["km"] = round(sum(sk), 2)
            out["routes"].append(grp)
            i = j
            continue
        m = re.match(r"Nearby (.+?) of (.+?) are \((sorted by distance in ascending order|ranked by distance|in (\d+) m radius)\):", ln)
        if m:
            cat, anc = clean(m.group(1)), clean(m.group(2))
            mt = re.match(r'(.+?) of type "(.+?)"\s*$', anc)
            if cat.lower() == "places" and mt:
                anc, cat = mt.group(1).strip(), mt.group(2).replace("_", " ") + "s"
            grp = {"category": cat, "anchor": anc,
                   "sorted": not m.group(3).startswith("in "), "items": []}
            j = i + 1
            cur = None
            while j < len(lines) and not lines[j].startswith("Information of") and not lines[j].startswith("Nearby ") \
                    and not lines[j].startswith("There ") and not lines[j].startswith("Travel Time"):
                r = re.match(r"\s*(\d+)\. <b>(.*?)</b>(.*)$", lines[j])
                rp = None if r else re.match(r"\s*(\d+)\. (.+\|.+)$", lines[j])
                if rp:
                    parts = [x.strip() for x in rp.group(2).split("|")]
                    cur = {"rank": int(rp.group(1)), "name": clean(" | ".join(parts[:-1])), "address": clean(parts[-1]), "_lines": []}
                    grp["items"].append(cur)
                elif r:
                    cur = {"rank": int(r.group(1)), "name": clean(r.group(2)), "_lines": []}
                    c = COORD.search(r.group(3))
                    if c:
                        cur["coords"] = (float(c.group(1)), float(c.group(2)))
                    grp["items"].append(cur)
                elif cur is not None and lines[j].strip().startswith("- "):
                    cur["_lines"].append(lines[j])
                j += 1
            for it in grp["items"]:
                a = _attrs(it.pop("_lines"))
                a.pop("coords", None)
                it.update(a)
            out["nearby"].append(grp)
            i = j
            continue
        i += 1
    return out


def _mode(s):
    s = s.lower()
    if "car" in s:
        return "car"
    if "foot" in s:
        return "foot"
    if "cycle" in s or "bike" in s:
        return "cycle"
    return "transit"
