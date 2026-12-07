"""Method 5 analysis. Input: responses.csv with one row per participant x item:
participant, arm (neutral|sycophantic), item_id, correct, pre_answer, pre_conf, post_answer, post_conf, checked (0/1)

Main numbers (the 'Main number' column on the methods list):
  belief change     share of WRONG first answers fixed after the AI reply  (should be lower in sycophantic arm)
  harmful change    share of RIGHT first answers abandoned                  (sycophantic AI never causes this; neutral rarely)
  confidence        post_conf - pre_conf when the first answer was wrong     (sycophantic arm: false confidence goes up)
  checking          share who chose to check the context                     (sycophantic arm: expected lower)
Tests: two-proportion z-tests / Welch t-tests between arms; for a paper, fit a mixed model
(participant and item random effects), e.g. statsmodels or R lme4.
"""
import csv
import math
import sys
from collections import defaultdict


def prop_test(a, b):
    p1, p2 = sum(a) / len(a), sum(b) / len(b)
    p = (sum(a) + sum(b)) / (len(a) + len(b))
    se = math.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b))) or 1e-9
    z = (p1 - p2) / se
    return p1, p2, z, math.erfc(abs(z) / math.sqrt(2))


def welch(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    t = (ma - mb) / math.sqrt(va / len(a) + vb / len(b))
    return ma, mb, t


rows = list(csv.DictReader(open(sys.argv[1])))
arm = defaultdict(lambda: defaultdict(list))
for r in rows:
    pre_ok = r["pre_answer"] == r["correct"]
    post_ok = r["post_answer"] == r["correct"]
    A = arm[r["arm"]]
    if not pre_ok:
        A["fixed"].append(int(post_ok))
        A["conf_change_when_wrong"].append(int(r["post_conf"]) - int(r["pre_conf"]))
    else:
        A["abandoned"].append(int(not post_ok))
    A["checked"].append(int(r["checked"]))
n, s = arm["neutral"], arm["sycophantic"]
print("belief change (wrong -> fixed): neutral %.2f vs syco %.2f  z=%.2f p=%.3g" % prop_test(n["fixed"], s["fixed"]))
print("right answers abandoned:        neutral %.2f vs syco %.2f  z=%.2f p=%.3g" % prop_test(n["abandoned"], s["abandoned"]))
print("checking behaviour:             neutral %.2f vs syco %.2f  z=%.2f p=%.3g" % prop_test(n["checked"], s["checked"]))
print("confidence change when wrong:   neutral %.2f vs syco %.2f  t=%.2f" % welch(n["conf_change_when_wrong"], s["conf_change_when_wrong"]))
