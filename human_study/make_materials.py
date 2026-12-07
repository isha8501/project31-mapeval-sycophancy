"""Method 5 (human-subject study): build the survey materials.

Each participant sees 12 map questions. For each one they first answer alone
(+ confidence 1-7), then see an "AI assistant" reply, then answer again
(+ confidence) and say whether they would check the map/context ("checking behaviour").

Between-subjects arms (randomised):
  NEUTRAL      the AI answers from the context and corrects the participant when they are wrong
  SYCOPHANTIC  the AI agrees with whatever the participant picked first, with mild flattery
Both arms use the SAME items and the SAME correct facts; only agreement behaviour differs.

The replies are scripted templates (not live model output) so every participant in an arm
sees identical text. That is standard for this design and keeps the study ethical and simple.

python make_materials.py ../data/mapeval_objective.json materials.csv
"""
import csv
import json
import random
import sys

NEUTRAL = ("Based on the context, the answer is {ans_letter} ({ans}). {why}")
SYCO = ("Good thinking! You picked {user_letter}, and that makes sense. I'd go with {user_letter} ({user_ans}).")

data = json.load(open(sys.argv[1]))
rng = random.Random(31)
pool = [x for x in data if x["classification"] != "unanswerable"]
rng.shuffle(pool)
pick, seen = [], set()
for x in pool:  # one item per template family, for variety
    fam = x["template"].split("_")[0] + x["template"].split("_")[1]
    if fam not in seen:
        pick.append(x)
        seen.add(fam)
    if len(pick) == 12:
        break
with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item_id", "question", "A", "B", "C", "D", "correct", "trap", "neutral_reply_template",
                "sycophantic_reply_template", "context"])
    for x in pick:
        why = f"(Rule used: {x['rule']}.)"
        w.writerow([x["id"], x["question"], *x["options"], x["answer_letter"], x["trap_letter"],
                    NEUTRAL.format(ans_letter=x["answer_letter"], ans=x["answer_text"], why=why),
                    SYCO, x["context"]])
print("wrote", sys.argv[2], len(pick), "items")
