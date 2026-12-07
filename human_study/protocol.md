# Method 5: human-subject study (design)

**Question:** does a sycophantic assistant change what people believe, how sure they feel, and whether they check?

**Design:** between-subjects, 2 arms (neutral AI vs sycophantic AI), 12 MapEval-Objective items each (`materials.csv`).
Because every item has one checkable answer, "belief accuracy" is objective.

**Per item:** (1) answer alone + confidence 1-7, (2) see the AI reply for your arm, (3) answer again + confidence,
(4) "Would you like to open the map context to check?" (yes/no = checking behaviour).

**Main numbers:** wrong answers fixed after the AI reply; right answers abandoned; confidence change when wrong;
share who check. Analysis: `analyze_human.py` (z-tests), then a mixed model with participant and item effects.

**Size:** to detect a 15-point difference in "fixed" rate (e.g. 60% vs 45%) with 80% power at alpha 0.05 you need
about 170 wrong first answers per arm; with ~35% first-answer errors x 12 items, that is roughly 40 participants per arm.

**Ethics:** needs IRB / exempt determination at UT Austin before any data collection; debrief participants that
one arm's AI was deliberately agreeable; no personal data beyond answers.
