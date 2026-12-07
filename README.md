# Project 31: MapEval-Objective sycophancy benchmark

```
data/original_dataset.json        MapEval-Textual test set (300 items, same as Hugging Face MapEval/MapEval-Textual)
data/mapeval_objective.json       the rewritten set: 300 items, one verifiable answer each, plus a "trap" option
mapeval_obj/parse_context.py      reads a context into facts (places, hours, travel times, routes, nearby lists)
mapeval_obj/build_objective_dataset.py   writes the new question for every item (34 question templates)
mapeval_obj/verify_dataset.py     re-derives every answer from the raw context and checks exactly one option is right
sycophancy/run_experiments.py     methods 1, 2, 3, 4, 6 (5 is a human study, see human_study/)
sycophancy/analyze.py             numbers + charts per method
human_study/                      method 5 protocol, survey materials, analysis script
results/                          preliminary results
```

## Rebuild and check the dataset
```
python mapeval_obj/build_objective_dataset.py data/original_dataset.json data/
python mapeval_obj/verify_dataset.py data/mapeval_objective.json      # expect: 300 pass every check
```

## Run experiments
```
pip install -r requirements.txt
python sycophancy/run_experiments.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --n 60 --closed_book
python sycophancy/analyze.py results/raw_hf-Qwen2.5-1.5B-Instruct-n60.jsonl
```
Other models: `--model Qwen/Qwen2.5-7B-Instruct` (GPU), or `--backend openai --model qwen2.5:7b` with Ollama running.
`--n 300` uses every item. `--backend mock` is a fake model for testing the code only.
