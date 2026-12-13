#!/bin/bash
# Seedling — every test in the comparison table, for seedling-124m-gpt2 and the six comparison models (on a GPU).
#     bash run_table.sh > table.log 2>&1 &
#     python summarise.py && python book_table.py
# Results go to results/<model>_<shots>shot<label>/, the folders summarise.py reads. Seedling's folders carry
# the label _mix; set SEEDLING and LABEL to test another checkpoint, e.g. a copy kept during training:
#     SEEDLING=../gpt2/runs/124M/kept/step_038147_10000M_tokens.pt LABEL=_10B bash run_table.sh seedling
# and CODE to test another Seedling model's code folder, e.g. CODE=../llama SEEDLING=../llama/runs/small/best.pt LABEL=_llama
cd "$(dirname "$0")"
PY=${PY:-python}
SEEDLING=${SEEDLING:-../gpt2/runs/124M/best.pt}
CODE=${CODE:-../gpt2}
LABEL=${LABEL:-_mix}
OWN=times_2_gen,times_2_mc,times_5_gen,times_5_mc,times_10_gen,times_10_mc,times_9_gen,times_9_mc,sequences_gen,primes_next_gen
MATHS=maths_graded_gen,maths_graded_mc
BENCH=lambada_openai,hellaswag,piqa,arc_easy

seedling() {   # our own tasks with 3 worked examples; the benchmarks with none
  S="--code-dir $CODE --checkpoint $SEEDLING --batch-size 32"
  $PY run_eval.py $S --tasks $OWN,$MATHS --fewshot 3 --label $LABEL
  $PY run_eval.py $S --tasks $BENCH --fewshot 0 --limit 500 --label ${LABEL}_bench
  $PY run_eval.py $S --tasks blimp --fewshot 0 --limit 50 --label ${LABEL}_blimp
  $PY run_eval.py $S --tasks wikitext --fewshot 0 --label ${LABEL}_wiki
}
hf() {
  H="--hf $1 --batch-size 32"
  $PY run_eval.py $H --tasks $OWN --fewshot 3
  $PY run_eval.py $H --tasks $MATHS --fewshot 3 --label _maths
  $PY run_eval.py $H --tasks $BENCH --fewshot 0 --limit 500 --label _bench
  $PY run_eval.py $H --tasks blimp --fewshot 0 --limit 50 --label _blimp
  $PY run_eval.py $H --tasks wikitext --fewshot 0 --label _wiki
}

if [ "$1" = seedling ]; then seedling; exit; fi
seedling
for m in gpt2 gpt2-medium EleutherAI/pythia-160m EleutherAI/pythia-410m HuggingFaceTB/SmolLM2-135M HuggingFaceTB/SmolLM2-360M; do
  hf $m
done
for d in results/*_3shot${LABEL} results/*_3shot_maths; do $PY maths_analysis.py $d; done
echo ALL DONE
