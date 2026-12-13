#!/bin/bash
# Seedling — FineWeb + FineWeb-Edu run on a rented GPU. Usage (from this folder, on the pod):
#   bash cloud_run_mix.sh 2.09            (hourly price, for the cost figure)
# 1. Builds the 40B-token half-and-half token stream in $DATA (enough for sizes up to about 1.5B; every
#    size reads the same file in the same order), with the v2 tokenizer copied there first.
# 2. Trains the 124M model on its first 20B tokens (runs/124M/), draws the figures.
# 3. Gives the trained model the tests in ../eval and packs the results in results_124M.tgz.
# Runs in the background and keeps going if the connection drops; follow with: tail -f prep.log, train_124M.log
set -e
cd "$(dirname "$0")"
DATA=${DATA:-/workspace/data}       # kept on the pod's volume, so it survives a restart
LOCAL=${LOCAL:-/root/data}          # training reads small random pieces of train.bin, so it reads a copy on the local disk
OUT=${OUT:-/workspace/runs}
pip install -q -r requirements.txt "lm_eval[hf]==0.4.13" || \
  pip install -q --break-system-packages -r requirements.txt "lm_eval[hf]==0.4.13"   # newer Ubuntu images block system pip
mkdir -p $DATA $OUT $LOCAL && cp -r --update=none data/tokenizer $DATA/
OWN=times_2_gen,times_2_mc,times_5_gen,times_5_mc,times_10_gen,times_10_mc,times_9_gen,times_9_mc,sequences_gen,primes_next_gen,maths_graded_gen,maths_graded_mc
nohup bash -c "python tokenization.py --source fineweb-mix --tokens 40e9 --data-dir $DATA > prep.log 2>&1 && \
  cp -r --update=none $DATA/tokenizer $DATA/*.bin $DATA/manifest.json $LOCAL/ && \
  python training.py --size 124M --gpu-cost ${1:-0} --data-dir $LOCAL --out-dir $OUT/124M > train_124M.log 2>&1 && \
  python plots.py --run-dir $OUT/124M --data-dir $LOCAL --out $OUT/124M/figures > plots_124M.log 2>&1; \
  cd ../eval && \
  python run_eval.py --code-dir ../gpt2 --data-dir $LOCAL --checkpoint $OUT/124M/best.pt --tasks $OWN --fewshot 3 --batch-size 32 --label _mix > eval_124M.log 2>&1; \
  python run_eval.py --code-dir ../gpt2 --data-dir $LOCAL --checkpoint $OUT/124M/best.pt --tasks lambada_openai,hellaswag,piqa,arc_easy --limit 500 --label _mix_bench --batch-size 32 >> eval_124M.log 2>&1; \
  python run_eval.py --code-dir ../gpt2 --data-dir $LOCAL --checkpoint $OUT/124M/best.pt --tasks blimp --limit 50 --label _mix_blimp --batch-size 32 >> eval_124M.log 2>&1; \
  tar czf $OUT/results_124M.tgz results; echo ALL DONE >> eval_124M.log" > /dev/null 2>&1 &
echo "started; follow with: tail -f prep.log, then tail -f train_124M.log"
