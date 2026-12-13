#!/bin/bash
# Seedling — resume the 124M FineWeb-mix run with its checkpoints on the local disk (faster than the network
# volume). Copies the run to /root/runs, resumes, backs it up to /workspace every 3 hours,
# then copies it back, draws the figures and runs the tests (including the graded maths). Usage:
#   bash cloud_resume_local.sh 2.22
cd "$(dirname "$0")"
export OMP_NUM_THREADS=12   # match the pod's CPU allowance (~13.6 CPUs; it reports 128)
LOCAL=/root/data; RUN=/root/runs/124M; KEEP=/workspace/runs/124M
mkdir -p /root/runs && [ -d $RUN ] || cp -r $KEEP /root/runs/   # first time only
OWN=times_2_gen,times_2_mc,times_5_gen,times_5_mc,times_10_gen,times_10_mc,times_9_gen,times_9_mc,sequences_gen,primes_next_gen,maths_graded_gen,maths_graded_mc
nohup bash -c "while sleep 10800; do cp -r $RUN/. $KEEP/; done" > /dev/null 2>&1 &
echo $! > backup.pid
nohup bash -c "python training.py --size 124M --gpu-cost ${1:-0} --data-dir $LOCAL --out-dir $RUN --resume > train_124M_resume.log 2>&1 || exit 1; \
  kill \$(cat backup.pid); cp -r $RUN/. $KEEP/ && \
  python plots.py --run-dir $RUN --data-dir $LOCAL --out $RUN/figures > plots_124M.log 2>&1; cp -r $RUN/figures $KEEP/; \
  cd ../eval && \
  python run_eval.py --code-dir ../gpt2 --data-dir $LOCAL --checkpoint $RUN/best.pt --tasks $OWN --fewshot 3 --batch-size 32 --label _mix > eval_124M.log 2>&1; \
  python run_eval.py --code-dir ../gpt2 --data-dir $LOCAL --checkpoint $RUN/best.pt --tasks lambada_openai,hellaswag,piqa,arc_easy --limit 500 --label _mix_bench --batch-size 32 >> eval_124M.log 2>&1; \
  python run_eval.py --code-dir ../gpt2 --data-dir $LOCAL --checkpoint $RUN/best.pt --tasks blimp --limit 50 --label _mix_blimp --batch-size 32 >> eval_124M.log 2>&1; \
  python maths_analysis.py results/best_3shot_mix >> eval_124M.log 2>&1; \
  tar czf /workspace/runs/results_124M.tgz results; echo ALL DONE >> eval_124M.log" > /dev/null 2>&1 &
echo "resuming; follow with: tail -f train_124M_resume.log"
