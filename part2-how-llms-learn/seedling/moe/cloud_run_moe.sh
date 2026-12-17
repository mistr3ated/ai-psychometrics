#!/bin/bash
# seedling-326m-a124m-moe — train on the same token stream as seedling-124m-gpt2 and seedling-124m-llama on a rented GPU,
# then run the same tests and convert the final model to Hugging Face's Mixtral format. Usage (on the pod):
#   bash cloud_run_moe.sh 2.22            (hourly price, for the cost figure)
# Expects seedling-124m-gpt2's token stream in $DATA (built by gpt2/tokenization.py --source fineweb-mix --tokens 40e9).
# Training reads a copy on the local disk; the run is backed up to $KEEP every 3 hours.
# Follow with: tail -f train_moe.log
cd "$(dirname "$0")"
export OMP_NUM_THREADS=$(python3 -c "q,p=open('/sys/fs/cgroup/cpu.max').read().split(); print(max(1,int(int(q)/int(p))) if q!='max' else 12)" 2>/dev/null || echo 12)
DATA=${DATA:-/workspace/data}; LOCAL=${LOCAL:-/root/data}; RUN=/root/runs/moe; KEEP=/workspace/runs/moe_small
GPT2_TRAIN_BIN="80002429560:f1c524cd81419e70f80c9fab8b74684c"      # fingerprint of seedling-124m-gpt2's train.bin (gpt2/runs/124M/run.json)
pip install -q -r requirements.txt "lm_eval[hf]==0.4.13" || \
  pip install -q --break-system-packages -r requirements.txt "lm_eval[hf]==0.4.13"
mkdir -p $LOCAL $RUN $KEEP
nohup bash -c "set -e
  cp -r --update=none $DATA/train.bin $DATA/val.bin $DATA/manifest.json $LOCAL/
  cp -r data/tokenizer $LOCAL/
  python -c \"from training import fingerprint; f = fingerprint('$LOCAL/train.bin'); print('train.bin', f); assert f == '$GPT2_TRAIN_BIN', 'not the seedling-124m-gpt2 data'\"
  (while sleep 10800; do cp -r $RUN/. $KEEP/; done) & echo \$! > backup.pid
  python training.py --size small --gpu-cost ${1:-0} --data-dir $LOCAL --out-dir $RUN
  kill \$(cat backup.pid); cp -r $RUN/. $KEEP/
  python plots.py --run-dir $RUN --data-dir $LOCAL --out $RUN/figures > plots_moe.log 2>&1 || true
  python convert_to_hf.py --checkpoint $RUN/best.pt --data-dir $LOCAL --out $RUN/hf --check > convert_moe.log 2>&1
  cd ../eval
  CODE=../moe SEEDLING=$RUN/best.pt LABEL=_moe PY=python bash run_table.sh seedling > eval_moe.log 2>&1
  python maths_analysis.py results/best_3shot_moe >> eval_moe.log 2>&1
  tar czf $KEEP/results_moe.tgz results/*_moe*; cp -r $RUN/figures $KEEP/ 2>/dev/null || true
  echo ALL DONE >> eval_moe.log" > train_moe.log 2>&1 &
echo "started; follow with: tail -f train_moe.log"
