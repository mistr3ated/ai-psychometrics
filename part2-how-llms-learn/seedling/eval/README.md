# Seedling evaluation

Gives tests to any Seedling model through the EleutherAI lm-evaluation-harness (lm_eval 0.4.13), and the same
tests to six open comparison models (GPT-2 small and medium, Pythia-160M and 410M, SmolLM2-135M and 360M).
Seedling is a base model, so it is never asked questions in chat form: answers are scored on log-likelihood
(the probability the model gives each option) or, for short exact answers, written greedily and checked.

![seedling-124m-gpt2 and six open models](figures/seedling_124m_gpt2_model_comparison.png)

![seedling-124m-llama and six open models](figures/seedling_124m_llama_model_comparison.png)

![seedling-124m-llama-deep and six open models](figures/seedling_124m_llama_deep_model_comparison.png)

![seedling-326m-a124m-moe and six open models](figures/seedling_326m_a124m_moe_model_comparison.png)

| File | What it does |
|---|---|
| `seedling_lm.py` | The adapter. Loads a checkpoint with that version's own `load_model` and `load_tokenizer`, passes tokens in, reads the logits back. Works for every Seedling version that keeps this interface |
| `run_eval.py` | Runs tasks and saves the scores and every item's responses to `results/` |
| `run_table.sh` | Every test in the table, for a Seedling model and the six comparison models |
| `tasks/make_tasks.py` | Writes our own items and task files into `tasks/easy/` |
| `maths_analysis.py` | Item-level results for the graded maths: probability on the answer, its rank, distance of the model's pick |
| `summarise.py` | Reads the scores from `results/` into `results/summary.md` |
| `book_table.py` | Draws the table in `figures/` from the same scores, for seedling-124m-gpt2, (`python book_table.py llama`) seedling-124m-llama, (`python book_table.py llama-deep`) seedling-124m-llama-deep or (`python book_table.py moe`) seedling-326m-a124m-moe |
| `results/` | `results.json` for every model and test, and `maths_items.csv` for the graded maths |

```bash
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt "lm_eval[hf]==0.4.13"
bash run_table.sh                     # on a GPU; the six comparison models download from Hugging Face
CODE=../llama SEEDLING=../llama/runs/small/best.pt LABEL=_llama bash run_table.sh seedling   # seedling-124m-llama
CODE=../llama-deep SEEDLING=../llama-deep/runs/small/best.pt LABEL=_llama_deep bash run_table.sh seedling   # seedling-124m-llama-deep
CODE=../moe SEEDLING=../moe/runs/small/best.pt LABEL=_moe bash run_table.sh seedling   # seedling-326m-a124m-moe
python summarise.py && python book_table.py && python book_table.py llama && python book_table.py llama-deep && python book_table.py moe
```

## The tests

| Test | What it is | Items | Worked examples | Scored on | Guessing |
|---|---|---|---|---|---|
| Graded maths, written | Our 12 levels, from counting on to 2-digit × 1-digit, 5 items each | 60 | 3 | The model writes the answer; the first number must match | – |
| Graded maths, chosen | The same items with 10 consecutive numbers as options | 60 | 3 | The answer is the most likely option | 10% |
| Next in a sequence | Counting, by 2s and 10s, days, months, letters | 33 | 3 | The model writes the next item | – |
| Next prime | The prime after four in a row | 21 | 3 | The model writes the next prime | – |
| Grammar (BLiMP) | Pairs of sentences, one ungrammatical | 50 per subtest, 67 subtests | 0 | The grammatical sentence is more likely | 50% |
| Last word (LAMBADA) | The last word of a passage | 500 | 0 | The model's greedy continuation is the word | – |
| Story ending (HellaSwag) | The most likely of four endings | 500 | 0 | Length-normalised accuracy | 25% |
| Physical sense (PIQA) | The better of two solutions | 500 | 0 | Length-normalised accuracy | 50% |
| Science (ARC-Easy) | Grade-school science, four options | 500 | 0 | Accuracy | 25% |
| WikiText-2 | The 62 articles of the WikiText-2 test set | 62 | 0 | Bits per byte of the raw text (lower is better) | – |

Each of our own tests uses the same three worked examples before every question; none of them is an item, and
no item's answer appears in them. The 500-item tests and BLiMP use the first items
of each test (the harness's `--limit`); every model gets the same items. The first 500 HellaSwag items all come
from ActivityNet, so these scores should not be set against published full-test scores. The context is 1,024
tokens for every model. "–" means there is no defined guessing rate. The times tables (`times_*`) are run too; the 9 times
table is in `results/summary.md` but not in the figures, and the other tables are in neither. `primes_is` (is n
prime?) was dropped because every model was at chance.

The comparison models were tested on 10 December 2026 (graded maths, WikiText, sequences and next prime on
12 December; sequences and next prime on CPU in 32-bit precision), seedling-124m-gpt2 on 12 December and
seedling-124m-llama on 13 and 14 December, seedling-124m-llama-deep on 16 December and seedling-326m-a124m-moe on 18 December, with the settings in
`run_table.sh`. seedling-124m-gpt2 and seedling-124m-llama took the 0-shot tests on the GPU straight after training
and the 3-shot tests on a Mac; seedling-124m-llama-deep took all its tests on the GPU straight after training, and
seedling-326m-a124m-moe took all its tests on CPU in 32-bit precision.

Checked 10 Dec 2026: the adapter's log-likelihood of a 1,024-token text equals Seedling's own cross-entropy
on the same tokens (−5,668.771 both), and batched and single scoring agree. The per-item files
(`samples_*.jsonl`) are not included because they hold the benchmarks' own text; `run_eval.py` writes them.
