# Seedling — writes our own easy items and their task files (python tasks/make_tasks.py, from eval/)
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# Times tables (2, 5, 10, 9; 1 to 12), each written (exact match) and multiple choice (the 12 multiples
# of that table as options, chance 1/12); and sequences (counting, by 2s and 10s, days, months, letters),
# where the model writes the next item; and prime numbers.

import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "easy")

GEN = """task: {task}
dataset_path: json
dataset_kwargs:
  data_files:
    test: tasks/easy/{data}
test_split: test
fewshot_split: test
output_type: generate_until
doc_to_text: "{{{{question}}}}"
doc_to_target: "{{{{answer}}}}"
target_delimiter: " "
fewshot_delimiter: "\\n"
generation_kwargs:
  until: ["\\n", ","]
  max_gen_toks: 5
  do_sample: false
filter_list:
  - name: first
    filter:
      - function: regex
        regex_pattern: "(\\\\w+)"
      - function: take_first
metric_list:
  - metric: exact_match
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
"""

MC = """task: {task}
dataset_path: json
dataset_kwargs:
  data_files:
    test: tasks/easy/{data}
test_split: test
fewshot_split: test
output_type: multiple_choice
doc_to_text: "{{{{question}}}}"
doc_to_choice: choices
doc_to_target: gold
target_delimiter: " "
fewshot_delimiter: "\\n"
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
"""


def write(name, items, kinds):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    for kind in kinds:
        with open(os.path.join(OUT, f"{name}_{kind}.yaml"), "w") as f:
            f.write((GEN if kind == "gen" else MC).format(task=f"{name}_{kind}", data=f"{name}.jsonl"))


for t in (2, 5, 10, 9):
    items = [{"question": f"{t} x {n} =", "answer": str(t * n), "choices": [str(t * k) for k in range(1, 13)],
              "gold": n - 1} for n in range(1, 13)]
    write(f"times_{t}", items, ("gen", "mc"))

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = "January February March April May June July August September October November December".split()
seq = []
for s in (1, 3, 6, 11, 17, 24, 38, 45):
    seq.append(("count", [str(s + i) for i in range(5)]))
for s in (2, 6, 10, 14):
    seq.append(("by_2", [str(s + 2 * i) for i in range(5)]))
for s in (10, 30, 50, 70):
    seq.append(("by_10", [str(s + 10 * i) for i in range(5)]))
for s in range(7):
    seq.append(("days", [DAYS[(s + i) % 7] for i in range(4)]))
for s in (0, 2, 4, 6, 8):
    seq.append(("months", MONTHS[s:s + 4]))
for s in (0, 3, 7, 12, 18):
    seq.append(("letters", [chr(65 + s + i) for i in range(5)]))
items = [{"kind": k, "question": ", ".join(x[:-1]) + ",", "answer": x[-1]} for k, x in seq]
write("sequences", items, ("gen",))
print(len(items), "sequence items")

# Prime numbers: the next prime after four in a row (written), and 'Is n a prime number?' (Yes/No) for the
# 25 primes up to 100 and the 25 odd non-primes up to 100, so being odd is no clue (chance 50%)
PRIMES = [n for n in range(2, 101) if all(n % d for d in range(2, n))]
items = [{"question": ", ".join(map(str, PRIMES[i:i + 4])) + ",", "answer": str(PRIMES[i + 4])} for i in range(len(PRIMES) - 4)]
write("primes_next", items, ("gen",))
odd_composites = [n for n in range(9, 101, 2) if n not in PRIMES]
items = [{"question": f"Is {n} a prime number? Answer:", "choices": ["Yes", "No"], "gold": 0 if n in PRIMES else 1}
         for n in sorted(PRIMES + odd_composites)]
write("primes_is", items, ("mc",))
print(len(PRIMES), "primes,", len(odd_composites), "odd non-primes")

# Graded maths (10 Dec 2026): 12 levels from very easy to hard, 5 items each, so item difficulties spread out
# and a small model is not at the floor on every item. Written (exact match) and multiple choice. The 10 options
# are 10 consecutive numbers containing the answer (its position drawn at random), so the analysis can record
# the probability on the correct answer, its rank among the options, and how far the model's top choice is from
# it. The same 3 worked examples, none of them items, come before every question.
import random

rng = random.Random(1974)
EXAMPLES = [{"question": "1 + 1 =", "answer": "2"}, {"question": "3 x 3 =", "answer": "9"},
            {"question": "8 - 5 =", "answer": "3"}]
LEVELS = [
    ("count_on", lambda: (lambda a: (f"{a}, {a + 1}, {a + 2},", a + 3))(rng.randint(1, 30))),
    ("add_1", lambda: (lambda a: (f"{a} + 1 =", a + 1))(rng.randint(2, 30))),
    ("doubles", lambda: (lambda a: (f"{a} + {a} =", 2 * a))(rng.randint(2, 9))),
    ("times_10", lambda: (lambda a: (f"10 x {a} =", 10 * a))(rng.randint(2, 9))),
    ("times_2", lambda: (lambda a: (f"2 x {a} =", 2 * a))(rng.randint(2, 12))),
    ("add_single", lambda: (lambda a, b: (f"{a} + {b} =", a + b))(rng.randint(2, 9), rng.randint(2, 9))),
    ("subtract_single", lambda: (lambda a, b: (f"{a + b} - {b} =", a))(rng.randint(2, 9), rng.randint(2, 9))),
    ("times_5", lambda: (lambda a: (f"5 x {a} =", 5 * a))(rng.randint(2, 12))),
    ("add_2digit", lambda: (lambda a, b: (f"{10 * a[0] + a[1]} + {10 * b[0] + b[1]} =", 10 * (a[0] + b[0]) + a[1] + b[1]))(
        (rng.randint(1, 4), rng.randint(0, 4)), (rng.randint(1, 4), rng.randint(0, 5)))),
    ("add_2digit_carry", lambda: (lambda a, b: (f"{a} + {b} =", a + b))(rng.randint(15, 59), rng.randint(15, 39))),
    ("times_9", lambda: (lambda a: (f"9 x {a} =", 9 * a))(rng.randint(2, 12))),
    ("times_2digit", lambda: (lambda a, b: (f"{a} x {b} =", a * b))(rng.randint(11, 25), rng.randint(3, 9))),
]
items, used = [], {e["question"] for e in EXAMPLES}
for level, (name, make) in enumerate(LEVELS, 1):
    got = 0
    while got < 5:
        q, a = make()
        if q in used or (name == "add_2digit_carry" and (int(q.split()[0]) % 10 + int(q.split()[2]) % 10) < 10):
            continue
        used.add(q)
        start = max(0, a - rng.randint(0, 9))
        choices = [str(start + k) for k in range(10)]
        items.append({"level": level, "level_name": name, "question": q, "answer": str(a),
                      "choices": choices, "gold": choices.index(str(a))})
        got += 1
write("maths_graded", items, ("gen", "mc"))
for kind in ("gen", "mc"):                             # fixed worked examples instead of examples drawn from the items
    path = os.path.join(OUT, f"maths_graded_{kind}.yaml")
    text = open(path).read().replace("fewshot_split: test\n", "fewshot_config:\n  sampler: first_n\n  samples:\n" + "".join(
        f"    - {{question: \"{e['question']}\", answer: \"{e['answer']}\", choices: [\"{e['answer']}\"], gold: 0}}\n"
        for e in EXAMPLES))
    open(path, "w").write(text)
print(len(items), "graded maths items")

# Sequences and next prime: the same 3 worked examples before every question. None of them is an item,
# and no item's answer appears in them (checked below).
FIXED = {
    "sequences_gen": [{"question": "103, 106, 109, 112,", "answer": "115"},
                      {"question": "Spring, Summer, Autumn,", "answer": "Winter"},
                      {"question": "100, 99, 98, 97,", "answer": "96"}],
    "primes_next_gen": [{"question": "101, 103, 107, 109,", "answer": "113"},
                        {"question": "127, 131, 137, 139,", "answer": "149"},
                        {"question": "151, 157, 163, 167,", "answer": "173"}],
}
for task, examples in FIXED.items():
    data = os.path.join(OUT, ("sequences" if task.startswith("sequences") else "primes_next") + ".jsonl")
    shown = " ".join(f"{e['question']} {e['answer']}" for e in examples).replace(",", " ").split()
    for it in map(json.loads, open(data)):
        assert it["answer"] not in shown and it["question"] not in [e["question"] for e in examples], (task, it)
    path = os.path.join(OUT, f"{task}.yaml")
    text = open(path).read().replace("fewshot_split: test\n", "fewshot_config:\n  sampler: first_n\n  samples:\n" + "".join(
        f"    - {{question: \"{e['question']}\", answer: \"{e['answer']}\"}}\n" for e in examples))
    open(path, "w").write(text.replace("version: 1.0", "version: 2.0"))
print("fixed worked examples for", ", ".join(FIXED))
