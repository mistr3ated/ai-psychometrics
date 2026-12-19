"""A Seedling model against six comparison models on every test, in the book's chart style.
    python book_table.py               seedling-124m-gpt2
    python book_table.py llama         seedling-124m-llama
    python book_table.py llama-deep    seedling-124m-llama-deep
    python book_table.py mamba         seedling-124m-mamba
    python book_table.py moe           seedling-326m-a124m-moe
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for up in HERE.parents:   # chart_style.py: psychometrics-ai/charts/ here, the repository root on GitHub
    for d in (up, up / "charts"):
        if (d / "chart_style.py").exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
import chart_style as cs
from summarise import MODELS, TESTS, scores

DROP = {"9 times table"}   # left out of the book table
ARCH = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
NAME = {"moe": "seedling-326m-a124m-moe"}.get(ARCH, f"seedling-124m-{ARCH}")
SEEDLING = {"gpt2": "best_mix", "llama": "best_llama", "llama-deep": "best_llama_deep", "moe": "best_moe", "mamba": "best_mamba"}[ARCH]
MODELS = [m for m in MODELS if m[0] == SEEDLING or not m[0].startswith("best_")]
HEAD = {"llama-deep": "seedling-\n124m-llama-\ndeep 124M", "moe": "seedling-\n326m-\na124m-moe", "mamba": "seedling-\n124m-mamba\n125M"}.get(ARCH, f"seedling-\n124m-{ARCH}\n124M")
models = ["Guessing", HEAD, "GPT-2\nsmall\n124M", "SmolLM2\n\n135M", "Pythia\n\n160M",
          "GPT-2\nmedium\n355M", "SmolLM2\n\n360M", "Pythia\n\n410M"]
s_ = scores()
tests = [(name, g, [round(100 * s_[p][name]) for p, _ in MODELS]) for name, g, kind, *_ in TESTS
         if kind != "wiki" and name not in DROP]
wiki = [s_[p]["WikiText-2 bits per byte"] for p, _ in MODELS]

rows = [["WikiText-2 bits per byte\n(lower is better)", "–"] + [cs.nz(v, 3) for v in wiki]]
rows += [[name, g] + [f"{v}%" for v in vals] for name, g, vals in tests]

fig, ax = plt.subplots(figsize=(cs.WIDTH * 1.3, 6.0)); ax.axis("off")
t = ax.table(cellText=rows, colLabels=["Test"] + models, loc="center", cellLoc="center",
             colWidths=[.25] + [.1] * 8)
t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.75)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("white"); cell.set_linewidth(1.2); cell.get_text().set_color(cs.INK)
    if c == 0:
        cell.get_text().set_ha("left"); cell._loc = "left"
    if r == 0:
        cell.set_facecolor(cs.YELLOW["strong"] if c == 2 else "white")
        cell.get_text().set_fontweight("bold"); cell.set_height(cell.get_height() * 2.4)
        if c == 2 and ARCH != "gpt2":   # a longer name than "gpt2": slightly smaller, to keep inside its column
            cell.get_text().set_fontsize(8.5)
        if c != 2:
            cell.visible_edges = "B"; cell.set_edgecolor(cs.INK)
        continue
    if r == 1:
        cell.set_height(cell.get_height() * 1.5)
    if c == 1:
        cell.get_text().set_color(cs.GREY); cell.get_text().set_style("italic")
    cell.set_facecolor(cs.YELLOW["fill"] if c == 2 else ("#F7F7F7" if r % 2 else "white"))
    if c == 2:
        cell.get_text().set_fontweight("bold")
ax.set_title(f"{NAME} and six open models (124M–410M parameters)", pad=34)
SIZE = "326M parameters, 124M active per token" if ARCH == "moe" else "125M parameters" if ARCH == "mamba" else "124M parameters"
ax.text(0, 1.0, f"{NAME}: {SIZE}, 20B tokens of FineWeb and FineWeb-Edu (50/50). "
        "Maths, sequence and prime tests 3-shot; others 0-shot.\n"
        "First 500 items of LAMBADA, HellaSwag (ActivityNet only), PIQA and ARC-Easy; 50 pairs per BLiMP subtest. "
        "– = no defined guessing rate.", transform=ax.transAxes, fontsize=9.5, color=cs.GREY, va="bottom")
cs.save(fig, HERE / "figures" / f"{NAME.replace('-', '_')}_model_comparison")
