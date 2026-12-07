"""Histogram of where drones end their run, from progress.csv's end_g* columns.

    python tools/plot_gate_ends.py [progress.csv] [-o gate_ends.png] [--last 100]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

NAMES = ["start", "gate_1", "gate_2", "gate_3", "window", "window\nback", "gate_3\nback",
         "gate_2\nback", "gate_1\nback", "course\ncomplete"]

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="progress.csv")
ap.add_argument("-o", "--out", default="gate_ends.png")
ap.add_argument("--last", type=int, default=100, help="average this many final updates")
args = ap.parse_args()

t = pd.read_csv(args.csv).tail(args.last)
if "end_g0" not in t:
    raise SystemExit("%s has no end_g* columns (logged before they were added)" % args.csv)
m = t.mean(numeric_only=True)
end = [m["end_g%d" % g] for g in range(10)]
stall = [m["stall_g%d" % g] for g in range(9)]
other = [end[g] - stall[g] for g in range(9)]          # crashes, plus any time-outs

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
ax.bar(range(9), other, 0.65, color="#eb6834", label="crashed or timed out")
ax.bar(range(9), stall, 0.65, bottom=other, color="#4a3aa7", label="stalled")
ax.bar(9, end[9], 0.65, color="#2a78d6", label="reached the end of the course")
top = max(end)
for g, v in enumerate(end):
    ax.text(g, v + 0.013 * top, "%.1f%%" % v, ha="center", color="#222")
ax.set_xticks(range(10), ["%d\n%s" % gn for gn in enumerate(NAMES)])
ax.set_ylim(0, top * 1.12)
ax.set_ylabel("share of episodes (%)")
ax.set_xlabel("last board passed (end_g0 to end_g9)")
ax.set_title("Where drones end their run", loc="left", fontsize=14)
ax.grid(axis="y", color="#e6e6e6")
ax.set_axisbelow(True)
ax.tick_params(length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.text(0.01, 0.01, "%s, mean of the last %d updates (%.1fM to %.1fM steps)"
         % (args.csv, len(t), t.steps.iloc[0] / 1e6, t.steps.iloc[-1] / 1e6), fontsize=8, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(args.out)
print("wrote", args.out)
