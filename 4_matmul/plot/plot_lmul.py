# Run locally, from the 4_matmul folder:
#     python3 plot/plot_lmul.py                 results_solution/lmul/ -> images_solution/lmul/
#
# Reads   results_solution/lmul/<host>_matmul[_f64|_f16].txt   (lines: scalar|rvv_<lmul> n seconds ...)
# Writes  images_solution/lmul/matmul_lmul_<host>.png   one panel per type: speedup of rvv over scalar
#           x: LMUL (mf4 .. m8, only the valid ones), one line per n
import os
import sys
import matplotlib.pyplot as plt

EXERCISE = "matmul"
BENCHMARK = "Matrix multiplication  C = A B  (B by columns)"  # first line of the title
NLABEL = "matrix size n"    # legend title

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results_solution/lmul"
IMAGES = RESULTS.rstrip("/").replace("results", "images")
DPI = int(os.environ.get("DPI", 600))

HOSTS = {"mc-peak-2": "Sophgo SG2044 (XuanTie C920)",
         "mc-peak-1": "Sophgo SG2044 (XuanTie C920)"}
TYPES = [("f64", "_f64", "e64"), ("f32", "", "e32"), ("f16", "_f16", "e16")]
LMULS = ["mf4", "mf2", "m1", "m2", "m4", "m8"]

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13})


def read_times(path):
    """{kernel: {n: seconds}}"""
    times = {}
    for line in open(path):
        r = line.split()
        if r:
            times.setdefault(r[0], {})[int(r[1])] = float(r[2])
    return times


for host in HOSTS:
    found = {t: read_times(f"{RESULTS}/{host}_{EXERCISE}{s}.txt") for t, s, _ in TYPES
             if os.path.exists(f"{RESULTS}/{host}_{EXERCISE}{s}.txt")}
    if not found:
        continue
    fig, axes = plt.subplots(1, len(found), figsize=(6 * len(found), 5.6), sharey=True, squeeze=False)
    top = 1
    for ax, (t, times) in zip(axes[0], found.items()):
        sew = dict((a, c) for a, _, c in TYPES)[t]
        lmuls = [l for l in LMULS if f"rvv_{l}" in times]
        ns = sorted(times["scalar"])
        colors = plt.cm.viridis([i / max(len(ns) - 1, 1) for i in range(len(ns))])
        for n, color in zip(ns, colors):
            sp = [times["scalar"][n] / times[f"rvv_{l}"][n] for l in lmuls]
            top = max(top, *sp)
            ax.plot(range(len(lmuls)), sp, "o-", color=color, label=str(n),
                    linewidth=2.5, markersize=8, markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xticks(range(len(lmuls)), lmuls)
        ax.set_xlabel("LMUL")
        ax.set_title(f"{t}  ({sew}" + (", sums in fp32 at 2 x LMUL" if t == "f16" and EXERCISE != "vector_add" else "") + ")",
                     fontsize=13, fontweight="bold")
        ax.axhline(1, color="0.5", linewidth=1, linestyle="--")
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("speedup of rvv over scalar")
    axes[0][0].set_ylim(0, top * 1.15)
    axes[0][0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}x"))
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=12, frameon=False, title=NLABEL)
    fig.suptitle(f"{BENCHMARK}\n{HOSTS[host]},  LMUL", fontsize=15, fontweight="bold")
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    out = f"{IMAGES}/{EXERCISE}_lmul_{host}.png"
    os.makedirs(IMAGES, exist_ok=True)
    plt.savefig(out, dpi=DPI)
    print("saved", out)
    plt.close(fig)
