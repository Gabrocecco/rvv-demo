# Run locally, from the 1_vector_add folder:
#     python3 plot/plot.py               our results: results_solution/ -> images_solution/
#     python3 plot/plot.py my_results    your results: my_results/ -> my_images/
#
# Reads   <results>/<host>_vector_add_f64.txt, <host>_vector_add.txt (fp32), <host>_vector_add_f16.txt
#         (lines of ./vector_add:  kernel n seconds ...; any set of n works). Missing files
#         and lines that are not OK (a kernel not written yet) are skipped, so the
#         types you have written are plotted even if the others are not.
# Writes  <images>/<host>/vector_add_<type>_time_speedup_<host>.png   one type: scalar, autovec, rvv (or sve)
#           bars (left axis):   absolute time, grouped per n
#           lines (right axis): speedup of autovec and rvv over scalar
#         <images>/<host>/vector_add_types_<rvv|sve>_<host>.png            fp64 vs fp32 vs fp16:
#           bars:  time of autovec (hatched) and rvv per type
#           lines: speedup of rvv over the scalar code of the same type
import os
import sys
import matplotlib.pyplot as plt

EXERCISE = "vector_add"
BENCHMARK = "Vector add  c = a + b"                   # first line of the title
XLABEL = "vector size n"

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results_solution"
IMAGES = RESULTS.rstrip("/").replace("results", "images")
DPI = int(os.environ.get("DPI", 600))

HOSTS = {"mc-peak-2": "Sophgo SG2044 (XuanTie C920)",
         "mc-peak-1": "Sophgo SG2044 (XuanTie C920)",
         "a64fx":     "Fujitsu A64FX",                           # our results only (SVE)
         "tau-1":     "NVIDIA Grace Superchip (Neoverse V2)"}    # our results only (SVE)
TYPES = [("f64", "_f64", "tab:purple"),                 # (type, file suffix, color in the type comparison)
         ("f32", "", "tab:blue"),
         ("f16", "_f16", "tab:green")]
KERNELS = [("scalar", "scalar", "tab:gray"),             # C code, -fno-tree-vectorize (baseline)
           ("autovec", "autovec", "tab:orange"),         # same C code, auto-vectorized by gcc
           ("rvv", "RVV intrinsics", "tab:blue"),         # SG2044
           ("sve", "SVE intrinsics", "tab:blue")]         # Grace, A64FX (our results)

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13})


def path(host, suffix):
    return f"{RESULTS}/{host}_{EXERCISE}{suffix}.txt"


def read_times(host, suffix):
    """{kernel: {n: seconds}} of one results file."""
    times = {}
    for line in open(path(host, suffix)):
        r = line.split()
        if len(r) >= 3 and r[-1] == "OK":
            times.setdefault(r[0], {})[int(r[1])] = float(r[2])
        elif r:
            print(f"skipped (not OK) in {path(host, suffix)}: {line.strip()}")
    return times


def draw(ax, bars, curves, title):
    """bars: [(label, color, {n: seconds}[, hatch])]; curves: [(label, color, {n: speedup})]"""
    bars = [b if len(b) == 4 else (*b, None) for b in bars]
    all_n = sorted(set().union(*(b[2] for b in bars)))
    pos = {n: i for i, n in enumerate(all_n)}
    width = 0.8 / len(bars)
    for i, (label, color, t, hatch) in enumerate(bars):
        ns = sorted(t)
        ax.bar([pos[n] + (i - (len(bars) - 1) / 2) * width for n in ns], [t[n] for n in ns], width,
               color=color, alpha=0.5 if hatch is None else 0.25, hatch=hatch, label=f"time {label}",
               edgecolor="white" if hatch is None else color, linewidth=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_ylabel("time [s]  (bars)")
    ax.set_xlabel(XLABEL)
    ax.set_xticks(range(len(all_n)), [str(n) for n in all_n])
    ax.set_xlim(-0.6, len(all_n) - 0.4)
    ax.set_title(f"{BENCHMARK}\n{title}", fontsize=15, fontweight="bold", pad=16)
    ax.grid(True, which="major", axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    for label, color, c in curves:
        ns = sorted(c)
        ax2.plot([pos[n] for n in ns], [c[n] for n in ns], "o-", color=color, label=f"speedup {label}",
                 linewidth=3.2, markersize=10, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    # value labels: at each n the highest curve is labelled above, the others below
    for key, (_, _, c) in enumerate(curves):
        for n, v in c.items():
            above = all(v >= o.get(n, 0) for k, (_, _, o) in enumerate(curves) if k != key)
            ax2.annotate(f"{v:.0f}x" if v >= 10 else f"{v:.1f}x", (pos[n], v), textcoords="offset points",
                         xytext=(0, 11 if above else -13), ha="center", va="bottom" if above else "top",
                         fontsize=12, fontweight="bold", color="0.1",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=4)
    values = [v for _, _, c in curves for v in c.values()] + [1]
    ax2.set_ylim(0, max(values) * 1.2)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}x"))
    ax2.set_ylabel("speedup over scalar  (lines)")
    return ax2


def save(fig, ax, ax2, out):
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, fontsize=12,
               frameon=False, handlelength=1.8, columnspacing=1.6)
    rows = (len(l1 + l2) + 1) // 2                        # legend rows (2 columns)
    plt.tight_layout(rect=(0, 0.04 + 0.04 * rows, 1, 1))
    out = f"{IMAGES}/{out}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=DPI)
    print("saved", out)
    plt.close(fig)


def speedup(times, name):
    ns = set(times.get(name, {})) & set(times.get("scalar", {}))
    return {n: times["scalar"][n] / times[name][n] for n in ns}


for host in HOSTS:
    found = {t: read_times(host, s) for t, s, _ in TYPES if os.path.exists(path(host, s))}
    found = {t: times for t, times in found.items() if times}     # empty file: build failed

    # one image per type: scalar, autovec, rvv (as the students' plot)
    for t, times in found.items():
        fig, ax = plt.subplots(figsize=(8, 6.6))
        bars = [(label, color, times[name]) for name, label, color in KERNELS if name in times]
        curves = [(label, color, speedup(times, name)) for name, label, color in KERNELS
                  if name != "scalar" and name in times and "scalar" in times]
        ax2 = draw(ax, bars, curves, f"{HOSTS[host]},  {t}")
        save(fig, ax, ax2, f"{host}/{EXERCISE}_{t}_time_speedup_{host}.png")

    # type comparison: vector intrinsics of each type, speedup over the scalar code of the same type
    vec = "sve" if any("sve" in times for times in found.values()) else "rvv"
    if sum(vec in times for times in found.values()) > 1:     # at least two types with it OK
        fig, ax = plt.subplots(figsize=(8, 6.6))
        bars = []                                       # per type: autovec (hatched), then the intrinsics
        for t, _, color in TYPES:
            if t in found and vec in found[t] and "autovec" in found[t]:
                bars.append((f"autovec {t}", color, found[t]["autovec"], "//"))
            if t in found and vec in found[t]:
                bars.append((f"{vec} {t}", color, found[t][vec]))
        curves = [(f"{vec} {t}", color, speedup(found[t], vec)) for t, _, color in TYPES
                  if t in found and vec in found[t] and "scalar" in found[t]]
        ax2 = draw(ax, bars, curves, f"{HOSTS[host]},  " + " / ".join(t for t, _, _ in TYPES if t in found and vec in found[t]))
        save(fig, ax, ax2, f"{host}/{EXERCISE}_types_{vec}_{host}.png")
