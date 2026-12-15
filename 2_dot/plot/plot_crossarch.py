# Run locally, from the 2_dot folder:
#     python3 plot/plot_crossarch.py            results_solution/ -> images_solution/crossarch/
#
# Reads   results_solution/<host>_dot[_f64|_f16].txt of SG2044, A64FX, Grace
# Writes  images_solution/crossarch/dot_<type>_compare.png    one panel per machine: scalar, autovec,
#                                                               vector intrinsics of one type
#         images_solution/crossarch/dot_types_compare.png     one panel per machine: vector intrinsics
#                                                               of f64, f32, f16 (as plot.py)
#         images_solution/crossarch/dot_types_scalar_compare.png   as _types_compare, with the scalar
#                                                               times (gray bars) next to each type
#         IMAGES=<dir> writes the images there instead (e.g. outside the repo)
#         and the same with _sg2044_grace (the two machines of the slides)
# Times (bars, log) and speedups (lines, linear) have the same scale in every panel of an image.
# A type a machine does not support natively has an empty panel with a note.
import os
import sys
import matplotlib.pyplot as plt

EXERCISE = "dot"
BENCHMARK = "Dot product"  # first line of the title
XLABEL = "vector size n"

RESULTS = sys.argv[1] if len(sys.argv) > 1 else "results_solution"
IMAGES = os.environ.get("IMAGES", RESULTS.rstrip("/").replace("results", "images") + "/crossarch")
DPI = int(os.environ.get("DPI", 600))

# SG2044: the node with results (mc-peak-1 and mc-peak-2 are identical, one of them)
SG2044 = next((h for h in ("mc-peak-2", "mc-peak-1") if os.path.exists(f"{RESULTS}/{h}_{EXERCISE}.txt")), "mc-peak-2")
MACHINES = [(SG2044,      "Sophgo SG2044 (XuanTie C920)", "rvv", "RVV"),    # (host, name, vector kernel)
            ("a64fx",     "Fujitsu A64FX",                "sve", "SVE"),
            ("tau-1",     "NVIDIA Grace Superchip (Neoverse V2)", "sve", "SVE")]
COMPARES = [([SG2044, "a64fx", "tau-1"], "_compare"),
            ([SG2044, "tau-1"], "_compare_sg2044_grace")]
TYPES = [("f64", "_f64", "tab:purple"), ("f32", "", "tab:blue"), ("f16", "_f16", "tab:green")]
NOT_NATIVE = "f16 not native here\n(no fp16 widening FMA/add\nwithout SVE2)"

plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13})


def read_times(host, suffix):
    """{kernel: {n: seconds}}, or None if the file is missing."""
    p = f"{RESULTS}/{host}_{EXERCISE}{suffix}.txt"
    if not os.path.exists(p):
        return None
    times = {}
    for line in open(p):
        r = line.split()
        if r:
            times.setdefault(r[0], {})[int(r[1])] = float(r[2])
    return times


def speedup(times, name):
    ns = set(times.get(name, {})) & set(times.get("scalar", {}))
    return {n: times["scalar"][n] / times[name][n] for n in ns}


def draw(ax, bars, curves, title, all_n, ymax):
    """bars: [(label, color, {n: s}, hatch)]; curves: [(label, color, {n: speedup})]; returns the twin axis"""
    pos = {n: i for i, n in enumerate(all_n)}
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel(XLABEL)
    ax.set_xticks(range(len(all_n)), [str(n) for n in all_n])
    ax.set_xlim(-0.6, len(all_n) - 0.4)
    ax.set_yscale("log")
    ax.grid(True, which="major", axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    width = 0.8 / max(len(bars), 1)
    for i, (label, color, t, hatch) in enumerate(bars):
        ns = sorted(t)
        ax.bar([pos[n] + (i - (len(bars) - 1) / 2) * width for n in ns], [t[n] for n in ns], width,
               color=color, alpha=0.5 if hatch is None else 0.25, hatch=hatch, label=f"time {label}",
               edgecolor="white" if hatch is None else color, linewidth=1)
    ax2 = ax.twinx()
    for label, color, c in curves:
        ns = sorted(c)
        ax2.plot([pos[n] for n in ns], [c[n] for n in ns], "o-", color=color, label=f"speedup {label}",
                 linewidth=3.2, markersize=10, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    # value labels: at each n the highest curve above, the others below, stacked when they are close
    for n in all_n:
        vals = sorted(((c[n], color) for _, color, c in curves if n in c), reverse=True)
        below, prev = 0, None
        for i, (v, _) in enumerate(vals):
            if i == 0:
                dy, va = 11, "bottom"
            else:
                below = below + 1 if prev is not None and prev - v < 0.08 * ymax else 0
                dy, va = -13 - 19 * below, "top"
                prev = v
            if i == 0:
                prev = None
            ax2.annotate(f"{v:.0f}x" if v >= 10 else f"{v:.1f}x", (pos[n], v), textcoords="offset points",
                         xytext=(0, dy), ha="center", va=va, fontsize=11, fontweight="bold", color="0.1",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=4)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}x" if y >= 0 else ""))
    return ax2


def figure(panels, subtitle, out):
    """panels: [(machine name, bars, curves) or (machine name, None, None) for an unsupported type]"""
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6.6), squeeze=False)
    axes = axes[0]
    all_n = sorted(set().union(*(t for _, bars, _ in panels if bars for _, _, t, _ in bars)))
    times = [v for _, bars, _ in panels if bars for _, _, t, _ in bars for v in t.values()]
    speeds = [v for _, _, curves in panels if curves for _, _, c in curves for v in c.values()] + [1]
    twins, handles = [], {}
    for ax, (name, bars, curves) in zip(axes, panels):
        if bars is None:
            ax.set_title(name, fontsize=14, fontweight="bold", pad=10)
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.5, 0.5, NOT_NATIVE, ha="center", va="center", transform=ax.transAxes,
                    fontsize=14, color="0.4")
            continue
        ax2 = draw(ax, bars, curves, name, all_n, max(speeds) * 1.2)
        ax.set_ylim(min(times) / 2, max(times) * 2)
        ax2.set_ylim(-0.15 * max(speeds), max(speeds) * 1.2)   # room below 0x for the labels
        twins.append((ax, ax2))
        for a in (ax, ax2):
            for h, l in zip(*a.get_legend_handles_labels()):
                handles.setdefault(l, h)
    # axis labels only on the outer panels
    twins[0][0].set_ylabel("time [s]  (bars)")
    twins[0][0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))
    twins[-1][1].set_ylabel("speedup over scalar  (lines)")
    for ax, ax2 in twins[1:]:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))
    fig.suptitle(f"{BENCHMARK}\n{subtitle}", fontsize=16, fontweight="bold")
    # legend: same label = same color in every panel (RVV / SVE are written together)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(len(handles), 4),
               fontsize=12, frameon=False, handlelength=1.8, columnspacing=1.6)
    rows = (len(handles) + 3) // 4
    plt.tight_layout(rect=(0, 0.02 + 0.045 * rows, 1, 1))
    os.makedirs(IMAGES, exist_ok=True)
    plt.savefig(f"{IMAGES}/{out}", dpi=DPI)
    print("saved", f"{IMAGES}/{out}")
    plt.close(fig)


data = {host: {t: read_times(host, s) for t, s, _ in TYPES} for host, *_ in MACHINES}
info = {host: (name, vec, vname) for host, name, vec, vname in MACHINES}

for hosts, tag in COMPARES:
    if not all(data[h]["f32"] for h in hosts):
        print(f"skip {tag}: missing", [h for h in hosts if not data[h]["f32"]])
        continue
    # one image per type: scalar, autovec, vector intrinsics on each machine
    for t, _, _ in TYPES:
        if not any(data[h][t] for h in hosts):
            continue
        panels = []
        for h in hosts:
            name, vec, vname = info[h]
            times = data[h][t]
            if times is None:
                panels.append((name, None, None))
                continue
            kernels = [("scalar", "scalar", "tab:gray"), ("autovec", "autovec", "tab:orange"),
                       (vec, "RVV / SVE intrinsics", "tab:blue")]
            bars = [(label, color, times[k], None) for k, label, color in kernels if k in times]
            curves = [(label, color, speedup(times, k)) for k, label, color in kernels[1:] if k in times]
            panels.append((name, bars, curves))
        figure(panels, t, f"{EXERCISE}_{t}{tag}.png")

    # type comparison: vector intrinsics of each type (autovec hatched next to it)
    panels = []
    for h in hosts:
        name, vec, vname = info[h]
        bars, curves = [], []
        for t, _, color in TYPES:
            times = data[h][t]
            if times is None:
                continue
            if "autovec" in times:
                bars.append((f"autovec {t}", color, times["autovec"], "//"))
            bars.append((f"RVV / SVE {t}", color, times[vec], None))
            curves.append((f"RVV / SVE {t}", color, speedup(times, vec)))
        present = [t for t, _, _ in TYPES if data[h][t]]
        panels.append((f"{name}\n" + " / ".join(present), bars, curves))
    figure(panels, "f64 / f32 / f16", f"{EXERCISE}_types{tag}.png")

    # the same, with the scalar times of each type (gray, darker for wider types) before autovec and intrinsics
    GRAYS = {"f64": "0.25", "f32": "0.5", "f16": "0.7"}
    panels = []
    for h in hosts:
        name, vec, vname = info[h]
        bars, curves = [], []
        for t, _, color in TYPES:
            times = data[h][t]
            if times is None:
                continue
            bars.append((f"scalar {t}", GRAYS[t], times["scalar"], None))
            if "autovec" in times:
                bars.append((f"autovec {t}", color, times["autovec"], "//"))
            bars.append((f"RVV / SVE {t}", color, times[vec], None))
            curves.append((f"RVV / SVE {t}", color, speedup(times, vec)))
        present = [t for t, _, _ in TYPES if data[h][t]]
        panels.append((f"{name}\n" + " / ".join(present), bars, curves))
    figure(panels, "f64 / f32 / f16", f"{EXERCISE}_types_scalar{tag}.png")
