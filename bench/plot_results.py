#!/usr/bin/env python3
"""Generate 4-way comparison and per-pass speedup plots from mkc_bench CSV results.

Usage:
    python3 bench/plot_results.py bench/results/core_per_pass.csv --out-dir bench/results/plots
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_benchmark_csv(path):
    meta = {}
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        data_lines = []
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                kv = stripped[1:].strip()
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    meta[k.strip()] = v.strip()
            else:
                data_lines.append(line)
        reader = csv.DictReader(data_lines)
        for row in reader:
            rows.append(
                {
                    "kernel": row["kernel"],
                    "variant": row["variant"],
                    "schedule_id": row["schedule_id"],
                    "N": int(row["N"]),
                    "time_ms_median": float(row["time_ms_median"]),
                    "gflops": float(row["gflops"]),
                    "pct_of_cublas": float(row["pct_of_cublas"]),
                    "max_abs_error": float(row["max_abs_error"]),
                }
            )
    return meta, rows


def pick_best_compiler_kernel(by_kernel):
    for candidate in ("mkc_autotuned", "mkc_full_vec4", "mkc_core_unrolled"):
        if candidate in by_kernel:
            return candidate
    raise ValueError("No optimized mkc compiler kernel found in CSV")


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_four_way(meta, rows, out_path):
    sizes = sorted({r["N"] for r in rows})
    by_kernel = defaultdict(dict)
    for r in rows:
        by_kernel[r["kernel"]][r["N"]] = r

    best_mkc = pick_best_compiler_kernel(by_kernel)
    best_label = {
        "mkc_autotuned": "mkc (Autotuned + float4)",
        "mkc_full_vec4": "mkc (Vectorized float4)",
        "mkc_core_unrolled": "mkc (5 Core Passes)",
    }.get(best_mkc, best_mkc)

    series = [
        ("hand_naive", "Handwritten Naive", "#94a3b8"),
        (best_mkc, best_label, "#2563eb"),
        ("hand_warptiling", "Handwritten Warptiling", "#10b981"),
        ("cublas", "cuBLAS (cublasSgemm)", "#f59e0b"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    x = list(range(len(sizes)))
    width = 0.20

    for idx, (kname, label, color) in enumerate(series):
        vals = [by_kernel[kname][n]["gflops"] if n in by_kernel[kname] else 0.0 for n in sizes]
        offsets = [xi + (idx - 1.5) * width for xi in x]
        bars = ax1.bar(offsets, vals, width=width, label=label, color=color, edgecolor="none")
        if kname == best_mkc:
            for b, v in zip(bars, vals):
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    v + 90,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color="#1e40af",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in sizes])
    ax1.set_xlabel("Matrix Size N (N x N x N FP32 GEMM)")
    ax1.set_ylabel("Throughput (GFLOP/s)")
    ax1.set_title("4-Way Throughput Comparison")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    style_axes(ax1)

    for kname, label, color in series[1:-1]:
        pcts = [by_kernel[kname][n]["pct_of_cublas"] if n in by_kernel[kname] else 0.0 for n in sizes]
        ax2.plot(x, pcts, marker="o", linewidth=2.2, label=label, color=color)
        for xi, p in zip(x, pcts):
            ax2.annotate(
                f"{p:.1f}%",
                (xi, p),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )

    ax2.axhline(100.0, linestyle="--", color="#f59e0b", linewidth=1.4, label="cuBLAS (100%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in sizes])
    ax2.set_xlabel("Matrix Size N")
    ax2.set_ylabel("% of cuBLAS Throughput")
    ax2.set_ylim(0, max(118.0, max(r["pct_of_cublas"] for r in rows) + 12.0))
    ax2.set_title("Efficiency Relative to cuBLAS")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    style_axes(ax2)

    gpu = meta.get("gpu_name", "NVIDIA GPU")
    cuda = meta.get("cuda_runtime_version", "")
    fig.suptitle(
        f"Matmul Kernel Compiler (mkc) — 4-Way Benchmark ({gpu}, CUDA {cuda})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_per_pass(meta, rows, out_path):
    sizes = sorted({r["N"] for r in rows})
    by_kernel = defaultdict(dict)
    for r in rows:
        by_kernel[r["kernel"]][r["N"]] = r

    candidate_stages = [
        ("mkc_naive_gen", "0. Naive", "#94a3b8"),
        ("mkc_core_thread_mapped", "1-2. Tile+Map", "#cbd5e1"),
        ("mkc_core_smem", "3. SMEM", "#60a5fa"),
        ("mkc_core_reg_blocked", "4. Reg Block", "#2563eb"),
        ("mkc_core_unrolled", "5. Unroll", "#1d4ed8"),
        ("mkc_full_vec4", "6. Vec4 (float4)", "#7c3aed"),
        ("mkc_autotuned", "7. Autotuned", "#059669"),
    ]
    stages = [(k, lbl, col) for (k, lbl, col) in candidate_stages if k in by_kernel]

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=180)
    x = list(range(len(sizes)))
    n_stages = len(stages)
    width = min(0.16, 0.80 / max(1, n_stages))

    for idx, (kname, label, color) in enumerate(stages):
        vals = [by_kernel[kname][n]["gflops"] if n in by_kernel[kname] else 0.0 for n in sizes]
        offset = (idx - (n_stages - 1) / 2.0) * width
        bars = ax.bar([xi + offset for xi in x], vals, width=width, label=label, color=color)
        if idx == n_stages - 1:
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 60,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color=color,
                )

    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlabel("Matrix Size N (N x N x N FP32 GEMM)")
    ax.set_ylabel("Throughput (GFLOP/s)")
    max_y = max(r["gflops"] for r in rows if r["kernel"] in {s[0] for s in stages})
    ax.set_ylim(0, max_y * 1.16)
    gpu = meta.get("gpu_name", "NVIDIA GPU")
    cuda = meta.get("cuda_runtime_version", "")
    legend_cols = 4 if n_stages > 5 else n_stages
    title_pad = 44 if n_stages > 5 else 28
    ax.set_title(
        f"mkc Per-Pass Optimization Progression ({gpu}, CUDA {cuda})",
        fontweight="bold",
        pad=title_pad,
    )
    ax.legend(
        frameon=False,
        ncol=legend_cols,
        fontsize=8.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )
    style_axes(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot mkc benchmark CSV results.")
    parser.add_argument("csv_path", help="Path to benchmark CSV produced by mkc_bench")
    parser.add_argument(
        "--out-dir",
        default="bench/results/plots",
        help="Output directory for generated PNG plots",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta, rows = load_benchmark_csv(args.csv_path)
    if not rows:
        raise SystemExit(f"No data rows found in {args.csv_path}")

    four_way_path = os.path.join(args.out_dir, "four_way_comparison.png")
    per_pass_path = os.path.join(args.out_dir, "per_pass_progression.png")
    plot_four_way(meta, rows, four_way_path)
    plot_per_pass(meta, rows, per_pass_path)
    print(f"Generated {four_way_path}")
    print(f"Generated {per_pass_path}")


if __name__ == "__main__":
    main()
