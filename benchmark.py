#!/usr/bin/env python3

import argparse
import csv
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap


ROOT = Path(__file__).resolve().parent
MIN_POINTS = 15
PROGRAMS = (
    ("cpu", "cpu.cpp", "cpu"),
    ("cpuparallel", "cpuparallel.cpp", "cpu"),
    ("cuda1", "cuda1.cu", "cuda"),
    ("cuda2", "cuda2.cu", "cuda"),
    ("cuda3", "cuda3.cu", "cuda"),
)
TIME_PATTERN = re.compile(r"Execution time:\s*([\d.eE+-]+)\s*ms")
CUDA2_TIME_PATTERN = re.compile(
    r"Calculation time including transfers:\s*([\d.eE+-]+)\s*ms"
)


def positive_int_list(value):
    try:
        values = [int(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("values must be comma-separated integers") from error
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("all values must be positive integers")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("values must not contain duplicates")
    return values


def positive_int(value):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def run_checked(command, cwd):
    completed = subprocess.run(
        command, cwd=cwd, text=True, capture_output=True, check=False
    )
    if completed.returncode:
        details = "\n".join(
            part for part in (completed.stdout, completed.stderr) if part
        )
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(map(str, command))}\n"
            f"{details}"
        )
    return completed.stdout, completed.stderr


def build_programs(build_dir):
    build_dir.mkdir(parents=True, exist_ok=True)
    binaries = {}
    for name, source, kind in PROGRAMS:
        compiler_name = "nvcc" if kind == "cuda" else "g++"
        compiler = shutil.which(compiler_name)
        if compiler is None:
            raise RuntimeError(f"Required compiler not found: {compiler_name}")
        binary = build_dir / name
        if kind == "cuda":
            command = [compiler, "-O2", "-std=c++14", "-lineinfo", str(ROOT / source), "-o", str(binary)]
        else:
            command = [compiler, "-O2", "-std=c++17", str(ROOT / source), "-o", str(binary)]
            if name == "cpuparallel":
                command.insert(1, "-pthread")
        print(f"Building {name}...")
        stdout, stderr = run_checked(command, ROOT)
        if stdout:
            print(stdout, end="")
        if stderr:
            print(stderr, end="", file=sys.stderr)
        binaries[name] = binary
    return binaries


def calculation_time_ms(program, output):
    if program == "cuda3":
        component_patterns = (
            r"H2D transfer time:\s*([\d.eE+-]+)\s*ms",
            r"Kernel time:\s*([\d.eE+-]+)\s*ms",
            r"D2H transfer time:\s*([\d.eE+-]+)\s*ms",
        )
        components = []
        for pattern in component_patterns:
            match = re.search(pattern, output)
            if match is None:
                raise RuntimeError(f"Could not parse {program} timing output:\n{output}")
            components.append(float(match.group(1)))
        return sum(components)

    pattern = CUDA2_TIME_PATTERN if program == "cuda2" else TIME_PATTERN
    match = pattern.search(output)
    if match is None:
        raise RuntimeError(f"Could not parse {program} timing output:\n{output}")
    return float(match.group(1))


def run_benchmark(program, binary, threads, elements, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [str(binary), str(threads), str(elements), str(MIN_POINTS)]
    stdout, stderr = run_checked(command, run_dir)
    if stderr:
        print(stderr, end="", file=sys.stderr)
    return calculation_time_ms(program, stdout)


def write_results(path, rows):
    fieldnames = (
        "experiment",
        "program",
        "threads",
        "elements",
        "min_points",
        "repeat",
        "x_variable",
        "x_value",
        "calculation_time_ms",
    )
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_graph(output_dir, rows):
    graph_paths = []
    experiments = (
        ("thread_count", "Thread count", "thread_count_results.png"),
        ("element_count", "Element count", "element_count_results.png"),
    )
    for experiment, x_label, filename in experiments:
        figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
        for program, _, _ in PROGRAMS:
            grouped = defaultdict(list)
            for row in rows:
                if row["experiment"] == experiment and row["program"] == program:
                    grouped[row["x_value"]].append(row["calculation_time_ms"])
            ordered = sorted(grouped.items())
            if ordered:
                x_values = [value for value, _ in ordered]
                times = [sum(samples) / len(samples) for _, samples in ordered]
                axis.plot(x_values, times, marker="o", label=program)
        axis.set_xlabel(x_label)
        axis.set_ylabel("Calculation time including transfers (ms)")
        axis.set_title(f"Calculation time by {x_label.lower()}")
        if experiment == "thread_count":
            thread_values = sorted(
                {row["x_value"] for row in rows if row["experiment"] == experiment}
            )
            axis.set_xscale("log", base=2)
            axis.set_xticks(thread_values, labels=[str(value) for value in thread_values])
        else:
            element_values = sorted(
                {row["x_value"] for row in rows if row["experiment"] == experiment}
            )
            axis.set_xticks(element_values, labels=[str(value) for value in element_values])
        axis.grid(True, alpha=0.3)
        axis.legend()
        graph_path = output_dir / filename
        figure.savefig(graph_path, dpi=160)
        plt.close(figure)
        graph_paths.append(graph_path)
    return graph_paths


def make_cluster_plot(input_csv, output_path):
    points = []
    with input_csv.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            points.append(
                (float(row["x"]), float(row["y"]), int(row["cluster"]))
            )
    if not points:
        raise RuntimeError(f"No cluster points found in {input_csv}")

    cluster_ids = sorted({cluster for _, _, cluster in points})
    cluster_codes = {cluster: index for index, cluster in enumerate(cluster_ids)}
    colors = []
    palette = plt.get_cmap("tab20", max(1, len(cluster_ids)))
    for index, cluster in enumerate(cluster_ids):
        colors.append("#888888" if cluster == -2 else palette(index))

    color_map = ListedColormap(colors)
    norm = BoundaryNorm(
        [index - 0.5 for index in range(len(cluster_ids) + 1)], len(cluster_ids)
    )
    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    scatter = axis.scatter(
        [x for x, _, _ in points],
        [y for _, y, _ in points],
        c=[cluster_codes[cluster] for _, _, cluster in points],
        cmap=color_map,
        norm=norm,
        s=12,
        alpha=0.8,
    )
    axis.set_xlabel("X coordinate")
    axis.set_ylabel("Y coordinate")
    axis.set_title("Serial CPU DBSCAN clusters")
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(True, alpha=0.2)

    colorbar = figure.colorbar(scatter, ax=axis, ticks=range(len(cluster_ids)))
    colorbar.ax.set_yticklabels(
        ["Noise" if cluster == -2 else f"Cluster {cluster}" for cluster in cluster_ids]
    )
    colorbar.set_label("DBSCAN label")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def create_nsight_reports(nsys, binaries, output_dir, threads, elements):
    report_dir = output_dir / "nsight"
    report_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for name, _, kind in PROGRAMS:
        if kind != "cuda":
            continue
        prefix = report_dir / f"{name}_t{threads}_n{elements}_m{MIN_POINTS}"
        run_dir = report_dir / f"run_{name}"
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            nsys,
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--force-overwrite=true",
            f"--output={prefix}",
            str(binaries[name]),
            str(threads),
            str(elements),
            str(MIN_POINTS),
        ]
        print(f"Profiling {name} with Nsight Systems...")
        run_checked(command, run_dir)
        report = Path(f"{prefix}.nsys-rep")
        if not report.is_file():
            raise RuntimeError(f"Nsight did not create the expected report: {report}")
        reports.append(report)
    return reports


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark the CPU and CUDA DBSCAN programs and profile CUDA runs."
    )
    parser.add_argument(
        "--cpu-thread-values",
        type=positive_int_list,
        default=[1, 2, 4, 8, 16, 32, 64],
        help="CPU thread counts for the first sweep (maximum 64)",
    )
    parser.add_argument(
        "--cuda-thread-values",
        type=positive_int_list,
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
        help="CUDA threads per block for the first sweep (maximum 1024)",
    )
    parser.add_argument(
        "--element-values",
        type=positive_int_list,
        default=[5000, 10000, 20000, 50000, 100000],
        help="element counts for the second sweep (large CPU runs can be slow)",
    )
    parser.add_argument("--thread-sweep-elements", type=positive_int, default=1000)
    parser.add_argument("--element-sweep-threads", type=positive_int, default=64)
    parser.add_argument("--repeats", type=positive_int, default=1)
    parser.add_argument("--profile-threads", type=positive_int, default=1024)
    parser.add_argument("--profile-elements", type=positive_int, default=1000)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("benchmark_output")
    )
    args = parser.parse_args()
    if max(args.cpu_thread_values) > 64:
        parser.error("CPU thread counts cannot exceed 64")
    if max(args.cuda_thread_values) > 1024 or args.profile_threads > 1024:
        parser.error("CUDA thread counts cannot exceed 1024")
    if args.element_sweep_threads > 64:
        parser.error("--element-sweep-threads cannot exceed 64")
    return args


def main():
    args = parse_args()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()

    nsys = shutil.which("nsys")
    if nsys is None:
        raise RuntimeError("Nsight Systems CLI not found; install nsys and retry.")

    binaries = build_programs(output_dir / "bin")
    configurations = []
    for program, _, kind in PROGRAMS:
        thread_values = (
            args.cpu_thread_values if kind == "cpu" else args.cuda_thread_values
        )
        for threads in thread_values:
            configurations.append(
                (
                    "thread_count",
                    program,
                    threads,
                    args.thread_sweep_elements,
                    threads,
                )
            )
    for program, _, _ in PROGRAMS:
        for elements in args.element_values:
            configurations.append(
                (
                    "element_count",
                    program,
                    args.element_sweep_threads,
                    elements,
                    elements,
                )
            )

    rows = []
    cluster_csv = None
    for experiment, program, threads, elements, y_value in configurations:
        for repeat in range(1, args.repeats + 1):
            print(
                f"Running {program}: {experiment}, threads={threads}, "
                f"elements={elements}, repeat={repeat}/{args.repeats}"
            )
            run_dir = (
                output_dir
                / "runs"
                / experiment
                / program
                / f"t{threads}_n{elements}_r{repeat}"
            )
            elapsed = run_benchmark(
                program,
                binaries[program],
                threads,
                elements,
                run_dir,
            )
            if program == "cpu" and experiment == "thread_count" and repeat == 1:
                cluster_csv = run_dir / "dbscan_serial_results.csv"
            rows.append(
                {
                    "experiment": experiment,
                    "program": program,
                    "threads": threads,
                    "elements": elements,
                    "min_points": MIN_POINTS,
                    "repeat": repeat,
                        "x_variable": "threads" if experiment == "thread_count" else "elements",
                        "x_value": y_value,
                    "calculation_time_ms": elapsed,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark_results.csv"
    write_results(csv_path, rows)
    graph_paths = make_graph(output_dir, rows)
    if cluster_csv is None or not cluster_csv.is_file():
        raise RuntimeError("The serial CPU run did not produce its cluster CSV.")
    cluster_graph_path = output_dir / "cluster_coordinates.png"
    make_cluster_plot(cluster_csv, cluster_graph_path)
    reports = create_nsight_reports(
        nsys,
        binaries,
        output_dir,
        args.profile_threads,
        args.profile_elements,
    )

    print(f"CSV: {csv_path}")
    for graph_path in graph_paths:
        print(f"Graph: {graph_path}")
    print(f"Cluster graph: {cluster_graph_path}")
    for report in reports:
        print(f"Nsight report: {report}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        sys.exit(f"Error: {error}")