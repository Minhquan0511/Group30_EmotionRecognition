"""Tổng hợp mean ± std cho các thí nghiệm FER-2013 nhiều seed."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
VARIANTS = {
    "baselines_weighted": {"class_weight": True, "summary_type": "list"},
    "resnet18_weighted": {"class_weight": True, "summary_type": "single"},
    "resnet18_unweighted": {"class_weight": False, "summary_type": "single"},
}
DISPLAY_NAMES = {
    "softmax_weighted": "Softmax",
    "mlp_weighted": "MLP",
    "cnn_weighted": "CNN nhỏ",
    "resnet18_weighted": "ResNet18 có trọng số",
    "resnet18_unweighted": "ResNet18 không trọng số",
}
METRICS = ["best_val_macro_f1", "test_accuracy", "test_macro_f1", "training_seconds"]


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return float(array.mean()), std


def find_runs(root: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    runs: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    for variant, config in VARIANTS.items():
        variant_dir = root / variant
        if not variant_dir.exists():
            continue
        for seed_dir in sorted(variant_dir.glob("seed_*")):
            seed = int(seed_dir.name.split("_", 1)[1])
            summary_path = seed_dir / "summary.json"
            if not summary_path.exists():
                continue
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            summaries = loaded if config["summary_type"] == "list" else [loaded]
            for summary in summaries:
                model = str(summary["model"])
                method = f"{model}_{'weighted' if config['class_weight'] else 'unweighted'}"
                row = {
                    "method": method,
                    "display_name": DISPLAY_NAMES[method],
                    "model": model,
                    "class_weight": bool(config["class_weight"]),
                    "seed": seed,
                }
                row.update({metric: float(summary[metric]) for metric in METRICS})
                runs.append(row)

                metrics_name = f"{model}_test_metrics.json" if model != "resnet18" else "resnet18_test_metrics.json"
                metrics_path = seed_dir / metrics_name
                if metrics_path.exists():
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                    for class_name, values in metrics["classes"].items():
                        class_rows.append({
                            "method": method,
                            "display_name": DISPLAY_NAMES[method],
                            "seed": seed,
                            "class": class_name,
                            "precision": float(values["precision"]),
                            "recall": float(values["recall"]),
                            "f1": float(values["f1"]),
                            "support": int(values["support"]),
                        })
    return runs, class_rows


def aggregate(runs: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in runs:
        grouped[str(row["method"])].append(row)
    output = []
    for method, rows in grouped.items():
        result: dict[str, object] = {
            "method": method,
            "display_name": rows[0]["display_name"],
            "model": rows[0]["model"],
            "class_weight": rows[0]["class_weight"],
            "n_seeds": len(rows),
            "seeds": [int(row["seed"]) for row in rows],
        }
        for metric in METRICS:
            mean, std = mean_std([float(row[metric]) for row in rows])
            result[f"{metric}_mean"] = round(mean, 6)
            result[f"{metric}_std"] = round(std, 6)
        output.append(result)
    order = list(DISPLAY_NAMES)
    return sorted(output, key=lambda row: order.index(str(row["method"])))


def aggregate_classes(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["method"]), str(row["class"]))].append(row)
    output = []
    for (method, class_name), group in grouped.items():
        result = {
            "method": method,
            "display_name": group[0]["display_name"],
            "class": class_name,
            "n_seeds": len(group),
            "support": int(group[0]["support"]),
        }
        for metric in ("precision", "recall", "f1"):
            mean, std = mean_std([float(row[metric]) for row in group])
            result[f"{metric}_mean"] = round(mean, 6)
            result[f"{metric}_std"] = round(std, 6)
        output.append(result)
    method_order = list(DISPLAY_NAMES)
    class_order = {name: index for index, name in enumerate(CLASS_NAMES)}
    return sorted(output, key=lambda row: (method_order.index(str(row["method"])), class_order[str(row["class"])]))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_model_comparison(summary: list[dict[str, object]], path: Path) -> None:
    methods = [
        "softmax_weighted",
        "mlp_weighted",
        "cnn_weighted",
        "resnet18_weighted",
        "resnet18_unweighted",
    ]
    selected = [next(row for row in summary if row["method"] == method) for method in methods]
    x = np.arange(len(selected))
    width = 0.34
    figure, axis = plt.subplots(figsize=(9.6, 4.8))
    for offset, metric, label, color in (
        (-width / 2, "test_accuracy", "Accuracy", "#7A6A9C"),
        (width / 2, "test_macro_f1", "Macro-F1", "#E4573D"),
    ):
        means = [100 * float(row[f"{metric}_mean"]) for row in selected]
        stds = [100 * float(row[f"{metric}_std"]) for row in selected]
        bars = axis.bar(x + offset, means, width, yerr=stds, capsize=4, label=label, color=color)
        axis.bar_label(bars, labels=[f"{value:.1f}" for value in means], padding=3, fontsize=9)
    axis.set_xticks(x, ["Softmax", "MLP", "CNN nhỏ", "RN18 có TL", "RN18 không TL"])
    axis.set_ylabel("Điểm số (%)")
    axis.set_ylim(0, 75)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_ablation(summary: list[dict[str, object]], path: Path) -> None:
    methods = ["resnet18_unweighted", "resnet18_weighted"]
    selected = [next(row for row in summary if row["method"] == method) for method in methods]
    x = np.arange(2)
    width = 0.34
    figure, axis = plt.subplots(figsize=(6.8, 4.4))
    for offset, metric, label, color in (
        (-width / 2, "test_accuracy", "Accuracy", "#7A6A9C"),
        (width / 2, "test_macro_f1", "Macro-F1", "#E4573D"),
    ):
        means = [100 * float(row[f"{metric}_mean"]) for row in selected]
        stds = [100 * float(row[f"{metric}_std"]) for row in selected]
        bars = axis.bar(x + offset, means, width, yerr=stds, capsize=4, label=label, color=color)
        axis.bar_label(bars, labels=[f"{value:.1f}" for value in means], padding=3, fontsize=10)
    axis.set_xticks(x, ["Không trọng số lớp", "Có trọng số lớp"])
    axis.set_ylabel("Điểm số (%)")
    axis.set_ylim(0, 75)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_per_class(class_summary: list[dict[str, object]], path: Path) -> None:
    methods = ["cnn_weighted", "resnet18_weighted", "resnet18_unweighted"]
    labels = ["CNN nhỏ", "ResNet18 có trọng số", "ResNet18 không trọng số"]
    colors = ["#B9B3C6", "#E4573D", "#7A6A9C"]
    x = np.arange(len(CLASS_NAMES))
    width = 0.25
    figure, axis = plt.subplots(figsize=(10.5, 4.8))
    for index, (method, label, color) in enumerate(zip(methods, labels, colors)):
        selected = [
            next(row for row in class_summary if row["method"] == method and row["class"] == class_name)
            for class_name in CLASS_NAMES
        ]
        means = [100 * float(row["f1_mean"]) for row in selected]
        stds = [100 * float(row["f1_std"]) for row in selected]
        axis.bar(x + (index - 1) * width, means, width, yerr=stds, capsize=3,
                 label=label, color=color)
    axis.set_xticks(x, CLASS_NAMES)
    axis.set_ylabel("F1 (%)")
    axis.set_ylim(0, 95)
    axis.legend(ncol=3, loc="upper center")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_aggregate_confusions(root: Path, output_dir: Path) -> None:
    pairs = [
        ("baselines_weighted", "softmax", "baselines_weighted", "mlp", "confusion_softmax_mlp.png"),
        ("baselines_weighted", "cnn", "resnet18_unweighted", "resnet18", "confusion_cnn_resnet.png"),
    ]
    for left_variant, left_model, right_variant, right_model, filename in pairs:
        matrices = []
        for variant, model in ((left_variant, left_model), (right_variant, right_model)):
            collected = []
            metrics_name = f"{model}_test_metrics.json" if model != "resnet18" else "resnet18_test_metrics.json"
            for metrics_path in sorted((root / variant).glob(f"seed_*/{metrics_name}")):
                payload = json.loads(metrics_path.read_text(encoding="utf-8"))
                collected.append(np.asarray(payload["confusion_matrix"], dtype=np.float64))
            mean_matrix = np.mean(collected, axis=0)
            normalized = mean_matrix / np.maximum(mean_matrix.sum(axis=1, keepdims=True), 1.0)
            matrices.append(normalized * 100.0)
        figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
        titles = [DISPLAY_NAMES[f"{left_model}_weighted"], DISPLAY_NAMES[
            "resnet18_unweighted" if right_model == "resnet18" else f"{right_model}_weighted"
        ]]
        for axis, matrix, title in zip(axes, matrices, titles):
            image = axis.imshow(matrix, cmap="Purples", vmin=0, vmax=100)
            axis.set_title(title)
            axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35, ha="right")
            axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
            axis.set_xlabel("Dự đoán")
            axis.set_ylabel("Nhãn thật")
            for row in range(len(CLASS_NAMES)):
                for column in range(len(CLASS_NAMES)):
                    value = matrix[row, column]
                    axis.text(column, row, f"{value:.0f}", ha="center", va="center",
                              fontsize=7, color="white" if value >= 50 else "black")
        figure.colorbar(image, ax=axes, fraction=0.025, pad=0.03, label="Tỉ lệ theo hàng (%)")
        figure.subplots_adjust(left=0.07, right=0.92, bottom=0.22, top=0.90, wspace=0.28)
        figure.savefig(output_dir / filename, dpi=180)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/multiseed"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    runs, class_rows = find_runs(args.root)
    if not runs:
        raise RuntimeError(f"Không tìm thấy kết quả trong {args.root}")
    summary = aggregate(runs)
    class_summary = aggregate_classes(class_rows)
    write_csv(args.root / "per_run_results.csv", runs)
    write_csv(args.root / "aggregate_summary.csv", summary)
    write_csv(args.root / "per_class_summary.csv", class_summary)
    (args.root / "aggregate_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.root / "per_class_summary.json").write_text(
        json.dumps(class_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if all(any(row["method"] == method for row in summary) for method in
           ("softmax_weighted", "mlp_weighted", "cnn_weighted", "resnet18_weighted")):
        plot_model_comparison(summary, args.root / "model_comparison_mean_std.png")
    if all(any(row["method"] == method for row in summary) for method in
           ("resnet18_weighted", "resnet18_unweighted")):
        plot_ablation(summary, args.root / "class_weight_ablation.png")
    if class_summary:
        plot_per_class(class_summary, args.root / "per_class_f1_mean_std.png")
        plot_aggregate_confusions(args.root, args.root)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
