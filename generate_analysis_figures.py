"""Generate human-readable figures for the final TCC2 volume."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figure_style import scale_text_for_full_width


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "Manchester_processed"
FIGURE_DIR = ROOT / "figures"
REQUIRED_REPORTS = (
    "reproduced_baseline_7d_glucose.json",
    "reproduced_lopo_3d_glucose_ridge.json",
    "reproduced_lopo_7d_glucose_ridge.json",
    "reproduced_lopo_14d_glucose_ridge.json",
    "reproduced_lopo_3d_sleep_summary_ridge.json",
    "reproduced_lopo_7d_sleep_summary_ridge.json",
    "reproduced_lopo_14d_sleep_summary_ridge.json",
    "feature_combination_lopo_7d.json",
)


def load(name: str) -> dict:
    return json.loads((REPORT_DIR / name).read_text(encoding="utf-8"))


def validate_required_reports(report_dir: Path = REPORT_DIR) -> None:
    missing = [
        filename
        for filename in REQUIRED_REPORTS
        if not (report_dir / filename).is_file()
    ]
    if missing:
        missing_list = "\n".join(f"- {filename}" for filename in missing)
        raise FileNotFoundError(
            "Missing reports required by generate_analysis_figures.py:\n"
            f"{missing_list}\n"
            "Generate them using the commands in README.md, section '7. Figuras'."
        )


def save_lopo_comparison() -> Path:
    configurations = [
        ("Glicose", "reproduced_lopo_7d_glucose_ridge.json"),
        ("Resumo diário\nde sono", "reproduced_lopo_7d_sleep_summary_ridge.json"),
        ("Telemetria pontual\ndo relógio", "reproduced_lopo_7d_sleep_step_stress_clean.json"),
    ]
    combination_report = load("feature_combination_lopo_7d.json")
    metrics = ["mae", "rmse", "r2"]
    values = {
        metric: {"XGBoost": [], "Random Forest": [], "Ridge": []}
        for metric in metrics
    }
    for _, filename in configurations:
        if filename == "reproduced_lopo_7d_sleep_step_stress_clean.json":
            report = next(
                result
                for result in combination_report["results"]
                if result["groups"] == ["glucose", "sleep_ts"]
            )
            report = {"models": report["models"]}
        else:
            report = load(filename)
        for metric in metrics:
            for model in values[metric]:
                values[metric][model].append(
                    report["models"][model]["pooled_regression"][metric]
                )

    FIGURE_DIR.mkdir(exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    x = np.arange(len(configurations))
    width = 0.78
    models = ["XGBoost", "Random Forest", "Ridge"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    labels = [
        "Glicose",
        "+ sono",
        "+ relógio",
    ]
    for axis, metric in zip(axes, metrics):
        for model_index, (model, color) in enumerate(zip(models, colors)):
            offset = (model_index - 1) * width / 3
            axis.bar(
                x + offset,
                values[metric][model],
                width / 3,
                label=model,
                color=color,
            )
        axis.set_title(metric.upper())
        axis.set_xticks(x, labels)
        axis.tick_params(axis="x", labelsize=8)
        for tick in axis.get_xticklabels():
            tick.set_horizontalalignment("center")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.set_ylim(bottom=0)
    axes[0].set_ylabel("Valor da métrica")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=len(models),
        fontsize=8,
    )
    figure.suptitle(
        "Validação LOPO de 7 dias: configurações multimodais (228 janelas)",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.84))
    scale_text_for_full_width(figure)
    output = FIGURE_DIR / "lopo_7d_comparison.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def save_horizon_comparison() -> Path:
    horizons = [3, 7, 14]
    reports = {
        "Glicose": [load(f"reproduced_lopo_{days}d_glucose_ridge.json") for days in horizons],
        "Sono diário": [
            load(f"reproduced_lopo_{days}d_sleep_summary_ridge.json") for days in horizons
        ],
    }
    FIGURE_DIR.mkdir(exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.0), constrained_layout=True)
    model_colors = {
        "XGBoost": "#4C78A8",
        "Random Forest": "#F58518",
        "Ridge": "#54A24B",
    }
    window_counts = {3: 536, 7: 228, 14: 109}
    for model in ["XGBoost", "Random Forest", "Ridge"]:
        for label, model_reports in reports.items():
            marker = "o" if label == "Glicose" else "s"
            linestyle = "-" if label == "Glicose" else "--"
            axes[0].plot(
                horizons,
                [report["models"][model]["pooled_regression"]["mae"] for report in model_reports],
                marker=marker,
                linestyle=linestyle,
                color=model_colors[model],
                label=f"{label} — {model}",
            )
            axes[1].plot(
                horizons,
                [report["models"][model]["pooled_regression"]["r2"] for report in model_reports],
                marker=marker,
                linestyle=linestyle,
                color=model_colors[model],
                label=f"{label} — {model}",
            )
    for axis, title in zip(axes, ["MAE por horizonte", "$R^2$ por horizonte"]):
        axis.set_title(title)
        axis.set_xlabel("Janela (dias)")
        axis.set_xticks(horizons)
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
    for days in horizons:
        axes[0].annotate(
            f"{window_counts[days]}",
            (days, axes[0].get_ylim()[0]),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[0].set_ylabel("MAE (menor é melhor)")
    axes[1].set_ylabel("$R^2$ (maior é melhor)")
    axes[1].legend(fontsize=7, loc="best")
    figure.suptitle("Generalização LOPO nos horizontes temporais", fontsize=13)
    scale_text_for_full_width(figure)
    output = FIGURE_DIR / "lopo_horizons_comparison.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def save_proxy_distribution() -> Path:
    report = load("reproduced_baseline_7d_glucose.json")
    classes = [str(value) for value in range(6)]
    train = [report["train_score_distribution"][value] for value in classes]
    test = [report["test_score_distribution"][value] for value in classes]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    x = np.arange(6)
    width = 0.38

    train_bars = axes[0].bar(x - width / 2, train, width, label="Treino", color="#4C78A8")
    test_bars = axes[0].bar(x + width / 2, test, width, label="Teste", color="#F58518")
    axes[0].bar_label(train_bars, padding=2, fontsize=8)
    axes[0].bar_label(test_bars, padding=2, fontsize=8)
    axes[0].set_title("Distribuição ordinal do proxy")
    axes[0].set_xlabel("Classe do risk_score")
    axes[0].set_xticks(x, classes)
    axes[0].set_ylabel("Número de janelas")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    axes[0].legend()

    train_binary = report["train_class_distribution"]
    test_binary = report["test_class_distribution"]
    train_values = [train_binary["0"], train_binary["1"]]
    test_values = [test_binary["0"], test_binary["1"]]
    binary_x = np.arange(2)
    binary_train = axes[1].bar(
        binary_x - width / 2,
        [100 * value / sum(train_values) for value in train_values],
        width,
        label="Treino",
        color="#4C78A8",
    )
    binary_test = axes[1].bar(
        binary_x + width / 2,
        [100 * value / sum(test_values) for value in test_values],
        width,
        label="Teste",
        color="#F58518",
    )
    axes[1].bar_label(binary_train, fmt="%.1f%%", padding=2, fontsize=8)
    axes[1].bar_label(binary_test, fmt="%.1f%%", padding=2, fontsize=8)
    axes[1].set_title("Limiar binário risk_score >= 1")
    axes[1].set_xticks(binary_x, ["Negativa (0)", "Positiva (1–5)"])
    axes[1].set_ylim(0, 100)
    axes[1].set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)

    figure.suptitle("Desbalanceamento do proxy na janela de 7 dias", fontsize=14)
    scale_text_for_full_width(figure)
    FIGURE_DIR.mkdir(exist_ok=True)
    output = FIGURE_DIR / "proxy_distribution_7d.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def save_pipeline() -> Path:
    FIGURE_DIR.mkdir(exist_ok=True)
    figure, axis = plt.subplots(figsize=(15, 7))
    axis.axis("off")
    steps = [
        ("Base T1D-UOM", "CGM e dados\npor código"),
        ("Auditoria", "bins de 5 min\ncobertura e\nlacunas"),
        ("Janelas\nsupervisionadas", "atributos de t\nproxy de t + 1\n3, 7 e 14 dias"),
        ("Modelos globais", "XGBoost\nRandom Forest\nRidge"),
    ]
    positions = np.linspace(0.13, 0.87, len(steps))
    top_y = 0.75
    for index, ((title, detail), x) in enumerate(zip(steps, positions)):
        axis.text(
            x,
            top_y,
            f"{title}\n\n{detail}",
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#e8f1f8", "edgecolor": "#39739d"},
        )
        if index < len(steps) - 1:
            axis.annotate(
                "",
                xy=(positions[index + 1] - 0.09, top_y),
                xytext=(x + 0.09, top_y),
                arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#39739d"},
            )
    validation_nodes = [
        (
            0.30,
            "Validação temporal\n70/30",
            "janelas iniciais por código\n"
            "teste nos 30% finais",
        ),
        (
            0.72,
            "LOPO aninhado\n7 dias",
            "externo: código retido\n"
            "interno: seleção por MAE macro\n"
            "parâmetros fixos × ajustados",
        ),
    ]
    for index, (x, title, detail) in enumerate(validation_nodes):
        axis.text(
            x,
            0.27,
            f"{title}\n\n{detail}",
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#edf5e8", "edgecolor": "#5c8741"},
        )
        axis.annotate(
            "",
            xy=(x, 0.44 if index == 0 else 0.46),
            xytext=(positions[-1], 0.59),
            arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#39739d"},
        )
    axis.set_title(
        "Pipeline reprodutível: comparação e validação por código",
        fontsize=14,
        pad=14,
    )
    scale_text_for_full_width(figure)
    output = FIGURE_DIR / "analysis_pipeline.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def save_nested_multimodal_tuning_comparison() -> list[Path]:
    report = load("nested_lopo_multimodal_tuning_7d.json")
    feature_sets = report["feature_sets"]
    feature_names = [
        "glucose",
        "glucose_sleep_summary",
        "glucose_nutrition",
        "glucose_sleep_summary_nutrition",
    ]
    model_names = ["XGBoost", "Random Forest", "Ridge"]
    model_colors = ["#4C78A8", "#F58518", "#54A24B"]
    labels = [
        "Glicose",
        "+ sono",
        "+ nutr.",
        "+ sono +\nnutr.",
    ]
    metrics = [
        ("mae", "MAE (menor é melhor)"),
        ("rmse", "RMSE (menor é melhor)"),
        ("r2", "$R^2$ (maior é melhor)"),
    ]
    x = np.arange(len(feature_names))
    width = 0.78 / len(model_names)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for axis, (metric, ylabel) in zip(axes, metrics):
        for model_index, (model_name, color) in enumerate(
            zip(model_names, model_colors)
        ):
            values = [
                feature_sets[feature_set]["comparison"][model_name]["tuned"][
                    "pooled"
                ]["regression"][metric]
                for feature_set in feature_names
            ]
            offset = (model_index - (len(model_names) - 1) / 2) * width
            axis.bar(
                x + offset,
                values,
                width,
                label=model_name,
                color=color,
            )
        axis.set_ylabel(ylabel)
        axis.set_xticks(x, labels)
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        if metric != "r2":
            axis.set_ylim(bottom=0)
    participant_counts = {
        feature_sets[feature_set]["n_participants"] for feature_set in feature_names
    }
    window_counts = {
        feature_sets[feature_set]["n_windows"] for feature_set in feature_names
    }
    if len(participant_counts) != 1 or len(window_counts) != 1:
        raise ValueError(
            "Multimodal tuned figures require the same cohort and windows "
            "for every feature set."
        )
    figure.suptitle(
        "Nested LOPO ajustado por modalidade "
        f"({next(iter(participant_counts))} códigos, "
        f"{next(iter(window_counts))} janelas)",
        fontsize=13,
        y=0.99,
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(model_names),
        fontsize=8,
    )
    scale_text_for_full_width(figure)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    filename = "nested_lopo_multimodal_tuned_metrics.png"
    output = FIGURE_DIR / filename
    FIGURE_DIR.mkdir(exist_ok=True)
    volume_output = ROOT / "volumefinal" / "figuras" / filename
    volume_output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    figure.savefig(volume_output, dpi=220, bbox_inches="tight")
    plt.close(figure)

    comparisons = report["paired_feature_comparisons"]
    rows = []
    for feature_set in feature_names[1:]:
        for model_name, comparison in comparisons[feature_set]["models"].items():
            rows.append(
                (
                    feature_sets[feature_set]["feature_set_label"],
                    model_name,
                    comparison,
                )
            )
    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    y = np.arange(len(rows))
    colors = {
        model_name: color for model_name, color in zip(model_names, model_colors)
    }
    for position, (feature_set, model_name, result) in enumerate(rows):
        mean = result["mean_mae_difference_first_minus_second"]
        lower = mean - result["ci_95_lower"]
        upper = result["ci_95_upper"] - mean
        axis.errorbar(
            mean,
            position,
            xerr=[[lower], [upper]],
            fmt="o",
            color=colors[model_name],
            capsize=3,
        )
    axis.axvline(0, color="black", linewidth=1, linestyle="--")
    axis.set_yticks(
        y,
        [
            f"{feature_name} — {model_name}"
            for feature_name, model_name, _ in rows
        ],
    )
    axis.invert_yaxis()
    axis.set_xlabel("Δ MAE (modalidade − glicose; IC bootstrap 95%)")
    axis.set_title("Comparação por código nos mesmos folds externos")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    scale_text_for_full_width(figure)
    filename = "nested_lopo_multimodal_paired_mae.png"
    output_delta = FIGURE_DIR / filename
    volume_delta = ROOT / "volumefinal" / "figuras" / filename
    figure.savefig(output_delta, dpi=220, bbox_inches="tight")
    figure.savefig(volume_delta, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return [output, volume_output, output_delta, volume_delta]


def save_therapy_subgroup_figures() -> list[Path]:
    analysis = load("therapy_subgroup_analysis_7d.json")["analyses"][
        "glucose_17_participant_cohort"
    ]
    groups = ["MDI", "Bomba", "Não informado"]
    colors = {"MDI": "#4C78A8", "Bomba": "#F58518", "Não informado": "#9D9D9D"}
    display_groups = {
        "MDI": "MDI",
        "Bomba": "Bomba",
        "Não informado": "Não inf.",
    }
    models = ["XGBoost", "Random Forest", "Ridge"]
    x = np.arange(len(groups))

    figure, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    for axis, model in zip(axes, models):
        for position, group in enumerate(groups):
            summary = analysis["groups"][group][model]
            participant_values = [
                values["mae_tuned"]
                for values in summary["per_participant"].values()
            ]
            if not participant_values:
                continue
            jitter = np.linspace(-0.08, 0.08, len(participant_values))
            axis.scatter(
                position + jitter,
                participant_values,
                color=colors[group],
                alpha=0.72,
                s=30,
                zorder=2,
            )
            interval = summary["bootstrap_95_ci_macro_mae"]
            if interval is not None:
                mean = summary["macro_mae"]
                axis.errorbar(
                    position,
                    mean,
                    yerr=[[mean - interval[0]], [interval[1] - mean]],
                    fmt="D",
                    color="black",
                    capsize=4,
                    markersize=5,
                    zorder=3,
                )
        axis.set_title(model)
        axis.set_xticks(
            x,
            [
                f"{display_groups[group]}\n"
                f"(n={analysis['groups'][group][model]['n_participants']})"
                for group in groups
            ],
        )
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.set_xlabel("Perfil terapêutico")
    axes[0].set_ylabel("MAE por código (menor é melhor)")
    figure.suptitle(
        "Nested LOPO de 7 dias por perfil de insulina "
        "(coorte completa; cada ponto é um código)",
        fontsize=13,
    )
    scale_text_for_full_width(figure)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    outputs = [
        FIGURE_DIR / "therapy_subgroup_mae_7d.png",
        ROOT / "volumefinal" / "figuras" / "therapy_subgroup_mae_7d.png",
    ]
    outputs[1].parent.mkdir(parents=True, exist_ok=True)
    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    for axis, model in zip(axes, models):
        for position, group in enumerate(groups):
            summary = analysis["groups"][group][model]
            participant_deltas = [
                values["tuned_minus_fixed_mae"]
                for values in summary["per_participant"].values()
            ]
            if not participant_deltas:
                continue
            jitter = np.linspace(-0.08, 0.08, len(participant_deltas))
            axis.scatter(
                position + jitter,
                participant_deltas,
                color=colors[group],
                alpha=0.72,
                s=30,
                zorder=2,
            )
            interval = summary[
                "bootstrap_95_ci_tuned_minus_fixed_macro_mae"
            ]
            if interval is not None:
                mean = summary["tuned_minus_fixed_macro_mae"]
                axis.errorbar(
                    position,
                    mean,
                    yerr=[[mean - interval[0]], [interval[1] - mean]],
                    fmt="D",
                    color="black",
                    capsize=4,
                    markersize=5,
                    zorder=3,
                )
        axis.axhline(0, color="black", linewidth=1, linestyle="--")
        axis.set_title(model)
        axis.set_xticks(
            x,
            [
                f"{display_groups[group]}\n"
                f"(n={analysis['groups'][group][model]['n_participants']})"
                for group in groups
            ],
        )
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.set_xlabel("Perfil terapêutico")
    axes[0].set_ylabel("MAE ajustado − fixo (positivo = piora)")
    figure.suptitle(
        "Diferença de MAE por código após fine-tuning, por perfil",
        fontsize=13,
    )
    scale_text_for_full_width(figure)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    delta_outputs = [
        FIGURE_DIR / "therapy_subgroup_tuning_delta_7d.png",
        ROOT / "volumefinal" / "figuras" / "therapy_subgroup_tuning_delta_7d.png",
    ]
    delta_outputs[1].parent.mkdir(parents=True, exist_ok=True)
    for output in delta_outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return outputs + delta_outputs


def save_sleep_complete_case_sensitivity() -> Path | None:
    report_path = REPORT_DIR / "therapy_subgroup_analysis_7d.json"
    if not report_path.exists():
        return None
    report = load("therapy_subgroup_analysis_7d.json")["analyses"]
    matched = report.get("matched_15_participant_cohort", {}).get(
        "paired_feature_differences_by_group", {}
    )
    complete_case = report.get("sleep_observed_sensitivity_cohort", {}).get(
        "paired_feature_differences_by_group", {}
    )
    feature_set = "glucose_sleep_summary"
    if feature_set not in matched or feature_set not in complete_case:
        return None

    groups = ["MDI", "Bomba"]
    group_colors = {"MDI": "#4C78A8", "Bomba": "#F58518"}
    models = ["XGBoost", "Random Forest", "Ridge"]
    figure, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
    cohort_markers = [
        ("15 códigos; inclui ausência imputada", matched, "o", -0.10),
        ("14 códigos com sono observado", complete_case, "s", 0.10),
    ]
    for axis, model in zip(axes, models):
        for group_position, group in enumerate(groups):
            for label, cohort_data, marker, offset in cohort_markers:
                result = cohort_data[feature_set][group][model]
                mean = result["mean_participant_mae_difference"]
                interval = result["bootstrap_95_ci"]
                if mean is None or interval is None:
                    continue
                axis.errorbar(
                    group_position + offset,
                    mean,
                    yerr=[[mean - interval[0]], [interval[1] - mean]],
                    fmt=marker,
                    color=group_colors[group],
                    capsize=4,
                    markersize=6,
                )
        axis.axhline(0, color="black", linewidth=1, linestyle="--")
        axis.set_title(model)
        axis.set_xticks(np.arange(len(groups)), groups)
        axis.set_xlabel("Perfil terapêutico")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("MAE sono − glicose (positivo = piora)")
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="None",
            color="black",
            label=label,
        )
        for label, _, marker, _ in cohort_markers
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
        fontsize=8,
    )
    figure.suptitle(
        "Sensibilidade do efeito de adicionar sono: coorte pareada e "
        "códigos com sono observado",
        fontsize=12,
        y=1,
    )
    scale_text_for_full_width(figure)
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    output = FIGURE_DIR / "sleep_observed_complete_case_sensitivity_7d.png"
    volume_output = ROOT / "volumefinal" / "figuras" / output.name
    output.parent.mkdir(parents=True, exist_ok=True)
    volume_output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    figure.savefig(volume_output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return volume_output


if __name__ == "__main__":
    validate_required_reports()
    paths = [
        save_pipeline(),
        save_lopo_comparison(),
        save_horizon_comparison(),
        save_proxy_distribution(),
    ]
    if (REPORT_DIR / "nested_lopo_multimodal_tuning_7d.json").exists():
        paths.extend(save_nested_multimodal_tuning_comparison())
    if (REPORT_DIR / "therapy_subgroup_analysis_7d.json").exists():
        paths.extend(save_therapy_subgroup_figures())
        sensitivity_figure = save_sleep_complete_case_sensitivity()
        if sensitivity_figure is not None:
            paths.append(sensitivity_figure)
    for path in paths:
        print(path)
