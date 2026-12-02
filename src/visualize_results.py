"""Generate publication-grade charts and architecture diagram for the essay report and slides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def generate_architecture_diagram() -> None:
    """Draw a clean 5-module architecture diagram for SmartHome-FusedDialogue."""
    fig, ax = plt.subplots(figsize=(12, 4.3), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    boxes = [
        (0.25, 1.45, 2.0, 1.45, "#1E293B", "#38BDF8", "1. Bộ mã hóa\nNgữ cảnh (Context)", "Lịch sử C={u1,s1,...,ut}\nWord+Char TF-IDF\n& Discourse Features"),
        (2.60, 1.45, 2.0, 1.45, "#0F2922", "#10B981", "2. Bộ phân tuyến\nChế độ (Mode Router)", "Phân loại 3 chế độ:\nODD / TOD / TRANSITION\n(Hybrid Calibrated SVC)"),
        (4.95, 1.45, 2.1, 1.45, "#172554", "#60A5FA", "3. Inter-Mode DST\n(Đồng tham chiếu)", "Giải quyết đại từ & tỉnh lược\ntừ ODD -> (Domain, Room,\nDevice, Intent, Value)"),
        (7.40, 1.45, 2.0, 1.45, "#1E1B4B", "#A78BFA", "4. Grounded DB &\nSmartHome Env", "Thực thi & kiểm tra\ntrạng thái thiết bị thật\n(Phòng, Nhiệt độ, An ninh)"),
        (9.75, 1.45, 2.0, 1.45, "#064E3B", "#34D399", "5. Sinh phản hồi &\nGuardrail", "Transition Bridge (ODD->TOD)\n& Kiểm soát ảo giác\n(Numeric Grounding)"),
    ]

    for x, y, w, h, bg, edge, title, desc in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=bg, edgecolor=edge, linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        ax.text(x + w / 2, y + 0.48, desc, ha="center", va="center", color="#CBD5E1", fontsize=7.6)

    for i in range(4):
        x_start = boxes[i][0] + boxes[i][2] + 0.08
        x_end = boxes[i + 1][0] - 0.08
        ax.annotate(
            "", xy=(x_end, 2.18), xytext=(x_start, 2.18),
            arrowprops={"arrowstyle": "->", "lw": 2.0, "color": "#0D9488"},
        )

    # Bottom feedback loop for multi-turn state memory (clean orthogonal route below boxes)
    ax.plot([10.75, 10.75, 1.25, 1.25], [1.38, 0.72, 0.72, 1.32], linestyle="--", lw=1.8, color="#F59E0B")
    ax.annotate(
        "", xy=(1.25, 1.38), xytext=(1.25, 1.15),
        arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#F59E0B"},
    )
    ax.text(
        6.0, 0.35,
        "Vòng lặp bộ nhớ đa lượt (Multi-turn State & Belief Memory) + Khung Chat tối giản (app.py) & REST API phục vụ App Nhà thông minh (api_server.py)",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#B45309",
    )
    ax.text(
        6.0, 3.85,
        "Kiến trúc đề xuất: SmartHome-FusedDialogue (Modular Unified TOD + ODD Architecture)",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F172A",
    )

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig0_architecture_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close()


def generate_figures(summary: Dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    generate_architecture_diagram()

    # 1. Dataset Distribution Figure
    ds = summary["dataset_stats"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=300)

    fusion_labels = {
        "odd_prepend": "ODD Prepend\n(FusedChat)",
        "proactive_pivot": "Proactive Pivot\n(SalesBot)",
        "interleaved": "Interleaved\n(Multi-switch)",
        "odd_append": "ODD Append\n(FusedChat)",
        "pure_tod": "Pure TOD",
        "pure_odd": "Pure ODD\n(Hard Neg)",
    }
    f_items = sorted(ds["fusion_type_distribution"].items(), key=lambda x: x[1], reverse=True)
    f_names = [fusion_labels.get(k, k) for k, _ in f_items]
    f_vals = [v for _, v in f_items]
    colors = ["#0D9488", "#10B981", "#3B82F6", "#6366F1", "#F59E0B", "#64748B"]
    bars = axes[0].bar(f_names, f_vals, width=0.62, color=colors[: len(f_names)], edgecolor="none")
    axes[0].set_ylim(0, max(f_vals) + 15)
    axes[0].set_title("Phân bố 420 phiên hội thoại theo kiểu kết hợp", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Số phiên hội thoại")
    axes[0].tick_params(axis="x", labelsize=8)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{int(b.get_height())}", ha="center", fontsize=8.5, fontweight="bold")

    m_items = [(k, ds["mode_distribution"][k]) for k in ["ODD", "TOD", "TRANSITION"]]
    m_names = [f"{k}\n({v} lượt)" for k, v in m_items]
    m_vals = [v for _, v in m_items]
    axes[1].pie(
        m_vals,
        labels=m_names,
        autopct="%1.1f%%",
        startangle=130,
        colors=["#3B82F6", "#10B981", "#F59E0B"],
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.5},
    )
    axes[1].set_title(f"Phân bố {ds['total_user_turns']} lượt lời người dùng theo Chế độ", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_dataset_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Mode Classification Comparison + Confusion Matrix
    mc = summary["mode_classification"]
    models = mc["models"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.4, 1]})

    short_labels = {
        "Rule-Based Heuristic": "Rule-Based\nHeuristic",
        "TF-IDF + LogReg (No Context)": "TF-IDF + LogReg\n(No Context)",
        "Context-Aware LinearSVC": "Context-Aware\nLinearSVC",
        "Context-Aware Neural MLP": "Context-Aware\nNeural MLP",
        "Proposed Hybrid Context Router": "Proposed Hybrid\nContext Router",
    }
    m_labels = [short_labels.get(m["model"], m["model"]) for m in models]
    accs = [m["accuracy"] for m in models]
    f1s = [m["macro_f1"] for m in models]
    x = np.arange(len(m_labels))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, accs, w, label="Accuracy (%)", color="#0D9488")
    b2 = axes[0].bar(x + w / 2, f1s, w, label="Macro-F1 (%)", color="#3B82F6")
    axes[0].set_ylim(50, 112)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_labels, fontsize=8.2)
    axes[0].set_ylabel("Phần trăm (%)")
    axes[0].set_title("So sánh hiệu năng phân loại chế độ (ODD / TOD / TRANSITION)", fontsize=10.5, fontweight="bold")
    axes[0].legend(loc="upper left", ncol=2, frameon=True)
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", fontsize=7.8, fontweight="bold")

    cm = np.array(mc["best_confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=mc["labels"],
        yticklabels=mc["labels"],
        ax=axes[1],
        cbar=False,
        annot_kws={"size": 12, "weight": "bold"},
    )
    axes[1].set_xlabel("Nhãn dự đoán (Predicted)")
    axes[1].set_ylabel("Nhãn thực tế (Ground Truth)")
    axes[1].set_title("Ma trận nhầm lẫn — Proposed Hybrid Router", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_mode_classification_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Inter-Mode DST Ablation Study
    dst = summary["dst_ablation"]
    base_d = dst["Baseline DST (No ODD Context)"]
    prop_d = dst["Proposed Inter-Mode DST"]
    metrics_keys = [
        ("joint_goal_accuracy", "Joint Goal\nAccuracy (JGA)"),
        ("slot_accuracy", "Slot Accuracy\n(SA)"),
        ("slot_f1", "Slot F1"),
        ("coreference_recovery_rate", "Coreference\nRecovery (CRR)"),
    ]
    labels = [lbl for _, lbl in metrics_keys]
    base_vals = [base_d[k] for k, _ in metrics_keys]
    prop_vals = [prop_d[k] for k, _ in metrics_keys]

    fig, ax = plt.subplots(figsize=(8.8, 4.7), dpi=300)
    x = np.arange(len(labels))
    w = 0.34
    r1 = ax.bar(x - w / 2, base_vals, w, label="Baseline DST (Không có ngữ cảnh ODD)", color="#94A3B8")
    r2 = ax.bar(x + w / 2, prop_vals, w, label="Proposed Inter-Mode DST (Giải quyết đồng tham chiếu)", color="#10B981")
    ax.set_ylim(0, 118)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Tỷ lệ chính xác (%)")
    ax.set_title("Nghiên cứu cắt bỏ (Ablation): Hiệu quả của Theo dõi trạng thái liên chế độ", fontsize=11, fontweight="bold", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=True, fontsize=8.8)
    for b in list(r1) + list(r2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}%", ha="center", fontsize=8.8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_dst_ablation.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. End-to-End Task Success & Hallucination Guardrail
    e2e = summary["end_to_end"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=300)

    e2e_cats = ["Baseline\n(No ODD Context)", "Proposed\n(SmartHome-Fused)"]
    e2e_vals = [e2e["e2e_task_success_baseline_pct"], e2e["e2e_task_success_proposed_pct"]]
    b_e2e = axes[0].bar(e2e_cats, e2e_vals, width=0.45, color=["#94A3B8", "#0D9488"])
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Tỷ lệ hoàn thành tác vụ (%)")
    axes[0].set_title("Tỷ lệ hoàn thành tác vụ đầu-cuối (End-to-End)", fontsize=10.5, fontweight="bold")
    for b in b_e2e:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.2f}%", ha="center", fontsize=9.5, fontweight="bold")

    h_cats = ["Không có Guardrail\n(Generative Drift)", "Có Grounded Guardrail\n(Proposed)"]
    h_vals = [e2e["unconstrained_hallucination_rate_pct"], e2e["guarded_hallucination_rate_pct"]]
    b_h = axes[1].bar(h_cats, h_vals, width=0.45, color=["#EF4444", "#10B981"])
    axes[1].set_ylim(0, max(h_vals) + 6)
    axes[1].set_ylabel("Tỷ lệ sai lệch thông số / ảo giác (%)")
    axes[1].set_title("Kiểm soát ảo giác thông số thiết bị (Thấp hơn là tốt hơn)", fontsize=10.5, fontweight="bold")
    for b in b_h:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}%", ha="center", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_hallucination_and_hci.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 5. Real FusedChat & SalesBot Benchmark Chart
    ext_path = RESULTS_DIR / "external_benchmark_summary.json"
    if ext_path.exists():
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=300)

        # Panel A: FusedChat 3-Class Overall Accuracy vs TRANSITION F1
        fc_models = [
            m for m in ext["fusedchat"]["models_3class"]
            if m["model"] != "Context-Aware Neural MLP"
        ]
        fc_models.append(ext["fusedchat"]["distilbert_3class"])
        fc_short = {
            "Rule-Based Heuristic": "Rule-Based\nHeuristic",
            "TF-IDF + LogReg (Turn-Only)": "Turn-Only\nLogReg",
            "DistilBERT Cross-Encoder (150-dlg subset)": "DistilBERT\nCross-Enc*",
            "Context-Aware LinearSVC": "Context\nLinearSVC",
            "Proposed Hybrid Context Router": "Proposed\nHybrid Router",
        }
        names_a = [fc_short.get(m["model"], m["model"]) for m in fc_models]
        acc_a = [m["accuracy"] for m in fc_models]
        trans_f1_a = [m["per_class"]["TRANSITION"]["f1"] for m in fc_models]

        xa = np.arange(len(names_a))
        wa = 0.35
        ba1 = axes[0].bar(xa - wa / 2, acc_a, wa, label="Accuracy toàn tập (%)", color="#0D9488")
        ba2 = axes[0].bar(xa + wa / 2, trans_f1_a, wa, label="F1 lớp TRANSITION (%)", color="#F59E0B")
        axes[0].set_ylim(40, 112)
        axes[0].set_xticks(xa)
        axes[0].set_xticklabels(names_a, fontsize=8.2)
        axes[0].set_ylabel("Phần trăm (%)")
        axes[0].set_title("FusedChat (1.000 hội thoại test): Accuracy & F1 chuyển tiếp", fontsize=10.2, fontweight="bold")
        axes[0].legend(loc="upper left", ncol=2, fontsize=8.2)
        for b in list(ba1) + list(ba2):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", fontsize=7.6, fontweight="bold")

        # Panel B: SalesBot Phase Detection + Implicit Intent + Transition Ranking
        sb_phase = ext["salesbot"]["phase_classification"]
        sb_turn = next(m for m in sb_phase if "Turn-Only" in m["model"])
        sb_mlp = next(m for m in sb_phase if "Neural MLP" in m["model"])
        sb_svc = next(m for m in sb_phase if "LinearSVC" in m["model"])

        cats_b = ["Turn-Only\nLogReg", "Context-Aware\nSVD-MLP", "Context-Aware\nLinearSVC"]
        macro_b = [sb_turn["macro_f1"], sb_mlp["macro_f1"], sb_svc["macro_f1"]]
        bridge_b = [
            sb_turn["per_class"]["TRANSITION_BRIDGE"]["f1"],
            sb_mlp["per_class"]["TRANSITION_BRIDGE"]["f1"],
            sb_svc["per_class"]["TRANSITION_BRIDGE"]["f1"],
        ]
        xb = np.arange(len(cats_b))
        bb1 = axes[1].bar(xb - wa / 2, macro_b, wa, label="Phase Macro-F1 (%)", color="#3B82F6")
        bb2 = axes[1].bar(xb + wa / 2, bridge_b, wa, label="F1 lớp TRANSITION_BRIDGE (%)", color="#10B981")
        axes[1].set_ylim(50, 112)
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels(cats_b, fontsize=8.5)
        axes[1].set_ylabel("Phần trăm (%)")
        axes[1].set_title("SalesBot (1.029 hội thoại test): Nhận diện điểm chuyển ý định", fontsize=10.2, fontweight="bold")
        axes[1].legend(loc="upper left", ncol=2, fontsize=8.2)
        for b in list(bb1) + list(bb2):
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", fontsize=8.0, fontweight="bold")

        plt.tight_layout()
        plt.savefig(FIG_DIR / "fig5_fusedchat_salesbot_benchmarks.png", dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    with (RESULTS_DIR / "experiment_summary.json").open("r", encoding="utf-8") as f:
        data = json.load(f)
    generate_figures(data)
    print("Generated 5 figures in", FIG_DIR)
