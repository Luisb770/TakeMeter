import json
import os


def load(path):
    with open(path) as f:
        return json.load(f)


def fmt(v):
    return f"{v * 100:.1f}%"


def cm_markdown(cm, labels):
    header = "| True \\ Pred |" + "".join(f" **{l}** |" for l in labels)
    sep = "|---|" + "---|" * len(labels)
    rows = [f"| **{labels[i]}** |" + "".join(f" {cm[i][j]} |" for j in range(len(labels))) for i in range(len(labels))]
    return "\n".join([header, sep] + rows)


def run():
    for p in ["outputs/baseline_results.json", "outputs/finetuned_results.json"]:
        if not os.path.exists(p):
            print(f"Missing {p} — run steps 4 and 5 first.")
            return

    base = load("outputs/baseline_results.json")
    ft = load("outputs/finetuned_results.json")
    wrong = load("outputs/finetuned_wrong_predictions.json") if os.path.exists("outputs/finetuned_wrong_predictions.json") else []
    labels = ft["labels"]

    lines = ["# TakeMeter — Evaluation Report\n"]

    lines += [
        "## Overall Accuracy\n",
        "| Model | Accuracy |", "|---|---|",
        f"| Zero-shot baseline (Groq llama-3.3-70b) | {fmt(base['accuracy'])} |",
        f"| Fine-tuned DistilBERT | {fmt(ft['accuracy'])} |",
        f"\n**Improvement:** {fmt(abs(ft['accuracy'] - base['accuracy']))} {'gain' if ft['accuracy'] > base['accuracy'] else 'drop'}\n",
    ]

    for name, report in [("Baseline", base["report"]), ("Fine-tuned DistilBERT", ft["report"])]:
        lines += [f"## Per-Class Metrics — {name}\n", "| Label | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for label in labels:
            r = report.get(label, {})
            lines.append(f"| {label} | {fmt(r.get('precision',0))} | {fmt(r.get('recall',0))} | {fmt(r.get('f1-score',0))} | {int(r.get('support',0))} |")
        lines.append("")

    lines += [
        "## Confusion Matrix (Fine-tuned Model)\n",
        "Rows = true label, Columns = predicted\n",
        cm_markdown(ft["confusion_matrix"], labels),
        "\n*(See outputs/confusion_matrix.png)*\n",
    ]

    lines.append("## Wrong Predictions Analysis\n")
    for i, w in enumerate(wrong[:5], 1):
        lines += [
            f"### Example {i}",
            f"**Text:** {w['text'][:300]}",
            f"\n**True:** `{w['true']}` | **Predicted:** `{w['pred']}` | **Confidence:** {w.get('confidence','n/a')}\n",
            "**Analysis:** *(fill in)*\n",
        ]

    lines += [
        "## Reflection\n",
        "*(Fill in: what did the model actually learn vs. what you intended?)*\n",
        "## Training Configuration\n",
        "| Parameter | Value |", "|---|---|",
    ]
    for k, v in ft.get("hyperparameters", {}).items():
        lines.append(f"| {k} | {v} |")

    report_text = "\n".join(lines)
    with open("outputs/evaluation_report.md", "w") as f:
        f.write(report_text)

    combined = {"baseline": base, "finetuned": ft, "delta_accuracy": ft["accuracy"] - base["accuracy"]}
    with open("outputs/evaluation_results.json", "w") as f:
        json.dump(combined, f, indent=2)

    print(report_text)
    print("\nSaved outputs/evaluation_report.md and outputs/evaluation_results.json")


if __name__ == "__main__":
    run()
