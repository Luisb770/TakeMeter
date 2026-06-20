import os
import json
import time
import pandas as pd
from groq import Groq
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

LABELS = ["dd", "hot_take", "loss_porn"]

SYSTEM = """Classify r/WallStreetBets posts:
dd         - Structured argument with specific financial data
hot_take   - Bold opinion with no supporting evidence
loss_porn  - Displaying a gain or loss with emotional reaction

Output ONLY the label: dd, hot_take, or loss_porn."""


def classify(text):
    try:
        r = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Classify:\n\n{text[:800]}"},
            ],
            max_tokens=10,
            temperature=0,
        )
        raw = r.choices[0].message.content.strip().lower()
        if "dd" in raw:
            return "dd"
        if "loss" in raw:
            return "loss_porn"
        return "hot_take"
    except:
        return "hot_take"


def run():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("data/wsb_labeled.csv")
    _, temp = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label"])
    _, test = train_test_split(temp, test_size=0.50, random_state=42, stratify=temp["label"])

    print(f"Running baseline on {len(test)} test examples...")
    preds = []
    for i, (_, row) in enumerate(test.iterrows()):
        preds.append(classify(row["text"]))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(test)}")
        time.sleep(0.3)

    true = test["label"].tolist()
    acc = accuracy_score(true, preds)
    print(f"\nBaseline Accuracy: {acc:.4f}")
    print(classification_report(true, preds, labels=LABELS))

    cm = confusion_matrix(true, preds, labels=LABELS)
    wrong = [
        {"text": row["text"], "true": row["label"], "pred": preds[i]}
        for i, (_, row) in enumerate(test.iterrows()) if preds[i] != row["label"]
    ]

    results = {
        "model": "groq/llama-3.3-70b-versatile (zero-shot)",
        "accuracy": acc,
        "report": classification_report(true, preds, labels=LABELS, output_dict=True),
        "confusion_matrix": cm.tolist(),
        "labels": LABELS,
        "test_size": len(test),
    }
    with open("outputs/baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("outputs/baseline_wrong_predictions.json", "w") as f:
        json.dump(wrong, f, indent=2)

    print(f"Saved to outputs/baseline_results.json")
    print(f"Wrong predictions: {len(wrong)}/{len(test)}")


if __name__ == "__main__":
    run()
