import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

os.makedirs("outputs", exist_ok=True)

LABELS = ["dd", "hot_take", "loss_porn"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5


def load_splits():
    df = pd.read_csv("data/wsb_labeled.csv")
    df = df[df["label"].isin(LABELS)].copy()
    df["labels"] = df["label"].map(LABEL2ID)
    train, temp = train_test_split(df, test_size=0.30, random_state=42, stratify=df["label"])
    val, test = train_test_split(temp, test_size=0.50, random_state=42, stratify=temp["label"])
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")
    return train, val, test


def tokenize(df, tokenizer):
    ds = Dataset.from_pandas(df[["text", "labels"]])
    return ds.map(
        lambda b: tokenizer(b["text"], truncation=True, padding="max_length", max_length=MAX_LEN),
        batched=True,
    )


def compute_metrics(ep):
    preds = np.argmax(ep.predictions, axis=-1)
    return {"accuracy": accuracy_score(ep.label_ids, preds)}


def run():
    train_df, val_df, test_df = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    train_ds = tokenize(train_df, tokenizer)
    val_ds = tokenize(val_df, tokenizer)
    test_ds = tokenize(test_df, tokenizer)

    args = TrainingArguments(
        output_dir="outputs/model",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        seed=42,
        no_cuda=not torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print("Fine-tuning...")
    trainer.train()

    out = trainer.predict(test_ds)
    pred_ids = np.argmax(out.predictions, axis=-1)
    true_ids = test_df["labels"].tolist()
    pred_labels = [ID2LABEL[i] for i in pred_ids]
    true_labels = test_df["label"].tolist()

    acc = accuracy_score(true_ids, pred_ids)
    cm = confusion_matrix(true_ids, pred_ids, labels=list(range(len(LABELS))))

    print(f"\nAccuracy: {acc:.4f}")
    print(classification_report(true_labels, pred_labels, labels=LABELS))

    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=LABELS, yticklabels=LABELS, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Fine-tuned DistilBERT — Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()

    probs = torch.softmax(torch.tensor(out.predictions, dtype=torch.float32), dim=-1)
    confs = probs.max(dim=-1).values.tolist()

    wrong = [
        {"text": row["text"], "true": row["label"], "pred": pred_labels[i], "confidence": round(confs[i], 4)}
        for i, (_, row) in enumerate(test_df.iterrows()) if pred_labels[i] != row["label"]
    ]

    results = {
        "model": MODEL_NAME,
        "accuracy": acc,
        "report": classification_report(true_labels, pred_labels, labels=LABELS, output_dict=True),
        "confusion_matrix": cm.tolist(),
        "labels": LABELS,
        "test_size": len(test_df),
        "hyperparameters": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LR, "max_len": MAX_LEN},
    }
    with open("outputs/finetuned_results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("outputs/finetuned_wrong_predictions.json", "w") as f:
        json.dump(wrong, f, indent=2)

    model.save_pretrained("outputs/model")
    tokenizer.save_pretrained("outputs/model")
    print(f"Saved to outputs/. Wrong predictions: {len(wrong)}/{len(test_df)}")


if __name__ == "__main__":
    run()
