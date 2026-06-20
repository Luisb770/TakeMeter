import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "outputs/model"
LABELS = ["dd", "hot_take", "loss_porn"]
DESCRIPTIONS = {
    "dd": "Due Diligence — structured argument with specific financial data",
    "hot_take": "Hot Take — bold opinion with no supporting evidence",
    "loss_porn": "Loss Porn — displaying a P&L outcome with emotional reaction",
}


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


def classify(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256, padding=True)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    pred = probs.argmax().item()
    return {"label": LABELS[pred], "confidence": round(probs[pred].item(), 4), "all": {l: round(probs[i].item(), 4) for i, l in enumerate(LABELS)}}


def print_result(text, r):
    print(f"\n{'─' * 60}")
    print(f"Post: {text[:200]}")
    print(f"{'─' * 60}")
    print(f"Label:      {r['label'].upper()}  ({r['confidence']*100:.1f}%)")
    print(f"Meaning:    {DESCRIPTIONS[r['label']]}")
    print("Probabilities:")
    for label, prob in r["all"].items():
        print(f"  {label:12s}: {prob*100:5.1f}%  {'█' * int(prob * 30)}")


def main():
    tokenizer, model = load_model()
    if len(sys.argv) > 1:
        print_result(" ".join(sys.argv[1:]), classify(" ".join(sys.argv[1:]), tokenizer, model))
    else:
        print("TakeMeter — type a WSB post, or 'quit' to exit.")
        while True:
            text = input("\nPost > ").strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if text:
                print_result(text, classify(text, tokenizer, model))


if __name__ == "__main__":
    main()
