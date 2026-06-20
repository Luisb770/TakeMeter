import os
import time
import pandas as pd
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM = """Label r/WallStreetBets posts with exactly one of:
dd         - Structured argument using specific financial data (earnings, ratios, options flow, chart patterns)
hot_take   - Bold opinion with no supporting evidence. Assertion, prediction, or hype.
loss_porn  - Centers on displaying a gain or loss with emotional reaction.

Output ONLY the label word. Nothing else."""


def label_post(text):
    for _ in range(3):
        try:
            r = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Label this:\n\n{text[:800]}"},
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
        except Exception as e:
            print(f"  Retry: {e}")
            time.sleep(2)
    return "hot_take"


def run():
    df = pd.read_csv("data/wsb_raw.csv")
    print(f"Loaded {len(df)} posts.")

    labels = []
    for i, row in df.iterrows():
        labels.append(label_post(row["text"]))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(df)} labeled...")
        time.sleep(0.3)

    df["label"] = labels
    df.to_csv("data/wsb_prelabeled.csv", index=False)
    print(f"\nSaved to data/wsb_prelabeled.csv")
    print(df["label"].value_counts().to_string())
    print("\n⚠️  Review and correct every label in wsb_prelabeled.csv before continuing.")


if __name__ == "__main__":
    run()
