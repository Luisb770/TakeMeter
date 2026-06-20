import pandas as pd

VALID = {"dd", "hot_take", "loss_porn"}


def run():
    df = pd.read_csv("data/wsb_prelabeled.csv")
    before = len(df)
    df = df[df["label"].isin(VALID)].drop_duplicates(subset=["text"]).copy()
    df["text"] = df["text"].str[:1000]
    df = df[["text", "label"]].reset_index(drop=True)

    print(f"Dropped {before - len(df)} invalid/duplicate rows. Remaining: {len(df)}")

    if len(df) < 200:
        print("⚠️  Less than 200 examples — collect more before training.")

    counts = df["label"].value_counts()
    for label, count in counts.items():
        pct = count / len(df)
        flag = " ⚠️  IMBALANCED" if pct > 0.70 else ""
        print(f"  {label:12s}: {count} ({pct:.1%}){flag}")

    df.to_csv("data/wsb_labeled.csv", index=False)
    print(f"\n✅ Saved to data/wsb_labeled.csv")


if __name__ == "__main__":
    run()
