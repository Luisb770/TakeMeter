# TakeMeter — WSB Discourse Classifier

Fine-tuned DistilBERT classifier for r/WallStreetBets posts. Labels: `dd`, `hot_take`, `loss_porn`.

---

## Setup

```bash
pip install -r requirements.txt
# Add your Groq API key to .env
```

## Run Order

```bash
python 1_collect_data.py        # scrape WSB posts → data/wsb_raw.csv
python 2_label_data.py          # Groq pre-labels → data/wsb_prelabeled.csv
# ⚠️  Manually review wsb_prelabeled.csv and correct labels before continuing
python 3_prepare_dataset.py     # validate + clean → data/wsb_labeled.csv
python 4_baseline.py            # zero-shot baseline → outputs/baseline_results.json
python 5_finetune.py            # fine-tune DistilBERT (use Colab T4 GPU)
python 6_evaluate.py            # comparison report → outputs/evaluation_report.md
python 7_classify.py            # interactive classifier (stretch feature)
```

---

## Labels

| Label | Definition |
|---|---|
| `dd` | Structured argument with specific financial data |
| `hot_take` | Bold opinion with no supporting evidence |
| `loss_porn` | Displaying a gain/loss with emotional reaction |

---

## Dataset

- **Source:** r/WallStreetBets (old.reddit.com, no API key required)
- **Size:** *(fill in)*
- **Split:** 70/15/15 train/val/test, stratified, random_state=42


---

## Model

- **Base:** `distilbert-base-uncased`
- **Epochs:** 3 | **LR:** 2e-5 | **Batch size:** 16 | **Max length:** 256

---

