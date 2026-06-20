# TakeMeter — Planning

## Community: r/WallStreetBets
WSB is one of Reddit's most opinion-driven finance communities. Posts range from rigorous DD
to pure rocket-emoji hype, making discourse quality vary in ways that genuinely matter to members.

---

## Labels

**`dd`** — Makes a structured argument using specific financial data (earnings, P/E ratios,
options flow, chart patterns, filings). Evidence is specific and verifiable.
- *Example 1:* "NVDA forward P/E is 35x vs AMD at 28x, but NVDA data center revenue grew 400% YoY vs AMD's 90% — the premium is justified."
- *Example 2:* "GME short interest back at 22% of float per Ortex. Last time it hit 20%+ was Feb 2021. Institutional ownership up 3% last quarter."

**`hot_take`** — Bold, confident opinion stated without supporting data. Asserts rather than argues.
- *Example 1:* "SPY hits 600 by EOY. Powell won't let it crash. Print machine go brrr."
- *Example 2:* "Anyone still holding COIN is regarded. No moat, never will have one."

**`loss_porn`** — Centers on displaying a gain or loss with emotional reaction. Little/no argument.
- *Example 1:* "Down $47k on BBBY calls. This is fine. 🔥"
- *Example 2:* "Turned $800 into $34k in 3 weeks on SPY 0DTE. Going bigger."

---

## Hard Edge Cases

| Situation | Rule |
|---|---|
| One stat + bold claim | Specific verifiable stat → `dd`; vague/decorative → `hot_take` |
| Loss post that analyzes what went wrong | Primary purpose determines label |
| Meme format with real data buried inside | If substantive data present → `dd`; otherwise `hot_take` |
| Under 20 words, no data | → `hot_take` by default |

---

## Data Collection Plan
- Source: old.reddit.com/r/wallstreetbets via requests/BeautifulSoup (no API key required)
- Target: 70+ examples per label, 210+ total
- If a label is underrepresented after initial collection, re-run and filter by flair

---

## Evaluation Metrics
- **Accuracy** — overall correctness
- **Per-class F1** — handles class imbalance and shows per-label performance
- **Confusion matrix** — identifies which label pairs are confused
- Accuracy alone is insufficient because a model predicting `hot_take` constantly could score ~40%

---

## Definition of Success
- Fine-tuned accuracy ≥ 70% on test set
- No single class F1 below 0.50
- Fine-tuned model beats zero-shot baseline by >10 percentage points

---

## AI Tool Plan
1. **Label stress-testing:** Fed definitions to Claude, asked for 10 boundary posts, revised `dd` definition based on ambiguous outputs
2. **Annotation assistance:** Used Groq to pre-label batches of 20 posts, manually reviewed and corrected every label
3. **Failure analysis:** Pasted wrong predictions into Claude to identify patterns, verified manually
