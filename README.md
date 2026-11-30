# ReviewLens: Samsung Customer Review Insights

**Live app:** https://reviewlens-spark.streamlit.app

ReviewLens reads customer reviews of Samsung phones and shows what customers like and what they complain about. It classifies the sentiment of each review and links opinions to product aspects such as battery, camera and screen, so product and marketing teams can act on feedback without reading thousands of reviews by hand.

*Team Spark · Samsung Innovation Campus, AI Course Capstone Project*

---

## Features

| Page | What it shows |
|---|---|
| **Overview** | Total reviews, sentiment split, sentiment over the years, results per phone series |
| **Strengths & Weaknesses** | Positive vs negative sentiment for each product aspect, top strengths and weaknesses, real example sentences, filter by phone series |
| **Live Analyzer** | Type any review and get its sentiment, confidence and the aspects it mentions |
| **About** | Data, method, model results and limitations |

## Data

Public **Amazon Cell Phones Reviews** dataset (Kaggle). After keeping Samsung products and cleaning:

- **32,970 reviews** of **346 Samsung phones** (2009 to 2019)
- Labels from star ratings: 1-2 negative, 3 neutral, 4-5 positive
- Imbalanced: 67% positive, 26% negative, 7% neutral

## Method

1. **Cleaning:** remove empty, duplicate and very short reviews
2. **Preprocessing:** text normalization, negations kept ("not good" stays "not good"), stratified 80/10/10 split
3. **Models:** TF-IDF + Logistic Regression (baseline) and fine-tuned **DistilBERT**, both with class weights for the imbalance
4. **Aspect analysis:** reviews split into sentences, sentences linked to 10 aspects with a keyword dictionary, sentiment predicted per sentence
5. **Deployment:** Streamlit Community Cloud, with the DistilBERT model hosted on Hugging Face

## Results (test set)

| Model | Accuracy | Macro F1 | F1 neutral |
|---|---|---|---|
| TF-IDF + Logistic Regression | 86.9% | 0.708 | 0.34 |
| **DistilBERT** | **88.1%** | **0.757** | **0.46** |
| TF-IDF + LR, binary (negative vs positive) | 95.0% | 0.938 | – |

- Aspect detection checked by hand on 60 random sentences: **88% correctly linked**.
- **Strengths:** price / value, camera, performance.
- **Weaknesses:** seller / delivery, network / carrier compatibility, build quality.

## Limitations

- Reviews go up to 2019; the pipeline works on any new reviews (see Live Analyzer).
- Labels come from star ratings, which do not always match the text.
- Neutral (3-star) reviews are the hardest class because they mix praise and complaints.
- Aspect detection is keyword-based, so some sentences are linked to the wrong aspect.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
app.py              Streamlit app
rl_utils.py         Text cleaning, aspect keywords, sentence splitting
requirements.txt    Dependencies
data/               Aggregated results used by the dashboard
models/             TF-IDF model and model config (DistilBERT is loaded from Hugging Face)
figures/            EDA and evaluation charts
```

## Team Spark

Alaa Qtishat · Rwan Alsmadi · Sura Abualkheil · Tasneem Alsrour
