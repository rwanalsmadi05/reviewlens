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
| **Compare Series** | Two phone series side by side: net score per aspect, where each one is better, and the biggest weakness of each |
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
3. **Models:** TF-IDF + Logistic Regression (baseline, C tuned on validation) and two fine-tuned transformers, **DistilBERT** and **RoBERTa**, all with class weights for the imbalance. Only the review text is used as input; numeric fields (price, votes, verified) showed no useful relation to sentiment
4. **Aspect analysis:** reviews split into sentences, sentences linked to 10 aspects with a keyword dictionary, sentiment predicted per sentence
5. **Hand-labeled sample:** 200 test reviews labeled by hand to check the star-to-label mapping and evaluate aspect extraction
6. **GenAI option:** Gemini with structured JSON output, compared with the keyword method on the hand-labeled sample
7. **Deployment:** Streamlit Community Cloud, with the DistilBERT model hosted on Hugging Face

## Results (test set)

Targets: macro-F1 above 0.70 and recall of at least 0.60 for every class.

| Model | Accuracy | Macro F1 | Recall neg. | Recall neu. | Recall pos. |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 86.9% | 0.708 | 0.86 | 0.36 | 0.92 |
| DistilBERT (used in the app) | 88.1% | 0.757 | 0.85 | 0.62 | 0.92 |
| **RoBERTa** | **89.4%** | **0.774** | **0.87** | **0.62** | **0.93** |

RoBERTa is the most accurate, but it has 125M parameters against 67M and is about 1.8x slower. The app runs on the free Streamlit Community Cloud, so it uses DistilBERT, which meets both targets.

### Hand-labeled sample (200 test reviews)

- Stars agree with the text in **75%** of the sample. Only 16 of 60 three-star reviews read as neutral; 40 read as negative.
- Keyword aspect extraction: precision **0.69**, recall **0.61**, F1 **0.65**.

| Method (180 reviews answered by Gemini) | Aspect precision | Aspect recall | Aspect F1 | Pair F1 |
|---|---|---|---|---|
| Keywords + DistilBERT | 0.708 | 0.635 | 0.669 | 0.418 |
| Gemini (structured output) | 0.708 | 0.896 | 0.791 | 0.780 |

### Insights

- **Strengths:** price / value, camera, performance.
- **Weaknesses:** network / carrier compatibility, charging, build quality. Seller / delivery is the most divided aspect.

## Limitations

- Reviews go up to 2019; the pipeline works on any new reviews (see Live Analyzer).
- Labels come from star ratings, which do not always match the text.
- Neutral (3-star) reviews are the hardest class because they mix praise and complaints.
- Most 3-star reviews are really negative, so the neutral label is noisy.
- Aspect detection is keyword-based and misses many mentions (recall 0.61).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
ReviewLens_Final.ipynb   Full pipeline: data, EDA, models, evaluation, Gemini comparison, app export
ReviewLens_Transformers.ipynb   DistilBERT vs RoBERTa comparison on the same test set
labeled_sample_200.csv   Hand-labeled evaluation sample
app.py              Streamlit app
rl_utils.py         Text cleaning, aspect keywords, sentence splitting
requirements.txt    Dependencies
data/               Aggregated results used by the dashboard
models/             TF-IDF model and model config (DistilBERT is loaded from Hugging Face)
figures/            EDA and evaluation charts
```

## Team Spark

Alaa Qtishat (Team Leader) · Rwan Alsmadi · Sura Abualkheil · Tasneem Alsrour
