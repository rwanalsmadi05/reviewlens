import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from rl_utils import LABELS, find_aspects, light_clean, normalize, split_sentences

BASE = Path(__file__).parent
DATA = BASE / "data"
BLUE = "#1428A0"
COLORS = {"negative": "#D64545", "neutral": "#9AA0A6", "positive": "#2E8B57"}

st.set_page_config(page_title="ReviewLens | Samsung Review Insights", page_icon="📊", layout="wide")
st.markdown(
    f"""<style>
    h1, h2, h3 {{ color: {BLUE}; }}
    [data-testid="stMetricValue"] {{ color: {BLUE}; font-size: 1.7rem; }}
    [data-testid="stMetricValue"] > div {{ overflow: visible; text-overflow: clip; }}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    d = {name: pd.read_csv(DATA / f"{name}.csv") for name in
         ["sentiment_by_year", "series_summary", "aspect_summary", "aspect_by_series", "aspect_examples", "model_results"]}
    d["overview"] = json.loads((DATA / "overview.json").read_text())
    return d


@st.cache_resource(show_spinner="Loading the sentiment model...")
def load_model():
    cfg = json.loads((BASE / "models" / "config.json").read_text())
    if cfg.get("model_type") == "hf" and cfg.get("hf_model_id"):
        try:
            from transformers import pipeline
            clf = pipeline("text-classification", model=cfg["hf_model_id"], top_k=None, truncation=True, max_length=256)
            return "hf", clf, cfg
        except Exception as e:
            st.sidebar.warning(f"Transformer could not load ({type(e).__name__}); using the TF-IDF model.")
    return "lr", joblib.load(BASE / "models" / "baseline_lr.joblib"), cfg


def predict(texts):
    kind, model, _ = load_model()
    if kind == "hf":
        out = model([light_clean(t) for t in texts])
        return [{d["label"].lower(): d["score"] for d in row} for row in out]
    probs = model.predict_proba([normalize(t) for t in texts])
    return [dict(zip(model.classes_, p)) for p in probs]


data = load_data()
ov = data["overview"]

st.sidebar.title("ReviewLens")
st.sidebar.caption("Samsung customer review insights")
page = st.sidebar.radio("Page", ["Overview", "Strengths & Weaknesses", "Compare Series", "Live Analyzer", "About"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption(f"Data: {ov['reviews']:,} Amazon reviews of {ov['products']} Samsung phones ({ov['year_min']}–{ov['year_max']}).")
st.sidebar.caption("Team Spark · Samsung Innovation Campus")


def page_overview():
    st.title("Overview")
    st.caption("How customers feel about Samsung phones overall.")

    c = st.columns(5)
    c[0].metric("Reviews", f"{ov['reviews'] / 1000:.1f}K")
    c[1].metric("Phones", ov["products"])
    c[2].metric("Avg rating", f"{ov['avg_rating']:.1f}★")
    c[3].metric("Positive", f"{ov['pct_positive']:.0f}%")
    c[4].metric("Negative", f"{ov['pct_negative']:.0f}%")

    left, right = st.columns([1, 2])
    with left:
        dist = pd.DataFrame({"sentiment": LABELS, "share": [ov[f"pct_{l}"] for l in LABELS]})
        fig = px.pie(dist, names="sentiment", values="share", hole=0.55, color="sentiment", color_discrete_map=COLORS)
        fig.update_traces(textinfo="percent", textposition="inside", sort=False)
        fig.update_layout(title="Sentiment split", height=360, margin=dict(t=50, b=10, l=10, r=10),
                          uniformtext_minsize=10, uniformtext_mode="hide",
                          legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
        st.plotly_chart(fig, width="stretch")
    with right:
        y = data["sentiment_by_year"].melt(id_vars="year", value_vars=LABELS, var_name="sentiment", value_name="reviews")
        fig = px.bar(y, x="year", y="reviews", color="sentiment", color_discrete_map=COLORS,
                     category_orders={"sentiment": LABELS}, title="Reviews per year by sentiment")
        fig.update_layout(margin=dict(t=50, b=10), height=340, xaxis=dict(dtick=1))
        st.plotly_chart(fig, width="stretch")

    s = data["series_summary"].sort_values("reviews", ascending=False)
    left, right = st.columns(2)
    with left:
        fig = px.bar(s, x="series", y="reviews", title="Reviews per phone series", color_discrete_sequence=[BLUE])
        fig.update_layout(height=330, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(s, x="series", y="pct_negative", title="% negative reviews per series", color_discrete_sequence=[COLORS["negative"]])
        fig.update_layout(height=330, margin=dict(t=50, b=10), yaxis_title="% negative")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Model performance (test set)"):
        st.dataframe(data["model_results"], hide_index=True, width="stretch")


def page_aspects():
    st.title("Strengths & Weaknesses")
    st.caption("What customers praise and complain about, measured sentence by sentence for each product aspect.")

    series_opts = ["All phones"] + sorted(data["aspect_by_series"]["series"].unique())
    sel = st.selectbox("Phone series", series_opts)
    a = data["aspect_summary"] if sel == "All phones" else data["aspect_by_series"].query("series == @sel")
    a = a[a["mentions"] >= 5].copy()
    if a.empty:
        st.info("Not enough mentions for this series.")
        return
    a["net_score"] = a["pct_positive"] - a["pct_negative"]
    a = a.sort_values("net_score")

    fig = go.Figure()
    fig.add_bar(y=a["aspect"], x=-a["pct_negative"], orientation="h", name="Negative %", marker_color=COLORS["negative"],
                customdata=a["pct_negative"], hovertemplate="%{y}: %{customdata:.1f}% negative<extra></extra>")
    fig.add_bar(y=a["aspect"], x=a["pct_positive"], orientation="h", name="Positive %", marker_color=COLORS["positive"],
                hovertemplate="%{y}: %{x:.1f}% positive<extra></extra>")
    fig.update_layout(barmode="relative", height=80 + 38 * len(a), title="Sentiment per aspect (negative ← → positive)",
                      xaxis=dict(title="% of sentences", tickvals=[-100, -50, 0, 50, 100], ticktext=["100", "50", "0", "50", "100"]),
                      margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

    strengths = a.sort_values("net_score", ascending=False).head(3)
    weaknesses = a.sort_values("net_score").head(3)
    l, r = st.columns(2)
    with l:
        st.subheader("✅ Top strengths")
        for _, row in strengths.iterrows():
            st.markdown(f"**{row['aspect']}**: {row['pct_positive']:.0f}% positive ({int(row['mentions']):,} mentions)")
    with r:
        st.subheader("⚠️ Main weaknesses")
        for _, row in weaknesses.iterrows():
            st.markdown(f"**{row['aspect']}**: {row['pct_negative']:.0f}% negative ({int(row['mentions']):,} mentions)")

    st.markdown("---")
    st.subheader("What customers actually say")
    c1, c2 = st.columns([2, 1])
    aspect = c1.selectbox("Aspect", a.sort_values("mentions", ascending=False)["aspect"])
    sentiment = c2.radio("Sentiment", ["negative", "positive"], horizontal=True)
    ex = data["aspect_examples"].query("aspect == @aspect and sentiment == @sentiment")
    if ex.empty:
        st.write("No examples.")
    for _, row in ex.head(6).iterrows():
        st.markdown(f"> {row['sentence']}  \n<small>{row['product']}</small>", unsafe_allow_html=True)

    with st.expander("Full table"):
        st.dataframe(a.sort_values("mentions", ascending=False).drop(columns=["net_score"]).round(1),
                     hide_index=True, width="stretch")


def page_compare():
    st.title("Compare Series")
    st.caption("Put two Samsung phone series side by side and see where each one wins or loses.")

    summ = data["series_summary"].set_index("series")
    opts = summ.sort_values("reviews", ascending=False).index.tolist()
    c1, c2 = st.columns(2)
    a_name = c1.selectbox("First series", opts, index=0)
    b_name = c2.selectbox("Second series", opts, index=1 if len(opts) > 1 else 0)
    if a_name == b_name:
        st.info("Choose two different series.")
        return

    for col, name in zip(st.columns(2), [a_name, b_name]):
        r = summ.loc[name]
        m = col.columns(3)
        m[0].metric("Reviews", f"{int(r['reviews']):,}")
        m[1].metric("Avg rating", f"{r['avg_rating']:.2f}★")
        m[2].metric("Negative", f"{r['pct_negative']:.0f}%")

    abs_ = data["aspect_by_series"]
    a = abs_[(abs_["series"] == a_name) & (abs_["mentions"] >= 5)].set_index("aspect")
    b = abs_[(abs_["series"] == b_name) & (abs_["mentions"] >= 5)].set_index("aspect")
    common = a.index.intersection(b.index)
    if common.empty:
        st.info("Not enough mentions to compare these series.")
        return
    t = pd.DataFrame({
        a_name: (a.loc[common, "pct_positive"] - a.loc[common, "pct_negative"]).round(1),
        b_name: (b.loc[common, "pct_positive"] - b.loc[common, "pct_negative"]).round(1),
    })
    t["gap"] = t[a_name] - t[b_name]
    t = t.sort_values(a_name)

    fig = go.Figure()
    fig.add_bar(y=t.index, x=t[a_name], orientation="h", name=a_name, marker_color=BLUE)
    fig.add_bar(y=t.index, x=t[b_name], orientation="h", name=b_name, marker_color="#F2A900")
    fig.update_layout(barmode="group", height=120 + 52 * len(t), title="Net score per aspect (% positive − % negative)",
                      xaxis=dict(title="net score", zeroline=True, zerolinewidth=2, zerolinecolor="#888"),
                      margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.12), font=dict(size=14))
    st.plotly_chart(fig, width="stretch")

    better_a = t[t["gap"] >= 5].sort_values("gap", ascending=False)
    better_b = t[t["gap"] <= -5].sort_values("gap")
    l, r = st.columns(2)
    with l:
        st.subheader(f"Where {a_name} is better")
        if better_a.empty:
            st.write("No clear advantage.")
        for asp, row in better_a.iterrows():
            st.markdown(f"**{asp}**: {row['gap']:+.0f} points")
    with r:
        st.subheader(f"Where {b_name} is better")
        if better_b.empty:
            st.write("No clear advantage.")
        for asp, row in better_b.iterrows():
            st.markdown(f"**{asp}**: {-row['gap']:+.0f} points")

    worst_a = t[a_name].idxmin()
    worst_b = t[b_name].idxmin()
    st.markdown("---")
    st.markdown(f"**Biggest weakness:** {a_name} → **{worst_a}**, {b_name} → **{worst_b}**.")

    with st.expander("Full table"):
        st.dataframe(t.rename(columns={"gap": f"{a_name} − {b_name}"}).sort_values(a_name, ascending=False),
                     width="stretch")


def page_live():
    st.title("Live Analyzer")
    st.caption("Paste any phone review to get its sentiment and the aspects it talks about.")
    examples = {
        "Choose an example...": "",
        "Positive": "Love this phone! The camera takes amazing pictures and the screen is so bright and sharp.",
        "Negative": "The battery drains in a few hours and the phone freezes all the time. Very disappointed.",
        "Mixed": "Great screen and fast delivery, but the battery life is terrible and the charger stopped working after a week.",
    }
    choice = st.selectbox("Example", list(examples))
    text = st.text_area("Review", value=examples[choice], height=140, placeholder="Type or paste a review here...")
    if not st.button("Analyze", type="primary"):
        return
    if len(text.split()) < 3:
        st.warning("Please enter at least a few words.")
        return

    probs = predict([text])[0]
    label = max(probs, key=probs.get)
    icon = {"positive": "😊", "neutral": "😐", "negative": "😠"}[label]
    c1, c2 = st.columns([1, 2])
    c1.metric("Overall sentiment", f"{icon} {label.capitalize()}", f"{probs[label] * 100:.0f}% confidence", delta_color="off")
    p = pd.DataFrame({"sentiment": list(probs), "probability": list(probs.values())})
    fig = px.bar(p, x="probability", y="sentiment", orientation="h", color="sentiment", color_discrete_map=COLORS, range_x=[0, 1])
    fig.update_layout(height=180, showlegend=False, margin=dict(t=10, b=10))
    c2.plotly_chart(fig, width="stretch")

    sents = split_sentences(text) or [text]
    rows = [(s, asp) for s in sents for asp in find_aspects(s)]
    st.subheader("Aspects mentioned")
    if not rows:
        st.write("No specific product aspect detected.")
        return
    preds = predict([s for s, _ in rows])
    for (s, asp), pr in zip(rows, preds):
        lab = max(pr, key=pr.get)
        st.markdown(f"<span style='color:{COLORS[lab]};font-weight:600'>● {asp}: {lab}</span> &nbsp; <small>{s}</small>",
                    unsafe_allow_html=True)


def page_about():
    st.title("About ReviewLens")
    _, _, cfg = load_model()
    st.markdown(f"""
**ReviewLens** reads customer reviews of Samsung phones and shows what customers like and what they complain about,
so product and marketing teams can act on feedback without reading thousands of reviews by hand.

Public Amazon Cell Phones Reviews dataset. After keeping Samsung products and cleaning,
**{ov['reviews']:,} reviews** of **{ov['products']} phones** ({ov['year_min']}–{ov['year_max']}).
Labels come from the star rating: 1–2 negative, 3 neutral, 4–5 positive.

1. Text cleaning and preprocessing
2. Sentiment classification: TF-IDF + Logistic Regression compared with two fine-tuned transformers, DistilBERT and RoBERTa. RoBERTa is slightly more accurate, but the app uses DistilBERT because it is half the size and faster
3. Aspect analysis: each review is split into sentences, sentences are linked to product aspects with a keyword dictionary, and the model scores each sentence
4. Results are aggregated into this dashboard, where two phone series can also be compared aspect by aspect

**Model used in this app:** {cfg.get('best_model', 'TF-IDF + Logistic Regression')}
""")
    st.markdown("#### Model results (test set)")
    st.dataframe(data["model_results"], hide_index=True, width="stretch")
    st.markdown("""
- Reviews go up to 2019, so newer models are not covered. The pipeline works on any new reviews (see Live Analyzer).
- Labels come from star ratings, which do not always match the text.
- The neutral class is the hardest to predict: 3-star reviews often mix praise and complaints.
- Aspect detection is keyword-based, so a few sentences are linked to the wrong aspect.

Alaa Qtishat (Team Leader) · Rwan Alsmadi · Sura Abualkheil · Tasneem Alsrour

Samsung Innovation Campus · AI Course Capstone Project
""")


{"Overview": page_overview, "Strengths & Weaknesses": page_aspects, "Compare Series": page_compare,
 "Live Analyzer": page_live, "About": page_about}[page]()
