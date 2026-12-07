import html
import io
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Spam Shield · Email Spam Detector",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    .hero {
        padding: 1.4rem 1.6rem; border-radius: 16px; margin-bottom: 1rem;
        background: linear-gradient(135deg, rgba(99,102,241,.18), rgba(236,72,153,.14));
        border: 1px solid rgba(128,128,128,.25);
    }
    .hero h1 {margin: 0; font-size: 2.1rem;}
    .hero p {margin: .3rem 0 0 0; opacity: .8;}
    .verdict {
        padding: 1.1rem 1.3rem; border-radius: 14px; border-left: 8px solid;
        margin-bottom: .6rem;
    }
    .verdict h2 {margin: 0; font-size: 1.6rem;}
    .verdict p {margin: .25rem 0 0 0; opacity: .85;}
    .v-spam {background: rgba(220,38,38,.12); border-color: #dc2626;}
    .v-ham  {background: rgba(22,163,74,.12); border-color: #16a34a;}
    .emailbox {
        padding: .9rem 1rem; border-radius: 12px; line-height: 1.75;
        border: 1px solid rgba(128,128,128,.3); max-height: 320px; overflow-y: auto;
        background: rgba(128,128,128,.06); font-size: .97rem;
    }
    .emailbox mark {padding: 1px 4px; border-radius: 4px; color: inherit;}
    .legend span {padding: 2px 8px; border-radius: 6px; margin-right: 8px; font-size: .85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Sample emails
# ----------------------------------------------------------------------------
SAMPLE_HAM = """Subject: Project review meeting tomorrow

Hi team,

I hope you are doing well.

This is a reminder that we have scheduled our project review meeting for tomorrow at 10:00 AM in the conference room.

Please bring your updated progress reports and be prepared to discuss the tasks completed this week.

Let me know if you have any questions.

Best regards,
Rahul"""

SAMPLE_SPAM = """Subject: URGENT!!! Special offer - cheap meds online, no prescription needed

Dear friend,

Get viagra, cialis and other discount pills at the LOWEST price guaranteed!!!
Limited time offer - order now and save 80%. No prescription required.

Click here to claim your FREE bonus: http://cheap-meds-4u.example.com

Hot stock alert: this penny stock will explode this week. Buy now before it is too late!"""

# ----------------------------------------------------------------------------
# Numbers from the training notebook (shown in the "Model Insights" tab)
# ----------------------------------------------------------------------------
METRICS = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
        "Accuracy": [0.9864, 0.9522, 0.9833],
        "Precision": [0.9787, 0.9617, 0.9789],
        "Recall": [0.9935, 0.9386, 0.9866],
        "F1 Score": [0.9860, 0.9500, 0.9827],
    }
)
LR_CONFUSION = [[3055, 63], [19, 2894]]  # rows: actual ham/spam, cols: predicted ham/spam


# ----------------------------------------------------------------------------
# Model loading + helpers
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    data = joblib.load("spam_detection_model.pkl")
    vectorizer, model, stop_words = data["vectorizer"], data["model"], data["stop_words"]
    return {
        "vectorizer": vectorizer,
        "model": model,
        "stop_words": stop_words,
        "vocab": vectorizer.vocabulary_,
        "names": np.array(vectorizer.get_feature_names_out()),
        "coefs": model.coef_[0],
    }


def preprocess(text, stop_words):
    """Same steps as the notebook: lowercase -> strip punctuation -> drop stopwords."""
    text = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return " ".join(w for w in text.split() if w not in stop_words)


def predict_proba(texts, art):
    cleaned = [preprocess(t, art["stop_words"]) for t in texts]
    X = art["vectorizer"].transform(cleaned)
    return art["model"].predict_proba(X)[:, 1], X, cleaned


def word_contributions(X_row, art):
    """Per-word push toward spam (+) or ham (-) for one email."""
    idx = X_row.nonzero()[1]
    counts = np.asarray(X_row[0, idx].todense()).ravel()
    contrib = art["coefs"][idx] * counts
    df = pd.DataFrame({"word": art["names"][idx], "count": counts.astype(int), "contribution": contrib})
    return df.sort_values("contribution", ascending=False)


def highlight_email(text, art, min_weight=0.4):
    vocab, coefs, stop_words = art["vocab"], art["coefs"], art["stop_words"]
    out = []
    for m in re.finditer(r"\S+|\s+", text):
        tok = m.group()
        if tok.isspace():
            out.append(html.escape(tok).replace("\n", "<br>"))
            continue
        clean = re.sub(r"[^a-z0-9]", "", tok.lower())
        idx = vocab.get(clean) if clean and clean not in stop_words else None
        if idx is not None and abs(coefs[idx]) >= min_weight:
            w = float(coefs[idx])
            alpha = min(0.18 + abs(w) / 5, 0.8)
            color = f"rgba(220,38,38,{alpha:.2f})" if w > 0 else f"rgba(22,163,74,{alpha:.2f})"
            out.append(
                f'<mark style="background:{color}" title="weight {w:+.2f}">{html.escape(tok)}</mark>'
            )
        else:
            out.append(html.escape(tok))
    return "".join(out)


def email_stats(text):
    words = text.split()
    caps = [w for w in words if len(w) > 2 and w.isupper() and w.isalpha()]
    return {
        "Words": len(words),
        "Characters": len(text),
        "Links": len(re.findall(r"https?://|www\.", text, flags=re.I)),
        "ALL-CAPS words": len(caps),
        "Exclamation marks": text.count("!"),
    }


def gauge(prob, threshold):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 44}},
            title={"text": "Spam probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#dc2626" if prob >= threshold else "#16a34a", "thickness": 0.3},
                "steps": [
                    {"range": [0, 30], "color": "rgba(22,163,74,.25)"},
                    {"range": [30, 70], "color": "rgba(234,179,8,.25)"},
                    {"range": [70, 100], "color": "rgba(220,38,38,.25)"},
                ],
                "threshold": {"line": {"color": "gray", "width": 4}, "thickness": 0.8, "value": threshold * 100},
            },
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def contribution_chart(df):
    top = pd.concat([df.head(8), df.tail(8)]).drop_duplicates("word")
    top = top[top["contribution"].abs() > 1e-9].sort_values("contribution")
    fig = go.Figure(
        go.Bar(
            x=top["contribution"],
            y=top["word"],
            orientation="h",
            marker_color=["#dc2626" if c > 0 else "#16a34a" for c in top["contribution"]],
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=max(300, 26 * len(top) + 80),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="← pushes toward NOT SPAM      pushes toward SPAM →",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def label_for(prob, threshold):
    return "SPAM" if prob >= threshold else "NOT SPAM"


def risk_level(prob):
    return "High risk" if prob >= 0.7 else "Suspicious" if prob >= 0.3 else "Low risk"


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
if "email_input" not in st.session_state:
    st.session_state.email_input = ""
if "history" not in st.session_state:
    st.session_state.history = []


def set_text(value):
    st.session_state.email_input = value


# ----------------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------------
try:
    art = load_model()
except Exception as e:
    st.error(f"Could not load `spam_detection_model.pkl`: {e}")
    st.stop()

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Spam threshold",
        0.10, 0.90, 0.50, 0.05,
        help="Emails with a spam probability at or above this value are flagged as spam. "
        "Lower = stricter (catches more spam, more false alarms). Higher = more lenient.",
    )
    show_highlight = st.toggle("Highlight key words in email", value=True)
    show_chart = st.toggle("Show word-impact chart", value=True)

    st.divider()
    st.subheader("📈 Session summary")
    hist_df = pd.DataFrame(st.session_state.history)
    c1, c2 = st.columns(2)
    c1.metric("Checked", len(hist_df))
    c2.metric("Spam found", int((hist_df["Verdict"] == "SPAM").sum()) if len(hist_df) else 0)
    if st.button("🗑️ Clear history", width="stretch"):
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.caption("Logistic Regression + Bag-of-Words (5,000 features) trained on the Enron email dataset.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🛡️ Spam Shield</h1>
        <p>Paste an email, see whether it's spam, and understand <b>why</b> the model decided that.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_check, tab_batch, tab_insights, tab_about = st.tabs(
    ["🔍 Check an email", "📂 Batch check", "📊 Model insights", "ℹ️ How it works"]
)

# ----------------------------------------------------------------------------
# Tab 1 – single email
# ----------------------------------------------------------------------------
with tab_check:
    b1, b2, b3, _ = st.columns([1.2, 1.2, 1, 3])
    b1.button("✅ Try a normal email", on_click=set_text, args=(SAMPLE_HAM,), width="stretch")
    b2.button("🚨 Try a spam email", on_click=set_text, args=(SAMPLE_SPAM,), width="stretch")
    b3.button("🧹 Clear", on_click=set_text, args=("",), width="stretch")

    email_text = st.text_area(
        "Email text (subject + body)",
        key="email_input",
        height=220,
        placeholder="Subject: ...\n\nPaste the email here",
    )

    analyze = st.button("Analyze email", type="primary", key="analyze_btn")

    if analyze:
        if not email_text.strip():
            st.warning("Please paste some email text first, or try one of the sample emails above.")
        else:
            probs, X, cleaned = predict_proba([email_text], art)
            if not cleaned[0]:
                st.warning("Nothing left to analyse after cleaning the text. Try a longer email.")
            else:
                prob = float(probs[0])
                verdict = label_for(prob, threshold)

                st.session_state.history.insert(
                    0,
                    {
                        "Time": datetime.now().strftime("%H:%M:%S"),
                        "Email preview": (email_text.strip().replace("\n", " ")[:70] + "…"),
                        "Verdict": verdict,
                        "Spam probability": round(prob * 100, 1),
                    },
                )

                left, right = st.columns([1.1, 1])
                with left:
                    css = "v-spam" if verdict == "SPAM" else "v-ham"
                    icon = "🚨" if verdict == "SPAM" else "✅"
                    detail = (
                        "This email shows strong spam characteristics."
                        if verdict == "SPAM"
                        else "This email looks like a legitimate message."
                    )
                    st.markdown(
                        f'<div class="verdict {css}"><h2>{icon} {verdict}</h2>'
                        f"<p>{risk_level(prob)} · {detail}</p></div>",
                        unsafe_allow_html=True,
                    )
                    stats = email_stats(email_text)
                    cols = st.columns(len(stats))
                    for col, (k, v) in zip(cols, stats.items()):
                        col.metric(k, v)
                with right:
                    st.plotly_chart(gauge(prob, threshold), width="stretch")
                    st.caption(f"Grey line = your threshold ({threshold:.0%}).")

                contrib = word_contributions(X, art)

                if show_highlight:
                    st.subheader("🖍️ What the model noticed")
                    st.markdown(
                        '<div class="legend"><span style="background:rgba(220,38,38,.4)">spam-like word</span>'
                        '<span style="background:rgba(22,163,74,.4)">legitimate-like word</span>'
                        "<span style='opacity:.7'>darker = stronger influence · hover a word to see its weight</span></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div class="emailbox">{highlight_email(email_text, art)}</div>',
                        unsafe_allow_html=True,
                    )

                if show_chart:
                    st.subheader("📊 Words that moved the decision")
                    c_left, c_right = st.columns([1.4, 1])
                    with c_left:
                        st.plotly_chart(contribution_chart(contrib), width="stretch")
                    with c_right:
                        st.markdown("**Top spam signals**")
                        spam_words = contrib[contrib["contribution"] > 0].head(5)
                        st.write(", ".join(f"`{w}`" for w in spam_words["word"]) or "_none_")
                        st.markdown("**Top legitimate signals**")
                        ham_words = contrib[contrib["contribution"] < 0].tail(5).iloc[::-1]
                        st.write(", ".join(f"`{w}`" for w in ham_words["word"]) or "_none_")
                        st.info(
                            "Tip: the model was trained on Enron corporate emails, so work-related "
                            "vocabulary (meetings, reports, schedules) pushes strongly toward *not spam*."
                        )

    if st.session_state.history:
        with st.expander(f"🕘 History ({len(st.session_state.history)} checks this session)", expanded=False):
            st.dataframe(
                pd.DataFrame(st.session_state.history),
                width="stretch",
                hide_index=True,
                column_config={
                    "Spam probability": st.column_config.ProgressColumn(
                        "Spam probability", min_value=0, max_value=100, format="%.1f%%"
                    )
                },
            )

# ----------------------------------------------------------------------------
# Tab 2 – batch
# ----------------------------------------------------------------------------
with tab_batch:
    st.write("Check many emails at once. Upload a CSV **or** paste several emails separated by a line containing `---`.")
    mode = st.radio("Input type", ["Paste multiple emails", "Upload CSV"], horizontal=True)

    texts = []
    if mode == "Paste multiple emails":
        raw = st.text_area(
            "Emails (separate each with a line of ---)",
            height=220,
            key="batch_text",
            placeholder="First email...\n---\nSecond email...\n---\nThird email...",
        )
        texts = [t.strip() for t in re.split(r"^\s*---\s*$", raw, flags=re.M) if t.strip()]
    else:
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            try:
                df_up = pd.read_csv(up)
                col = st.selectbox("Column that contains the email text", df_up.columns)
                texts = df_up[col].dropna().astype(str).tolist()
            except Exception as e:
                st.error(f"Could not read that file: {e}")

    if st.button("Run batch check", type="primary", disabled=not texts):
        probs, _, _ = predict_proba(texts, art)
        res = pd.DataFrame(
            {
                "Email preview": [t.replace("\n", " ")[:90] for t in texts],
                "Verdict": [label_for(p, threshold) for p in probs],
                "Spam probability": np.round(probs * 100, 1),
            }
        )
        n_spam = int((res["Verdict"] == "SPAM").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Emails checked", len(res))
        m2.metric("Flagged as spam", n_spam)
        m3.metric("Spam rate", f"{n_spam / len(res):.0%}")
        st.dataframe(
            res,
            width="stretch",
            hide_index=True,
            column_config={
                "Spam probability": st.column_config.ProgressColumn(
                    "Spam probability", min_value=0, max_value=100, format="%.1f%%"
                )
            },
        )
        buf = io.StringIO()
        res.to_csv(buf, index=False)
        st.download_button("⬇️ Download results (CSV)", buf.getvalue(), "spam_results.csv", "text/csv")

# ----------------------------------------------------------------------------
# Tab 3 – model insights
# ----------------------------------------------------------------------------
with tab_insights:
    st.subheader("Model performance (held-out test set, 6,031 emails)")
    best = METRICS.iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{best['Accuracy']:.2%}")
    k2.metric("Precision", f"{best['Precision']:.2%}", help="Of emails flagged as spam, how many really were.")
    k3.metric("Recall", f"{best['Recall']:.2%}", help="Of all real spam, how much was caught.")
    k4.metric("F1 score", f"{best['F1 Score']:.2%}")
    st.caption("Deployed model: Logistic Regression (best overall of the three models compared).")

    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown("**Model comparison**")
        fig = go.Figure()
        for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:
            fig.add_bar(name=metric, x=METRICS["Model"], y=METRICS[metric])
        fig.update_layout(
            barmode="group", height=360, yaxis=dict(range=[0.9, 1.0]),
            margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig, width="stretch")
    with c_b:
        st.markdown("**Confusion matrix (Logistic Regression)**")
        cm = go.Figure(
            go.Heatmap(
                z=LR_CONFUSION,
                x=["Predicted ham", "Predicted spam"],
                y=["Actual ham", "Actual spam"],
                text=LR_CONFUSION, texttemplate="%{text}", textfont={"size": 22},
                colorscale="Blues", showscale=False,
            )
        )
        cm.update_yaxes(autorange="reversed")
        cm.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(cm, width="stretch")
        st.caption("63 legitimate emails wrongly flagged as spam · 19 spam emails missed.")

    st.divider()
    st.subheader("What the model learned")
    order = np.argsort(art["coefs"])
    top_spam = order[::-1][:15]
    top_ham = order[:15]
    w1, w2 = st.columns(2)
    for col, idx, title, color in [
        (w1, top_spam, "🚨 Strongest spam words", "#dc2626"),
        (w2, top_ham, "✅ Strongest legitimate words", "#16a34a"),
    ]:
        with col:
            st.markdown(f"**{title}**")
            f = go.Figure(
                go.Bar(x=np.abs(art["coefs"][idx])[::-1], y=art["names"][idx][::-1],
                       orientation="h", marker_color=color)
            )
            f.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10),
                            xaxis_title="Weight (strength)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(f, width="stretch")

    st.subheader("🔎 Look up a word")
    q = st.text_input("Type a word to see how the model treats it", placeholder="e.g. free, meeting, viagra")
    if q:
        w = re.sub(r"[^a-z0-9]", "", q.lower())
        if w in art["stop_words"]:
            st.info(f"`{w}` is a stopword and is ignored by the model.")
        elif w in art["vocab"]:
            weight = float(art["coefs"][art["vocab"][w]])
            kind = "SPAM" if weight > 0 else "NOT SPAM"
            st.success(f"`{w}` has weight **{weight:+.2f}**, so it pushes toward **{kind}**.")
        else:
            st.warning(f"`{w}` is not in the model's 5,000-word vocabulary, so it has no effect.")

# ----------------------------------------------------------------------------
# Tab 4 – about
# ----------------------------------------------------------------------------
with tab_about:
    st.subheader("How the detector works")
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown("### 1️⃣ Clean\nLowercase the text, remove punctuation and common filler words (the, is, and…).")
    s2.markdown("### 2️⃣ Count\nCount how often each of the 5,000 most useful words appears (bag-of-words).")
    s3.markdown("### 3️⃣ Score\nLogistic Regression gives each word a weight and adds them up into a spam probability.")
    s4.markdown("### 4️⃣ Decide\nIf the probability is above your threshold, the email is flagged as spam.")

    st.subheader("Good to know")
    st.markdown(
        """
- **Trained on Enron emails** (≈30,000 unique messages), so it is strongest on English business-style email
  and classic spam (pharmacy, stock tips, promotions).
- **It reads words, not context.** Modern phishing written in polished language, images, or non-English
  text may slip through.
- **The threshold is your choice.** Lower it to catch more spam at the cost of more false alarms.
- **Your emails are not stored.** Everything lives only in your current browser session.
        """
    )
