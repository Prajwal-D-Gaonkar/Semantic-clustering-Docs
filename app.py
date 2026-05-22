import streamlit as st
import pickle
import numpy as np
import json
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from wordcloud import WordCloud
import matplotlib.pyplot as plt

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# ── Load models ────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open('embeddings/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('embeddings/lsa_model.pkl', 'rb') as f:
        lsa = pickle.load(f)
    with open('embeddings/kmeans_model.pkl', 'rb') as f:
        kmeans = pickle.load(f)
    with open('data/cleaned_docs.json') as f:
        meta = json.load(f)

    embeddings    = np.load('embeddings/tfidf_embeddings.npy')
    kmeans_labels = np.load('embeddings/kmeans_labels.npy')

    docs           = meta['docs']
    labels         = meta['labels']
    category_names = meta['category_names']

    tokenized_corpus = [doc.split() for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)

    return vectorizer, lsa, kmeans, embeddings, kmeans_labels, docs, labels, category_names, bm25

vectorizer, lsa, kmeans, corpus_embeddings, kmeans_labels, docs, labels, category_names, bm25 = load_models()

# ── Cleaner ────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words('english'))

def clean(text):
    text   = text.lower()
    text   = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens
              if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)

def normalize_scores(scores):
    mn, mx = scores.min(), scores.max()
    if mx - mn == 0:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)

# ── RRF Fusion ─────────────────────────────────────────────────
def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = np.zeros(len(ranked_lists[0]))
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked):
            scores[idx] += 1 / (k + rank + 1)
    return scores

# ── IR Evaluation Metrics ──────────────────────────────────────
def precision_at_k(retrieved_indices, relevant_cluster, k):
    top_k    = retrieved_indices[:k]
    relevant = sum(1 for i in top_k if kmeans_labels[i] == relevant_cluster)
    return relevant / k

def recall_at_k(retrieved_indices, relevant_cluster, k):
    top_k              = retrieved_indices[:k]
    total_relevant     = np.sum(kmeans_labels == relevant_cluster)
    retrieved_relevant = sum(1 for i in top_k if kmeans_labels[i] == relevant_cluster)
    if total_relevant == 0:
        return 0.0
    return retrieved_relevant / total_relevant

def average_precision(retrieved_indices, relevant_cluster):
    hits, ap = 0, 0.0
    for i, idx in enumerate(retrieved_indices):
        if kmeans_labels[idx] == relevant_cluster:
            hits += 1
            ap   += hits / (i + 1)
    return ap / max(hits, 1)

def precision_recall_curve(retrieved_indices, relevant_cluster, max_k=20):
    precisions, recalls = [], []
    for k in range(1, max_k + 1):
        precisions.append(precision_at_k(retrieved_indices, relevant_cluster, k))
        recalls.append(recall_at_k(retrieved_indices, relevant_cluster, k))
    return precisions, recalls

def compute_map(relevant_cluster, n_queries=5):
    aps          = []
    cluster_docs = np.where(kmeans_labels == relevant_cluster)[0]
    n_queries    = min(n_queries, len(cluster_docs))
    sample_idxs  = np.random.choice(cluster_docs, n_queries, replace=False)
    for idx in sample_idxs:
        q_vec       = corpus_embeddings[idx:idx+1]
        cos_s       = normalize_scores(cosine_similarity(q_vec, corpus_embeddings)[0])
        bm25_s      = normalize_scores(np.array(bm25.get_scores(docs[idx].split())))
        cos_r       = np.argsort(cos_s)[::-1]
        bm25_r      = np.argsort(bm25_s)[::-1]
        rrf_s       = reciprocal_rank_fusion([cos_r, bm25_r])
        retrieved   = np.argsort(rrf_s)[::-1]
        aps.append(average_precision(retrieved, relevant_cluster))
    return float(np.mean(aps))

# ── UI Setup ───────────────────────────────────────────────────
st.set_page_config(page_title="Hybrid IR System", page_icon="🔍", layout="wide")

st.title("🔍 Hybrid Document Retrieval & Evaluation System")
st.markdown(
    "Upload a document — retrieves similar documents using "
    "**BM25 + Cosine Similarity** fused with **Reciprocal Rank Fusion (RRF)** "
    "and evaluated with **Precision, Recall & MAP**."
)

# Sidebar
st.sidebar.header("⚙️ Settings")
top_n     = st.sidebar.slider("Number of results (K)", 3, 20, 10)
n_queries = st.sidebar.slider("MAP sample queries",    3, 15,  5)
rrf_k     = st.sidebar.slider("RRF constant (k)",     10, 100, 60,
                               help="Higher k reduces the impact of top ranks")

st.sidebar.markdown("---")
st.sidebar.markdown("**Fusion method:** Reciprocal Rank Fusion")
st.sidebar.latex(r"RRF(d) = \sum_r \frac{1}{k + rank_r(d)}")

uploaded_file = st.file_uploader("Upload a `.txt` file", type=["txt"])

if uploaded_file:
    raw_text = uploaded_file.read().decode("utf-8")
    cleaned  = clean(raw_text)
    tokens   = cleaned.split()

    # ── Embed ──────────────────────────────────────────────────
    vec_tfidf = vectorizer.transform([cleaned])
    vec_lsa   = lsa.transform(vec_tfidf)

    # ── Individual scores ──────────────────────────────────────
    cos_scores  = cosine_similarity(vec_lsa, corpus_embeddings)[0]
    bm25_scores = np.array(bm25.get_scores(tokens))
    cos_norm    = normalize_scores(cos_scores)
    bm25_norm   = normalize_scores(bm25_scores)

    # ── Ranked lists ───────────────────────────────────────────
    cos_ranked  = np.argsort(cos_norm)[::-1]
    bm25_ranked = np.argsort(bm25_norm)[::-1]

    # ── RRF fusion ─────────────────────────────────────────────
    rrf_scores  = reciprocal_rank_fusion([cos_ranked, bm25_ranked], k=rrf_k)
    rrf_ranked  = np.argsort(rrf_scores)[::-1]
    top_indices = rrf_ranked[:top_n]

    # ── Linear fusion (for comparison) ─────────────────────────
    linear_scores = 0.5 * cos_norm + 0.5 * bm25_norm
    linear_ranked = np.argsort(linear_scores)[::-1]

    # ── Cluster prediction ─────────────────────────────────────
    cluster_id      = int(kmeans.predict(vec_lsa)[0])
    distances       = kmeans.transform(vec_lsa)[0]
    predicted_label = category_names[cluster_id % len(category_names)]
    confidence      = round(1 / (1 + distances[cluster_id]) * 100, 2)

    # ══════════════════════════════════════════════════════════
    tab1, tab2, tab3 = st.tabs(["📄 Results", "📊 Evaluation Metrics", "☁️ Analysis"])

    # ── TAB 1: Results ─────────────────────────────────────────
    with tab1:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📝 Document Preview")
            st.text_area("Content",
                         raw_text[:400] + ("..." if len(raw_text) > 400 else ""),
                         height=130, label_visibility="collapsed")

            st.subheader("🏷️ Cluster Prediction")
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Topic", predicted_label)
            c2.metric("Confidence",      f"{confidence}%")
            c3.metric("Cluster ID",      f"#{cluster_id}")

            st.subheader("📊 Topic Similarities")
            sims = [
                (category_names[i % len(category_names)],
                 round(1 / (1 + distances[i]) * 100, 2))
                for i in range(len(distances))
            ]
            sims.sort(key=lambda x: x[1], reverse=True)
            for name, score in sims:
                st.write(f"{'✅ ' if name == predicted_label else ''}**{name}** — {score}%")
                st.progress(score / 100)

        with col2:
            st.subheader(f"📄 Top {top_n} Retrieved Documents (RRF)")
            for rank, idx in enumerate(top_indices):
                is_relevant = kmeans_labels[idx] == cluster_id
                tag = "✅ Relevant" if is_relevant else "❌ Not Relevant"
                with st.expander(
                    f"#{rank+1} {tag} — {category_names[labels[idx]]} | "
                    f"RRF: {rrf_scores[idx]:.4f}"
                ):
                    st.markdown(f"**Category:** `{category_names[labels[idx]]}`")
                    st.markdown(f"**Cluster:** `{kmeans_labels[idx]}`")
                    st.markdown(
                        f"Cosine `{cos_norm[idx]:.4f}` · "
                        f"BM25 `{bm25_norm[idx]:.4f}` · "
                        f"RRF `{rrf_scores[idx]:.4f}`"
                    )
                    st.text(docs[idx][:400] + ("..." if len(docs[idx]) > 400 else ""))

    # ── TAB 2: Evaluation ──────────────────────────────────────
    with tab2:
        st.subheader("📐 Evaluation Metrics")

        k_vals  = sorted(set([1, 3, 5, 10, min(top_n, 20)]))
        methods = {
            "Cosine":  cos_ranked,
            "BM25":    bm25_ranked,
            "Linear":  linear_ranked,
            "RRF":     rrf_ranked,
        }

        # Precision@K and Recall@K table
        st.markdown("#### Precision@K and Recall@K")
        metric_table = {"K": k_vals}
        for method_name, ranked in methods.items():
            metric_table[f"P@K ({method_name})"] = [
                round(precision_at_k(ranked, cluster_id, k), 4) for k in k_vals
            ]
            metric_table[f"R@K ({method_name})"] = [
                round(recall_at_k(ranked, cluster_id, k), 4) for k in k_vals
            ]
        st.dataframe(metric_table, use_container_width=True)

        # Average Precision
        st.markdown("#### Average Precision per Method")
        ap_cols = st.columns(4)
        for col, (method_name, ranked) in zip(ap_cols, methods.items()):
            ap = average_precision(ranked, cluster_id)
            col.metric(f"AP — {method_name}", f"{ap:.4f}")

        # MAP
        st.markdown("#### MAP (Mean Average Precision)")
        with st.spinner(f"Computing MAP over {n_queries} sample queries..."):
            map_score = compute_map(cluster_id, n_queries)
        st.metric(f"MAP — RRF ({n_queries} queries)", f"{map_score:.4f}")

        # Precision-Recall Curve
        st.markdown("#### Precision-Recall Curve")
        colors = {"Cosine": "#4C9BE8", "BM25": "#E87B4C",
                  "Linear": "#9B59B6", "RRF": "#6ABF69"}
        fig, ax = plt.subplots(figsize=(7, 4))
        for method_name, ranked in methods.items():
            prec, rec = precision_recall_curve(ranked, cluster_id, max_k=20)
            ax.plot(rec, prec, marker='o', markersize=3,
                    label=method_name, color=colors[method_name])
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve — All Methods")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.patch.set_alpha(0)
        st.pyplot(fig)

        # Precision@K bar chart
        st.markdown("#### Precision@K Comparison")
        fig2, ax2 = plt.subplots(figsize=(8, 3.5))
        x     = np.arange(len(k_vals))
        width = 0.2
        for i, (method_name, ranked) in enumerate(methods.items()):
            p_vals = [precision_at_k(ranked, cluster_id, k) for k in k_vals]
            ax2.bar(x + i * width, p_vals, width,
                    label=method_name, color=list(colors.values())[i])
        ax2.set_xticks(x + width * 1.5)
        ax2.set_xticklabels([f"K={k}" for k in k_vals])
        ax2.set_ylabel("Precision")
        ax2.set_title("Precision@K — All Methods")
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        fig2.patch.set_alpha(0)
        st.pyplot(fig2)

    # ── TAB 3: Analysis ────────────────────────────────────────
    with tab3:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("☁️ Query Word Cloud")
            if cleaned.strip():
                wc = WordCloud(width=500, height=280, background_color=None,
                               mode="RGBA", colormap="Blues").generate(cleaned)
                fig_wc, ax_wc = plt.subplots(figsize=(5, 3))
                ax_wc.imshow(wc, interpolation='bilinear')
                ax_wc.axis('off')
                fig_wc.patch.set_alpha(0)
                st.pyplot(fig_wc)
            else:
                st.info("Not enough words to generate word cloud.")

        with col2:
            st.subheader("📈 Score Distribution (Top Results)")
            n_show = min(top_n, 10)
            fig3, ax3 = plt.subplots(figsize=(5, 3))
            x     = np.arange(n_show)
            width = 0.22
            ax3.bar(x - width*1.5, cos_norm[rrf_ranked[:n_show]],    width, label="Cosine", color="#4C9BE8")
            ax3.bar(x - width*0.5, bm25_norm[rrf_ranked[:n_show]],   width, label="BM25",   color="#E87B4C")
            ax3.bar(x + width*0.5, linear_scores[rrf_ranked[:n_show]],width, label="Linear", color="#9B59B6")
            ax3.bar(x + width*1.5, rrf_scores[rrf_ranked[:n_show]],   width, label="RRF",    color="#6ABF69")
            ax3.set_xticks(x)
            ax3.set_xticklabels([f"#{i+1}" for i in range(n_show)], fontsize=8)
            ax3.legend(fontsize=8)
            ax3.set_title("Score breakdown — top results", fontsize=9)
            fig3.patch.set_alpha(0)
            st.pyplot(fig3)

        st.subheader("📋 Document Stats")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total Words",  len(raw_text.split()))
        s2.metric("Unique Words", len(set(raw_text.lower().split())))
        s3.metric("Cluster ID",   f"#{cluster_id}")
        s4.metric("Corpus Size",  f"{len(docs)} docs")

else:
    st.info("👆 Upload a `.txt` file to get started.")
    st.markdown("### How the system works")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Fusion — Reciprocal Rank Fusion")
        st.latex(r"RRF(d) = \frac{1}{k + rank_{cosine}(d)} + \frac{1}{k + rank_{BM25}(d)}")
        st.markdown("""
        | Method | Strength |
        |--------|----------|
        | **BM25** | Exact keyword matching |
        | **Cosine (LSA)** | Semantic similarity |
        | **Linear** | Weighted score blend |
        | **RRF** | Robust rank-based fusion |
        """)
    with col2:
        st.markdown("#### Evaluation Metrics")
        st.markdown("""
        | Metric | What it measures |
        |--------|-----------------|
        | **Precision@K** | Accuracy of top K results |
        | **Recall@K** | Coverage of relevant docs |
        | **AP** | Ranking quality per query |
        | **MAP** | Mean AP across queries |
        """)

    st.markdown("**Topics in corpus:**")
    for name in category_names:
        st.markdown(f"- `{name}`")