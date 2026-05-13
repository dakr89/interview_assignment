# Call-level topic clusters: MiniLM embeddings + KMeans, labels in TOPIC_MAP.

import os

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from data_loader import load_transcripts

DATASET_PATH = "dataset"
N_CLUSTERS = 5
EMBED_MODEL = "all-MiniLM-L6-v2"

TOPIC_MAP = {
    0: "Billing or invoice problems",
    1: "Accounts and contracts",
    2: "Troubleshooting / root cause",
    3: "Wrapping up and next steps",
    4: "Product setup and how-to",
}


def add_call_topics(
    sentences_df: pd.DataFrame, calls_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Embed each call's text, cluster calls into topics, then add those topics to every sentence."""
    print("task1: topics")
    if calls_df.empty:
        raise ValueError("calls_df is empty")

    embedder = SentenceTransformer(EMBED_MODEL)
    call_embeddings = embedder.encode(calls_df["full_text"].tolist(), show_progress_bar=False)

    n_clusters = min(N_CLUSTERS, len(calls_df))
    if n_clusters < N_CLUSTERS:
        print(f"  (using {n_clusters} clusters — fewer calls than N_CLUSTERS)")

    calls_out = calls_df.copy()
    calls_out["topic_cluster"] = KMeans(
        n_clusters=n_clusters, random_state=42, n_init=10
    ).fit_predict(call_embeddings)
    calls_out["topic_name"] = calls_out["topic_cluster"].map(TOPIC_MAP).fillna("Other")

    if len(calls_out) > n_clusters:
        print(f"  silhouette: {silhouette_score(call_embeddings, calls_out['topic_cluster']):.3f}")

    topic_cols = calls_out[["transcript_id", "topic_cluster", "topic_name"]]
    sentences_out = sentences_df.merge(topic_cols, on="transcript_id", how="left")

    print("  topic counts:", dict(calls_out["topic_name"].value_counts()))

    return sentences_out, calls_out


def save_output(sentences_df: pd.DataFrame, calls_df: pd.DataFrame) -> None:
    """Write task1 topic CSVs under outputs/."""
    os.makedirs("outputs", exist_ok=True)
    call_cols = [
        "transcript_id",
        "call_type",
        "topic_cluster",
        "topic_name",
        "num_sentences",
        "duration_sec",
        "dominant_sentiment",
    ]
    sentences_df[
        [
            "transcript_id",
            "call_type",
            "index",
            "speaker_name",
            "sentence",
            "topic_cluster",
            "topic_name",
        ]
    ].to_csv("outputs/task1_topics_sentences.csv", index=False)
    calls_df[call_cols].to_csv("outputs/task1_topics_calls.csv", index=False)
    print("task1: wrote outputs/task1_topics_*.csv")


if __name__ == "__main__":
    s, c = load_transcripts(DATASET_PATH)
    s, c = add_call_topics(s, c)
    save_output(s, c)
