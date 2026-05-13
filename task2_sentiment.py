# Sentiment rollups from transcript sentimentType + matplotlib charts.

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import load_transcripts

DATASET_PATH = "dataset"

OUT_SENTENCES = "outputs/task2_sentiment_sentences.csv"
OUT_SPEAKERS = "outputs/task2_speaker_sentiment.csv"
OUT_CALLTYPE = "outputs/task2_calltype_sentiment.csv"
OUT_CHART_TYPE = "outputs/task2_sentiment_by_call_type.png"
OUT_CHART_ARC = "outputs/task2_sentiment_arc.png"

ARC_TIME_BUCKETS = 10

BAR_COLORS = {
    "positive_pct": "#4CAF50",
    "neutral_pct": "#90A4AE",
    "negative_pct": "#EF5350",
}
BAR_LABELS = {
    "positive_pct": "Positive",
    "neutral_pct": "Neutral",
    "negative_pct": "Negative",
}

LINE_COLORS_BY_CALL_TYPE = {
    "customer_support": "#1976D2",
    "external": "#388E3C",
    "internal": "#F57C00",
    "unknown": "#9E9E9E",
}

_SENT_ORDER = ("positive", "neutral", "negative")


def speaker_sentiment(sentences_df: pd.DataFrame) -> pd.DataFrame:
    """Turns and positive/neutral/negative counts per transcript, call_type, and speaker."""
    gcols = ["transcript_id", "call_type", "speaker_name"]
    dummies = pd.get_dummies(sentences_df["sentimentType"], dtype=int)
    rolled = pd.concat([sentences_df[gcols], dummies], axis=1).groupby(gcols, as_index=False).sum()
    turns = sentences_df.groupby(gcols, sort=False).size().reset_index(name="turns")
    out = rolled.merge(turns, on=gcols)
    for lab in _SENT_ORDER:
        if lab not in out.columns:
            out[lab] = 0
    out["positive_pct"] = (out["positive"] / out["turns"] * 100).round(1)
    out["negative_pct"] = (out["negative"] / out["turns"] * 100).round(1)
    extra = [c for c in out.columns if c not in {*gcols, "turns", *_SENT_ORDER, "positive_pct", "negative_pct"}]
    return out.drop(columns=extra, errors="ignore")


def calltype_sentiment(calls_df: pd.DataFrame) -> pd.DataFrame:
    """Mean positive/neutral/negative % on call rows, grouped by call_type."""
    return (
        calls_df.groupby("call_type")[["positive_pct", "neutral_pct", "negative_pct"]]
        .mean()
        .round(1)
        .reset_index()
    )


_BAR_COLS = tuple(BAR_COLORS)


def _write_sentiment_charts(ct_df: pd.DataFrame, sentences_df: pd.DataFrame) -> None:
    os.makedirs("outputs", exist_ok=True)

    def _save(fig, path: str) -> None:
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  chart: {path}")

    # Stacked horizontal bars: mean sentiment % by call_type
    if ct_df.empty:
        print(f"  skip chart (no rows): {OUT_CHART_TYPE}")
    else:
        n = len(ct_df)
        fig, ax = plt.subplots(figsize=(8, max(3.0, n * 1.2)))
        y = np.arange(n, dtype=float)
        widths = ct_df[list(_BAR_COLS)].to_numpy(dtype=np.float64)
        left = np.zeros(n, dtype=np.float64)
        for j, col in enumerate(_BAR_COLS):
            w = widths[:, j]
            color = BAR_COLORS[col]
            ax.barh(y, w, left=left, color=color, label=BAR_LABELS[col], height=0.5)
            for i in np.flatnonzero(w > 5):
                ax.text(
                    left[i] + w[i] / 2,
                    i,
                    f"{w[i]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white",
                    fontweight="bold",
                )
            left += w
        ax.set_yticks(y)
        ax.set_yticklabels(ct_df["call_type"].str.replace("_", " ").str.title())
        ax.set_xlabel("Percentage of sentences (%)")
        ax.set_title("Sentiment by call type", fontsize=13, fontweight="bold")
        ax.legend(loc="lower right")
        ax.set_xlim(0, 100)
        _save(fig, OUT_CHART_TYPE)

    if sentences_df.empty:
        print(f"  skip chart (no sentences): {OUT_CHART_ARC}")
        return

    # Line chart: positive % over time buckets per call_type (rows already time-ordered globally)
    fig, ax = plt.subplots(figsize=(9, 4))
    ticks = np.arange(1, ARC_TIME_BUCKETS + 1)
    s_by_time = sentences_df.sort_values("time")

    for call_type, grp in s_by_time.groupby("call_type", sort=False):
        ordered = (grp["sentimentType"].to_numpy() == "positive").astype(np.float64)
        m = ordered.size
        if m == 0:
            ys = np.zeros(ARC_TIME_BUCKETS)
        else:
            step = max(m // ARC_TIME_BUCKETS, 1)
            ys = np.empty(ARC_TIME_BUCKETS, dtype=np.float64)
            for b in range(ARC_TIME_BUCKETS):
                s0, s1 = b * step, (b + 1) * step
                seg = ordered[s0:s1]
                ys[b] = 100.0 * float(seg.mean()) if seg.size else 0.0
        color = LINE_COLORS_BY_CALL_TYPE.get(call_type, "#9E9E9E")
        label = call_type.replace("_", " ").title()
        ax.plot(ticks, ys, marker="o", label=label, color=color, linewidth=2)

    ax.set_xticks(ticks)
    ax.set_xticklabels([f"T{i}" for i in ticks])
    ax.set_ylabel("Positive sentiment (%)")
    ax.set_xlabel("Call progression (T1 start .. T10 end)")
    ax.set_title("Positive % over call timeline", fontsize=13, fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 100)
    _save(fig, OUT_CHART_ARC)


def run_sentiment_analysis(
    sentences_df: pd.DataFrame, calls_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Roll up sentiment, write charts; return speaker-level df and call-type means."""
    print("task2: sentiment")
    n = len(sentences_df)
    if not n:
        print("  sentiment: (no sentences)")
    else:
        counts = sentences_df["sentimentType"].value_counts()
        parts = [f"{name}={counts.get(name, 0)} ({100 * counts.get(name, 0) / n:.1f}%)" for name in _SENT_ORDER]
        print("  sentiment:", ", ".join(parts))

    ct_df = calltype_sentiment(calls_df)
    if not ct_df.empty:
        print("  by call_type (mean % on call rows):")
        print(ct_df.to_string(index=False))

    spk_full = speaker_sentiment(sentences_df)
    _write_sentiment_charts(ct_df, sentences_df)

    return spk_full, ct_df


def save_outputs(sentences_df: pd.DataFrame, spk: pd.DataFrame, ct_df: pd.DataFrame) -> None:
    """Write task2 sentence, speaker, and call_type sentiment CSVs."""
    os.makedirs("outputs", exist_ok=True)
    cols = [
        "transcript_id",
        "call_type",
        "index",
        "speaker_name",
        "sentence",
        "sentimentType",
        "time",
        "endTime",
    ]
    sentences_df[cols].to_csv(OUT_SENTENCES, index=False)
    spk.to_csv(OUT_SPEAKERS, index=False)
    ct_df.to_csv(OUT_CALLTYPE, index=False)
    print(f"task2: wrote {OUT_SENTENCES}, {OUT_SPEAKERS}, {OUT_CALLTYPE}")


if __name__ == "__main__":
    s, c = load_transcripts(DATASET_PATH)
    spk, ct = run_sentiment_analysis(s, c)
    save_outputs(s, spk, ct)
