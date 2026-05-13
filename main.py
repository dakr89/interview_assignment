import os

from data_loader import load_transcripts
from task1_topics import add_call_topics
from task2_sentiment import run_sentiment_analysis
from task3_insights import run_insights


def write_key_insights_brief(calls_df) -> None:
    """Plain-English bullets from the final call table (sounds like quick analyst notes)."""
    n = len(calls_df)
    if n == 0:
        return
    lines: list[str] = []
    lines.append(f"Quick read — {n} calls in this export\n")

    top_topic = calls_df["topic_name"].value_counts().head(1)
    lines.append(
        f"- Most calls bucket as “{top_topic.index[0]}” ({int(top_topic.iloc[0])} of {n}). "
        "That is from grouping similar full-call text, not a hand label per line.\n"
    )

    churn = calls_df["churn_risk_level"].value_counts()
    hi = int(churn.get("High", 0))
    if hi:
        lines.append(
            f"- {hi} call(s) hit the “High” churn-risk word check — I would skim those transcripts first, not treat it as a model score.\n"
        )
    else:
        lines.append("- None of the calls tripped the “High” churn keyword bar in this batch.\n")

    if "call_type" in calls_df.columns and "negative_pct" in calls_df.columns:
        m = calls_df.groupby("call_type")["negative_pct"].mean().round(1)
        if "customer_support" in m.index and "external" in m.index:
            lines.append(
                f"- Support calls average {m['customer_support']:.1f}% negative lines vs "
                f"{m['external']:.1f}% for external — matches the chart story if support looks heavier.\n"
            )

    if "resolution_keywords_matched" in calls_df.columns:
        avg_hits = calls_df["resolution_keywords_matched"].mean()
        lines.append(
            f"- Resolution-style phrases show up about {avg_hits:.1f} times per call on average (simple keyword scan, not NLP “intent”).\n"
        )

    if "avg_transcription_confidence" in calls_df.columns:
        ac = calls_df["avg_transcription_confidence"].mean()
        lines.append(
            f"- Mean ASR confidence per call is about {ac:.2f}; use the per-line column if you need to spot-check a bad stretch.\n"
        )

    lines.append("\nThese lines are auto-summarized from your CSV so you have something human-readable to say in a review; tighten the wording if you present externally.")

    os.makedirs("outputs", exist_ok=True)
    path = "outputs/KEY_INSIGHTS_BRIEF.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"wrote {path}")


def main():
    """Run loader, tasks 1–3, write final CSVs under outputs/."""
    dataset_path = "dataset"

    sentences_df, calls_df = load_transcripts(dataset_path)

    sentences_df, calls_df = add_call_topics(sentences_df, calls_df)
    # Optional: task1_topics_*.csv — same columns also land in final_output_*.csv
    # save_task1(sentences_df, calls_df)

    spk, ct_df = run_sentiment_analysis(sentences_df, calls_df)
    # Optional: task2_sentiment_*.csv / speaker / calltype rollups (rebuild from finals if needed)
    # save_task2(sentences_df, spk, ct_df)

    insights_df = run_insights(sentences_df, calls_df)
    # Optional: task3_insights.csv — merged into final_output_calls.csv below
    # save_task3(insights_df)

    os.makedirs("outputs", exist_ok=True)
    sentences_df.to_csv("outputs/final_output_sentences.csv", index=False)

    # task3 already recomputes agent_talk_ratio_pct; drop loader copy so merge does not add _x/_y
    ins = insights_df.drop(columns=["call_type"], errors="ignore")
    calls_for_merge = calls_df.drop(columns=["agent_talk_ratio_pct"], errors="ignore")
    calls_final = calls_for_merge.merge(ins, on="transcript_id", how="left")
    calls_final.to_csv("outputs/final_output_calls.csv", index=False)
    write_key_insights_brief(calls_final)


if __name__ == "__main__":
    main()
