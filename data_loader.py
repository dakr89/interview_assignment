# Loads transcript JSON into sentence + call dataframes. Expects each file to have top-level "data" array.

import json
import os
import re
import pandas as pd


def clean_text(text: str) -> str:
    """Lowercase utterance text and strip punctuation to spaces for NLP helpers."""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()



CALL_TYPE_RULES = {
    "customer_support": [
        "support case", "case number", "billing", "invoice", "ticket",
        "how can i help", "support team", "refund", "overage",
        "deprovision", "troubleshoot", "issue with", "not working",
        "tech support", "help desk",
    ],
    "external": [
        "renewal", "contract renewal", "account review",
        "customer success", "business review", "qbr", "expansion",
        "upsell", "churn", "executive sponsor", "account manager",
        "proposal", "pricing discussion", "decision maker",
    ],
    "internal": [
        "sprint", "standup", "stand-up", "retrospective", "retro",
        "pull request", "deploy", "incident", "postmortem", "post-mortem",
        "engineering sync", "cross-team", "roadmap", "planning meeting",
        "on-call", "pagerduty", "jira", "confluence",
        "code review", "team sync",
    ],
}


def classify_call_type(full_text: str) -> str:
    """Return call_type from normalized keyword scores; ties or no hits -> unknown.

    Each bucket scores hits / len(bucket) so larger keyword lists don't get a
    structural advantage. Matching uses word boundaries to avoid substring
    false positives (e.g. 'retro' inside 'retroactive').
    """
    text = full_text.lower()
    scores: dict[str, float] = {}
    for call_type, kws in CALL_TYPE_RULES.items():
        hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b", text))
        scores[call_type] = hits / len(kws)

    best = max(scores.values())
    if best == 0:
        return "unknown"
    top = [ct for ct, s in scores.items() if s == best]
    return top[0] if len(top) == 1 else "unknown"


def _load_one(path: str, transcript_id: str) -> pd.DataFrame:
    """Load one transcript json into a sentence dataframe with derived columns."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    df = pd.DataFrame(raw["data"])
    df["transcript_id"] = transcript_id
    df["clean_text"] = df["sentence"].apply(clean_text)
    df["talk_time_sec"] = df["endTime"] - df["time"]

    joined = " ".join(df["sentence"])
    df["call_type"] = classify_call_type(joined)
    return df


def _build_calls_df(sentences_df: pd.DataFrame) -> pd.DataFrame:
    """Roll sentence rows up to one row per transcript_id."""
    rows = []
    for tid, grp in sentences_df.groupby("transcript_id"):
        full_text = " ".join(grp["sentence"])
        total_time = grp["talk_time_sec"].sum()
        agent_time = grp.loc[grp["speaker_id"] == 0, "talk_time_sec"].sum()

        rows.append(
            {
                "transcript_id": tid,
                "call_type": grp["call_type"].iloc[0],
                "num_sentences": len(grp),
                "num_speakers": grp["speaker_name"].nunique(),
                "speakers": ", ".join(grp["speaker_name"].unique()),
                "duration_sec": round(grp["endTime"].max() - grp["time"].min(), 1),
                "agent_talk_ratio_pct": round(agent_time / total_time * 100, 1) if total_time else 0,
                "positive_pct": round((grp["sentimentType"] == "positive").mean() * 100, 1),
                "negative_pct": round((grp["sentimentType"] == "negative").mean() * 100, 1),
                "neutral_pct": round((grp["sentimentType"] == "neutral").mean() * 100, 1),
                "avg_confidence": round(grp["averageConfidence"].mean(), 3),
                "dominant_sentiment": grp["sentimentType"].value_counts().idxmax(),
                "full_text": full_text,
            }
        )
    return pd.DataFrame(rows)


def load_transcripts(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load json file, flat dir of json, or subdirs with transcript.json; return sentences and calls."""
    found: list[tuple[str, str]] = []

    if os.path.isfile(path):
        tid = os.path.splitext(os.path.basename(path))[0]
        found.append((path, tid))
    elif os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            p = os.path.join(path, name)
            if os.path.isfile(p) and p.endswith(".json"):
                found.append((p, os.path.splitext(name)[0]))
            elif os.path.isdir(p):
                tjson = os.path.join(p, "transcript.json")
                if os.path.isfile(tjson):
                    found.append((tjson, name))
    else:
        raise FileNotFoundError(path)

    if not found:
        raise ValueError(f"no json under {path}")

    print(f"loading {len(found)} transcript file(s)...")
    parts = []
    for fpath, tid in found:
        try:
            part = _load_one(fpath, tid)
            parts.append(part)
            print(f"  ok {tid}: {len(part)} sentences ({part['call_type'].iloc[0]})")
        except Exception as ex:
            print(f"  skip {tid}: {ex}")

    if not parts:
        raise ValueError("no transcripts loaded (all files failed or empty?)")

    sentences_df = pd.concat(parts, ignore_index=True)
    calls_df = _build_calls_df(sentences_df)
    print(f"loaded {len(sentences_df)} sentences, {len(calls_df)} calls")
    for ct, n in calls_df["call_type"].value_counts().items():
        print(f"  {ct}: {n}")
    return sentences_df, calls_df
