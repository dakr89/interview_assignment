import os

import numpy as np
import pandas as pd

from data_loader import load_transcripts

DATASET_PATH = "dataset"
OUTPUT_PATH = "outputs/task3_insights.csv"

CHURN_KEYWORDS = (
    "cancel",
    "switch",
    "not happy",
    "frustrated",
    "poor experience",
    "unsubscribe",
    "alternative",
    "competitor",
    "leaving",
    "terminate",
    "disappointed",
    "switching",
)

RESOLUTION_KEYWORDS = (
    "submit",
    "adjustment",
    "follow-up",
    "email",
    "send",
    "business days",
    "resolved",
    "reference number",
    "ticket",
    "i'll send",
    "credit",
)

LOW_CONF_THRESHOLD = 0.80
AGENT_SPEAKER_ID = 0

_QUARTER_KEYS = ("Q1_opening", "Q2_early_mid", "Q3_late_mid", "Q4_close")
_CLOSE_NOTE = {"positive": "Last part of call leans positive", "negative": "Last part of call leans negative"}


def _mode_sentiment(chunk: np.ndarray) -> str:
    if chunk.size == 0:
        return "neutral"
    uniq, counts = np.unique(chunk, return_counts=True)
    return str(uniq[int(np.argmax(counts))])


def _keyword_hits(blob: str, words: tuple[str, ...]) -> list[str]:
    return [w for w in words if w in blob]


def _empty_insights() -> dict:
    qn = {k: "neutral" for k in _QUARTER_KEYS}
    return {
        "agent_talk_ratio_pct": 0.0,
        "agent_talk_flag": "No lines to judge talk split",
        **qn,
        "arc_summary": "neutral -> neutral -> neutral -> neutral",
        "arc_flag": "Ended roughly neutral",
        "resolution_keywords_matched": 0,
        "resolution_flag": "Little sign of wrap-up language",
        "resolution_keywords": "",
        "churn_risk_level": "Low",
        "churn_keywords_matched": "none",
        "avg_transcription_confidence": 0.0,
        "low_confidence_sentences": 0,
        "low_confidence_pct": 0.0,
        "transcription_flag": "No transcript lines loaded",
    }


def per_call_insights(lines: pd.DataFrame) -> dict:
    if lines.empty:
        return _empty_insights()

    sec = lines["talk_time_sec"].to_numpy(dtype=np.float64, copy=False)
    sid = lines["speaker_id"].to_numpy(copy=False)
    total_talk = float(sec.sum())
    agent_talk = float(sec[sid == AGENT_SPEAKER_ID].sum())
    agent_pct = round(agent_talk / total_talk * 100, 1) if total_talk else 0.0
    talk_note = (
        "Agent and customer talk time look roughly balanced"
        if 40 <= agent_pct <= 60
        else "Talk time is lopsided (agent too much or too little)"
    )

    st = lines["sentimentType"].astype(str).to_numpy()
    n = st.size
    q = max(n // 4, 1)
    q1, q2, q3, q4 = st[:q], st[q : 2 * q], st[2 * q : 3 * q], st[3 * q :]
    qdom = dict(
        zip(
            _QUARTER_KEYS,
            (_mode_sentiment(q1), _mode_sentiment(q2), _mode_sentiment(q3), _mode_sentiment(q4)),
        )
    )
    arc_summary = " -> ".join(qdom.values())
    close = qdom["Q4_close"]
    close_note = _CLOSE_NOTE.get(close, "Ended roughly neutral")

    blob = " ".join(lines["sentence"].astype(str)).lower()
    res_hits = _keyword_hits(blob, RESOLUTION_KEYWORDS)
    churn_hits = _keyword_hits(blob, CHURN_KEYWORDS)
    n_res, n_churn = len(res_hits), len(churn_hits)

    if n_res >= 3:
        res_note = "Sounds like they talked about closing things out"
    elif n_res:
        res_note = "Some closing / ticket / follow-up language"
    else:
        res_note = "Not much language about resolving or closing"

    if n_churn >= 2:
        churn_level = "High"
    elif n_churn:
        churn_level = "Medium"
    else:
        churn_level = "Low"

    conf = lines["averageConfidence"].to_numpy(dtype=np.float64, copy=False)
    avg_conf = round(float(conf.mean()), 3)
    low_n = int((conf < LOW_CONF_THRESHOLD).sum())
    low_pct = round(100.0 * low_n / n, 1)
    asr_note = (
        "Transcription confidence looks solid overall"
        if avg_conf >= 0.85
        else "A few lines have weak confidence — worth a quick listen"
    )

    return {
        "agent_talk_ratio_pct": agent_pct,
        "agent_talk_flag": talk_note,
        "Q1_opening": qdom["Q1_opening"],
        "Q2_early_mid": qdom["Q2_early_mid"],
        "Q3_late_mid": qdom["Q3_late_mid"],
        "Q4_close": qdom["Q4_close"],
        "arc_summary": arc_summary,
        "arc_flag": close_note,
        "resolution_keywords_matched": n_res,
        "resolution_flag": res_note,
        "resolution_keywords": ", ".join(res_hits),
        "churn_risk_level": churn_level,
        "churn_keywords_matched": ", ".join(churn_hits) if churn_hits else "none",
        "avg_transcription_confidence": avg_conf,
        "low_confidence_sentences": low_n,
        "low_confidence_pct": low_pct,
        "transcription_flag": asr_note,
    }


def run_insights(sentences_df: pd.DataFrame, calls_df: pd.DataFrame) -> pd.DataFrame:
    print("task3:", len(calls_df), "calls")
    by_id = {tid: g for tid, g in sentences_df.groupby("transcript_id", sort=False)}
    empty = sentences_df.iloc[:0]

    rows = []
    for call in calls_df.itertuples(index=False):
        tid = call.transcript_id
        lines = by_id.get(tid, empty)
        r = {"transcript_id": tid, "call_type": call.call_type}
        r.update(per_call_insights(lines))
        rows.append(r)

    out = pd.DataFrame(rows)
    print(
        "  done:",
        f"high_churn={int((out['churn_risk_level'] == 'High').sum())}",
        f"avg_agent_talk%={out['agent_talk_ratio_pct'].mean():.1f}",
        f"avg_res_hits={out['resolution_keywords_matched'].mean():.1f}",
        f"avg_asr_conf={out['avg_transcription_confidence'].mean():.3f}",
    )
    return out


def save_output(results_df: pd.DataFrame) -> None:
    os.makedirs("outputs", exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)
    print(f"task3: wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    s, c = load_transcripts(DATASET_PATH)
    r = run_insights(s, c)
    save_output(r)
