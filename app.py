"""Streamlit dashboard for the Network Intrusion Detection System.

Run:  streamlit run app.py
"""
import json
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data import CATEGORICAL, CLASSES, FEATURES, load
from src.predict import DESCRIPTION, SEVERITY, load_bundle, predict

ROOT = Path(__file__).parent
COLORS = {"Normal": "#2f9e44", "DoS": "#e03131", "Probe": "#f08c00",
          "R2L": "#7048e8", "U2R": "#c2255c"}

st.set_page_config(page_title="NIDS Dashboard", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_sample():
    p = ROOT / "data" / "sample_traffic.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def get_metrics():
    p = ROOT / "models" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


try:
    bundle = get_bundle()
except FileNotFoundError:
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

st.title("🛡️ Network Intrusion Detection System")
st.caption(f"Model: **{bundle['model_name']}** · Dataset: NSL-KDD · "
           "Classes: Normal, DoS, Probe, R2L, U2R")

tab_live, tab_batch, tab_single, tab_perf = st.tabs(
    ["📡 Traffic monitor (simulated stream)", "📁 Batch analysis",
     "🔍 Single connection", "📊 Model performance"])


# ───────────────────────── Live monitor ─────────────────────────
with tab_live:
    st.write("Replays labelled connection records as a stream and classifies them as they "
             "arrive. Swap the source for a packet-capture/flow exporter (e.g. CICFlowMeter, "
             "Zeek) to monitor real traffic.")
    sample = get_sample()
    if sample is None:
        st.warning("data/sample_traffic.csv missing - run training first.")
    else:
        c1, c2, c3 = st.columns([1, 1, 2])
        rate = c1.slider("Records per tick", 1, 25, 8)
        interval = c2.select_slider("Tick (seconds)", [1, 2, 3, 5], value=2)
        threshold = c3.slider("Alert confidence threshold", 0.50, 0.99, 0.80, 0.01)

        s = st.session_state
        s.setdefault("running", False)
        s.setdefault("log", pd.DataFrame())
        s.setdefault("pos", 0)

        b1, b2, _ = st.columns([1, 1, 6])
        if b1.button("▶ Start" if not s.running else "⏸ Pause", width="stretch"):
            s.running = not s.running
            st.rerun()
        if b2.button("↺ Reset", width="stretch"):
            s.running, s.log, s.pos = False, pd.DataFrame(), 0
            st.rerun()

        @st.fragment(run_every=interval if s.running else None)
        def monitor():
            if st.session_state.running:
                i = st.session_state.pos
                chunk = sample.iloc[i:i + rate]
                if len(chunk) < rate:                      # wrap around
                    chunk = pd.concat([chunk, sample.iloc[:rate - len(chunk)]])
                st.session_state.pos = (i + rate) % len(sample)
                res = predict(chunk.reset_index(drop=True), bundle)
                new = pd.concat([chunk.reset_index(drop=True)[
                    ["protocol_type", "service", "flag", "src_bytes", "dst_bytes", "attack_type"]
                ].rename(columns={"attack_type": "actual"}), res[["prediction", "confidence",
                                                                    "severity"]]], axis=1)
                new.insert(0, "time", time.strftime("%H:%M:%S"))
                st.session_state.log = pd.concat(
                    [st.session_state.log, new], ignore_index=True).tail(1000)

            log = st.session_state.log
            if log.empty:
                st.info("Press **Start** to begin the stream.")
                return
            attacks = log[log["prediction"] != "Normal"]
            alerts = attacks[attacks["confidence"] >= threshold]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Connections analysed", len(log))
            m2.metric("Flagged as attack", len(attacks))
            m3.metric(f"Alerts (conf ≥ {threshold:.0%})", len(alerts))
            m4.metric("Attack share", f"{len(attacks) / len(log):.1%}")

            l, r = st.columns([1, 2])
            counts = log["prediction"].value_counts().reindex(CLASSES, fill_value=0).reset_index()
            counts.columns = ["class", "count"]
            l.plotly_chart(px.pie(counts, names="class", values="count", hole=0.5,
                                  color="class", color_discrete_map=COLORS)
                           .update_layout(margin=dict(t=10, b=10), height=300),
                           width="stretch")
            tl = log.assign(tick=log.index // max(rate, 1))
            tl = tl.groupby(["tick", "prediction"]).size().reset_index(name="n")
            r.plotly_chart(px.area(tl, x="tick", y="n", color="prediction",
                                   color_discrete_map=COLORS)
                           .update_layout(margin=dict(t=10, b=10), height=300,
                                          xaxis_title="time (ticks)", yaxis_title="connections"),
                           width="stretch")
            st.subheader("Latest alerts")
            st.dataframe(alerts.tail(15).iloc[::-1], width="stretch", hide_index=True)

        monitor()


# ───────────────────────── Batch analysis ─────────────────────────
with tab_batch:
    st.write("Upload a CSV with the 41 NSL-KDD feature columns "
             "(a `label`/`attack_type` column is optional and used for scoring).")
    up = st.file_uploader("CSV file", type="csv")
    use_demo = st.checkbox("Use demo file (stratified KDDTest+ sample)", value=up is None)
    df = pd.read_csv(up) if up else (get_sample() if use_demo else None)
    if df is not None:
        try:
            res = predict(df, bundle)
        except ValueError as e:
            st.error(str(e))
        else:
            out = pd.concat([df.reset_index(drop=True), res.reset_index(drop=True)], axis=1)
            a, b, c = st.columns(3)
            a.metric("Records", len(out))
            b.metric("Attacks detected", int(res["is_attack"].sum()))
            c.metric("Avg. confidence", f"{res['confidence'].mean():.1%}")
            counts = res["prediction"].value_counts().reindex(CLASSES, fill_value=0)
            st.plotly_chart(px.bar(counts, color=counts.index, color_discrete_map=COLORS,
                                   labels={"value": "connections", "index": "class"})
                            .update_layout(showlegend=False, height=320),
                            width="stretch")
            if "attack_type" in df.columns:
                acc = (out["prediction"] == out["attack_type"]).mean()
                st.success(f"Accuracy against provided labels: **{acc:.1%}**")
                st.dataframe(pd.crosstab(out["attack_type"], out["prediction"]),
                             width="stretch")
            show = ["prediction", "confidence", "severity", "protocol_type", "service",
                    "flag", "src_bytes", "dst_bytes"]
            st.dataframe(out[show].sort_values("confidence", ascending=False),
                         width="stretch", hide_index=True)
            st.download_button("⬇ Download predictions", out.to_csv(index=False),
                               "predictions.csv", "text/csv")


# ───────────────────────── Single connection ─────────────────────────
with tab_single:
    sample = get_sample()
    st.write("Pick a connection from the demo set (or edit the key fields) and classify it.")
    if sample is not None:
        idx = st.number_input("Demo record #", 0, len(sample) - 1, 0)
        row = sample.iloc[[int(idx)]].reset_index(drop=True)
        c1, c2, c3, c4 = st.columns(4)
        row.loc[0, "protocol_type"] = c1.selectbox(
            "protocol", ["tcp", "udp", "icmp"], ["tcp", "udp", "icmp"].index(row.loc[0, "protocol_type"]))
        row.loc[0, "src_bytes"] = c2.number_input("src_bytes", 0, value=int(row.loc[0, "src_bytes"]))
        row.loc[0, "dst_bytes"] = c3.number_input("dst_bytes", 0, value=int(row.loc[0, "dst_bytes"]))
        row.loc[0, "count"] = c4.number_input("count (conns to same host, 2s)", 0,
                                              value=int(row.loc[0, "count"]))
        res = predict(row, bundle).iloc[0]
        pred = res["prediction"]
        st.markdown(f"### Prediction: :{'green' if pred == 'Normal' else 'red'}[{pred}]  "
                    f"({res['confidence']:.1%} confidence · severity: {res['severity']})")
        st.caption(DESCRIPTION[pred])
        if "attack_type" in row:
            st.caption(f"Ground truth: **{row.loc[0, 'attack_type']}** ({row.loc[0, 'label']})")
        probs = pd.Series({c: res[f"p_{c}"] for c in CLASSES})
        st.plotly_chart(px.bar(probs, color=probs.index, color_discrete_map=COLORS,
                               labels={"value": "probability", "index": ""})
                        .update_layout(showlegend=False, height=280, yaxis_range=[0, 1]),
                        width="stretch")


# ───────────────────────── Performance ─────────────────────────
with tab_perf:
    m = get_metrics()
    if not m:
        st.info("Run training to generate metrics.")
    else:
        st.warning("**Read this when quoting accuracy:** the *validation* split is a random "
                   "80/20 split of KDDTrain+ and is optimistic. *KDDTest+* is the official test "
                   "set, contains attacks not seen in training, and is the honest number.")
        rows = []
        for split, label in [("validation", "Random hold-out (KDDTrain+)"), ("kddtest", "KDDTest+")]:
            for r in m[split]:
                rows.append({"split": label, "model": r["model"], "accuracy": r["accuracy"],
                             "macro F1": r["macro_f1"], "detection rate": r["detection_rate"],
                             "false-alarm rate": r["false_alarm_rate"]})
        st.dataframe(pd.DataFrame(rows).style.format(
            {c: "{:.3f}" for c in ["accuracy", "macro F1", "detection rate", "false-alarm rate"]}),
            width="stretch", hide_index=True)
        best = next(r for r in m["kddtest"] if r["model"] == m["best_model"])
        pc = pd.DataFrame(best["per_class"]).T.reset_index().rename(columns={"index": "class"})
        st.subheader(f"Per-class results on KDDTest+ - {m['best_model']}")
        st.plotly_chart(px.bar(pc.melt("class", var_name="metric"), x="class", y="value",
                               color="metric", barmode="group").update_layout(height=340),
                        width="stretch")
        c1, c2 = st.columns(2)
        for col, f, cap in [(c1, "confusion_matrix.png", "Confusion matrix"),
                            (c2, "feature_importance.png", "Feature importance")]:
            p = ROOT / "models" / f
            if p.exists():
                col.image(str(p), caption=cap)
