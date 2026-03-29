"""
Lyra DataHack 2026 — Streamlit Dashboard
Interactive exploration of data, models, and predictions.

Usage:
    streamlit run dashboard.py
"""

import os
import json
import ast
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
SUBMISSION_DIR = os.path.join(BASE, "submission")
ARTIFACTS_DIR = os.path.join(BASE, "artifacts")

st.set_page_config(
    page_title="Lyra DataHack 2026",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme + CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding: 1rem 2rem 2rem 2rem; max-width: 1400px; }
    h1 { font-weight: 700 !important; }
    h2, h3 { font-weight: 600 !important; }

    .kpi-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
    .kpi {
        flex: 1; padding: 1.4rem 1.2rem; border-radius: 14px;
        text-align: center; color: #fff;
    }
    .kpi-purple  { background: linear-gradient(135deg, #7c3aed, #a78bfa); }
    .kpi-green   { background: linear-gradient(135deg, #059669, #34d399); }
    .kpi-orange  { background: linear-gradient(135deg, #d97706, #fbbf24); }
    .kpi-blue    { background: linear-gradient(135deg, #2563eb, #60a5fa); }
    .kpi-rose    { background: linear-gradient(135deg, #e11d48, #fb7185); }
    .kpi-teal    { background: linear-gradient(135deg, #0d9488, #5eead4); }
    .kpi h4 { margin: 0 0 .2rem 0; font-size: .78rem; opacity: .85; font-weight: 500; letter-spacing: .03em; }
    .kpi h2 { margin: 0; font-size: 1.75rem; font-weight: 700; }
    .kpi p  { margin: .25rem 0 0 0; font-size: .72rem; opacity: .7; }

    .section-header {
        font-size: 1.1rem; font-weight: 600; margin: 1.5rem 0 .75rem 0;
        padding-bottom: .4rem; border-bottom: 2px solid #e5e7eb;
    }
    .approach-box {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px;
        padding: 1.2rem 1.5rem; margin-top: 1rem;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    div[data-testid="stSidebar"] * { color: #e0e7ff !important; }
    div[data-testid="stSidebar"] label { color: #c7d2fe !important; }
    .stRadio > div { gap: 0.15rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    tracks = pd.read_csv(os.path.join(DATA_DIR, "tracks.csv"))
    users_train = pd.read_csv(os.path.join(DATA_DIR, "users_train.csv"))
    users_holdout = pd.read_csv(os.path.join(DATA_DIR, "users_holdout.csv"))
    sessions_holdout = pd.read_csv(os.path.join(DATA_DIR, "streaming_sessions_holdout.csv"))
    sessions_train_meta = pd.read_csv(
        os.path.join(DATA_DIR, "streaming_sessions_train.csv"),
        usecols=["session_id", "user_id", "session_length"],
    )
    return tracks, users_train, users_holdout, sessions_holdout, sessions_train_meta


@st.cache_data
def load_submissions():
    s1 = pd.read_csv(os.path.join(SUBMISSION_DIR, "streaming_sessions_submission.csv"))
    s2 = pd.read_csv(os.path.join(SUBMISSION_DIR, "users_submission.csv"))
    return s1, s2


@st.cache_data
def load_artifacts():
    rp = os.path.join(ARTIFACTS_DIR, "results.json")
    cp = os.path.join(ARTIFACTS_DIR, "holdout_clv_predictions.csv")
    results = json.load(open(rp)) if os.path.exists(rp) else None
    holdout_clv = pd.read_csv(cp) if os.path.exists(cp) else None
    return results, holdout_clv


tracks, users_train, users_holdout, sessions_holdout, sessions_train_meta = load_data()
s1_sub, s2_sub = load_submissions()
results, holdout_clv = load_artifacts()

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🎵  Lyra Analytics")
st.sidebar.markdown("DataHack 2026")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Page",
    ["Overview", "Track Explorer", "User Analytics",
     "Task 1 — Skip Prediction", "Task 2 — Promotions"],
)
st.sidebar.markdown("---")
st.sidebar.markdown("##### Data snapshot")
st.sidebar.caption(f"🎶  {len(tracks):,} tracks")
st.sidebar.caption(f"👥  {len(users_train) + len(users_holdout):,} users")
st.sidebar.caption(f"📊  {len(sessions_train_meta):,} training sessions")
st.sidebar.caption(f"🧪  {len(sessions_holdout)} holdout sessions")


# ═════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("# 🎵 Lyra DataHack 2026")
    st.caption("Skip prediction & promotion allocation for a music streaming platform")

    if results:
        st.markdown(f"""
        <div class="kpi-row">
            <div class="kpi kpi-green">
                <h4>TASK 1 ACCURACY</h4>
                <h2>{results['task1_cv_accuracy']:.1%}</h2>
                <p>Stacked CV (5-fold)</p>
            </div>
            <div class="kpi kpi-purple">
                <h4>SKIPS PREDICTED</h4>
                <h2>{results['task1_n_skips']} / {results['task1_n_total']}</h2>
                <p>{results['task1_n_skips']/results['task1_n_total']:.1%} skip rate</p>
            </div>
            <div class="kpi kpi-orange">
                <h4>TASK 2 R²</h4>
                <h2>{results['task2_cv_r2']:.3f}</h2>
                <p>Stacked CV (5-fold)</p>
            </div>
            <div class="kpi kpi-blue">
                <h4>TASK 2 MAE</h4>
                <h2>${results['task2_cv_mae']:.0f}</h2>
                <p>Mean absolute error</p>
            </div>
            <div class="kpi kpi-rose">
                <h4>USERS PROMOTED</h4>
                <h2>{results['task2_n_selected']}</h2>
                <p>of 500 at-risk users</p>
            </div>
            <div class="kpi kpi-teal">
                <h4>PIPELINE TIME</h4>
                <h2>{results['elapsed_seconds']:.0f}s</h2>
                <p>End-to-end</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Task 1 Feature Importance</div>', unsafe_allow_html=True)
            t1f = sorted(results["task1_features"].items(), key=lambda x: -x[1])[:12]
            fig = go.Figure(go.Bar(
                x=[v for _, v in t1f], y=[k for k, _ in t1f],
                orientation="h",
                marker=dict(color=[v for _, v in t1f], colorscale="Viridis"),
            ))
            fig.update_layout(
                height=380, yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=10, b=30),
                xaxis_title="Importance",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown('<div class="section-header">Task 2 Feature Importance</div>', unsafe_allow_html=True)
            t2f = sorted(results["task2_features"].items(), key=lambda x: -x[1])[:12]
            fig = go.Figure(go.Bar(
                x=[v for _, v in t2f], y=[k for k, _ in t2f],
                orientation="h",
                marker=dict(color=[v for _, v in t2f], colorscale="Magma"),
            ))
            fig.update_layout(
                height=380, yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=10, b=30),
                xaxis_title="Importance",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        <div class="approach-box">
        <b>Architecture:</b> 4-model stacked ensemble (XGBoost + LightGBM + Random Forest + Gradient Boosting)
        with a meta-learner (Logistic Regression for classification, Ridge for regression).
        Cross-task data sharing: both user tables and per-user track audio preferences feed into both tasks.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("Run `python main.py` first to generate model artifacts.")


# ═════════════════════════════════════════════════════════════════════════════
# TRACK EXPLORER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Track Explorer":
    st.markdown("# 🎶 Track Explorer")
    st.caption("Explore audio features and skip patterns across 1M+ tracks")

    audio_cols = ["valence", "acousticness", "danceability", "energy",
                  "speechiness", "instrumentalness", "liveness", "loudness", "tempo"]

    tab1, tab2, tab3 = st.tabs(["Audio Feature Map", "Skip Analysis", "Year Trends"])

    with tab1:
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            feat_x = st.selectbox("X axis", audio_cols, index=0)
        with c2:
            feat_y = st.selectbox("Y axis", audio_cols, index=3)
        with c3:
            color_by = st.selectbox("Color by", ["avg_skip_pct", "popularity", "year", "explicit"])

        sample = tracks.dropna(subset=[feat_x, feat_y]).sample(min(8000, len(tracks)), random_state=42)
        fig = px.scatter(
            sample, x=feat_x, y=feat_y, color=color_by,
            color_continuous_scale="RdYlGn_r" if color_by == "avg_skip_pct" else "Viridis",
            opacity=0.4, hover_data=["track_name", "artist_name"],
        )
        fig.update_layout(height=550, margin=dict(t=20, b=40), template="plotly_white")
        fig.update_traces(marker_size=4)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">Audio Feature Distributions</div>', unsafe_allow_html=True)
        selected_feats = st.multiselect("Compare features", audio_cols, default=["valence", "energy", "danceability"])
        if selected_feats:
            fig = go.Figure()
            colors = px.colors.qualitative.Set2
            for i, f in enumerate(selected_feats):
                fig.add_trace(go.Violin(
                    y=tracks[f].dropna().sample(min(10000, len(tracks)), random_state=42),
                    name=f, fillcolor=colors[i % len(colors)], opacity=0.7,
                    line_color=colors[i % len(colors)],
                ))
            fig.update_layout(height=400, margin=dict(t=20, b=40), template="plotly_white", showlegend=True)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown('<div class="section-header">What makes songs get skipped?</div>', unsafe_allow_html=True)

        valid_tracks = tracks[tracks["avg_skip_pct"].notna()].copy()
        valid_tracks["skip_bucket"] = pd.cut(valid_tracks["avg_skip_pct"], bins=5,
                                             labels=["Very Low", "Low", "Medium", "High", "Very High"])

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(valid_tracks, x="avg_skip_pct", nbins=60,
                               color_discrete_sequence=["#7c3aed"],
                               title="Distribution of Track Skip Rates")
            fig.update_layout(height=350, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            corr_data = []
            for f in audio_cols:
                r = valid_tracks[[f, "avg_skip_pct"]].dropna().corr().iloc[0, 1]
                corr_data.append({"Feature": f, "Correlation": r})
            corr_df = pd.DataFrame(corr_data).sort_values("Correlation")

            fig = go.Figure(go.Bar(
                x=corr_df["Correlation"], y=corr_df["Feature"],
                orientation="h",
                marker_color=[("#ef4444" if v < 0 else "#22c55e") for v in corr_df["Correlation"]],
            ))
            fig.update_layout(height=350, title="Correlation with Skip Rate",
                              template="plotly_white", margin=dict(t=40, b=40, l=10))
            st.plotly_chart(fig, use_container_width=True)

        compare_feat = st.selectbox("Compare audio feature across skip buckets", audio_cols, index=2)
        fig = px.box(valid_tracks, x="skip_bucket", y=compare_feat, color="skip_bucket",
                     color_discrete_sequence=px.colors.sequential.RdPu,
                     title=f"{compare_feat.title()} by Skip Rate Bucket")
        fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        year_stats = tracks.groupby("year").agg(
            count=("track_id", "count"),
            avg_skip=("avg_skip_pct", "mean"),
            avg_pop=("popularity", "mean"),
            avg_energy=("energy", "mean"),
            avg_valence=("valence", "mean"),
        ).reset_index()
        year_stats = year_stats[year_stats["year"] >= 1960]

        metric_choice = st.selectbox("Metric to plot alongside track count",
                                     ["avg_skip", "avg_pop", "avg_energy", "avg_valence"])

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=year_stats["year"], y=year_stats["count"],
                             name="Track Count", opacity=0.3, marker_color="#a78bfa"), secondary_y=False)
        fig.add_trace(go.Scatter(x=year_stats["year"], y=year_stats[metric_choice],
                                 name=metric_choice.replace("_", " ").title(),
                                 line=dict(color="#ef4444", width=3)),
                      secondary_y=True)
        fig.update_layout(height=420, template="plotly_white",
                          title="Track Trends by Year", margin=dict(t=40, b=40))
        fig.update_yaxes(title_text="Count", secondary_y=False)
        fig.update_yaxes(title_text=metric_choice.replace("_", " ").title(), secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# USER ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "User Analytics":
    st.markdown("# 👥 User Analytics")
    st.caption("Explore user behavior, demographics, and CLV patterns")

    tab1, tab2, tab3 = st.tabs(["CLV Analysis", "Demographics", "Behavior"])

    with tab1:
        st.markdown('<div class="section-header">Future CLV Distribution</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(
                users_train, x="future_clv", nbins=60, color="subscriber_type",
                color_discrete_map={"premium": "#7c3aed", "base": "#34d399"},
                barmode="overlay", opacity=0.7,
                title="CLV by Subscriber Type",
            )
            fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.box(
                users_train, x="subscriber_type", y="future_clv", color="subscriber_type",
                color_discrete_map={"premium": "#7c3aed", "base": "#34d399"},
                title="CLV Box Plot",
            )
            fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">CLV Drivers</div>', unsafe_allow_html=True)
        driver_x = st.selectbox("X axis", ["play_count", "total_profit", "avg_skip_pct",
                                            "unique_song_count", "liked_song_count", "age"], index=0)

        fig = px.scatter(
            users_train, x=driver_x, y="future_clv", color="subscriber_type",
            color_discrete_map={"premium": "#7c3aed", "base": "#34d399"},
            opacity=0.5, hover_data=["user_id", "country"],
            trendline="lowess",
            title=f"{driver_x.replace('_', ' ').title()} vs Future CLV",
        )
        fig.update_layout(height=450, template="plotly_white", margin=dict(t=40, b=40))
        st.plotly_chart(fig, use_container_width=True)

        # Correlation heatmap
        st.markdown('<div class="section-header">Feature Correlations</div>', unsafe_allow_html=True)
        num_cols = ["future_clv", "total_profit", "play_count", "avg_skip_pct",
                    "unique_song_count", "liked_song_count", "age"]
        corr = users_train[num_cols].corr()
        fig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, aspect="equal",
        )
        fig.update_layout(height=500, margin=dict(t=20, b=20), template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(users_train, x="age", nbins=30,
                               color="subscriber_type",
                               color_discrete_map={"premium": "#7c3aed", "base": "#34d399"},
                               barmode="overlay", opacity=0.7, title="Age Distribution")
            fig.update_layout(height=380, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            gender_dist = users_train["gender"].value_counts().reset_index()
            gender_dist.columns = ["Gender", "Count"]
            fig = px.pie(gender_dist, names="Gender", values="Count",
                         color_discrete_sequence=["#7c3aed", "#34d399", "#fbbf24"],
                         title="Gender Distribution", hole=0.4)
            fig.update_layout(height=380, margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        country_clv = users_train.groupby("country").agg(
            avg_clv=("future_clv", "mean"),
            count=("user_id", "count"),
        ).reset_index()
        country_clv = country_clv[country_clv["count"] >= 10].sort_values("avg_clv", ascending=False).head(20)

        fig = px.bar(country_clv, x="country", y="avg_clv", color="count",
                     color_continuous_scale="Viridis",
                     title="Average CLV by Country (min 10 users)", text="count")
        fig.update_layout(height=420, template="plotly_white", margin=dict(t=40, b=40))
        fig.update_traces(textposition="outside", textfont_size=10)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                users_train, x="play_count", y="unique_song_count",
                color="avg_skip_pct", color_continuous_scale="RdYlGn_r",
                opacity=0.5, title="Play Count vs Unique Songs",
                hover_data=["user_id"],
            )
            fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            users_train_copy = users_train.copy()
            users_train_copy["diversity"] = users_train_copy["unique_song_count"] / users_train_copy["play_count"].clip(lower=1)
            fig = px.scatter(
                users_train_copy, x="diversity", y="future_clv",
                color="subscriber_type",
                color_discrete_map={"premium": "#7c3aed", "base": "#34d399"},
                opacity=0.5, title="Song Diversity vs CLV",
            )
            fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        session_stats = sessions_train_meta.groupby("user_id").agg(
            n_sessions=("session_id", "count"),
            avg_sess_len=("session_length", "mean"),
        ).reset_index()
        user_with_sessions = users_train.merge(session_stats, on="user_id", how="left")

        fig = px.scatter(
            user_with_sessions.dropna(subset=["n_sessions"]),
            x="n_sessions", y="future_clv",
            color="avg_skip_pct", color_continuous_scale="RdYlGn_r",
            opacity=0.5, title="Number of Sessions vs CLV",
            hover_data=["user_id", "subscriber_type"],
        )
        fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40))
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 1
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Task 1 — Skip Prediction":
    st.markdown("# 🎯 Task 1: Skip Prediction")
    st.caption("Predict whether the last song in each holdout session will be skipped")

    if results:
        acc = results["task1_cv_accuracy"]
        ns = results["task1_n_skips"]
        nt = results["task1_n_total"]
        st.markdown(f"""
        <div class="kpi-row">
            <div class="kpi kpi-green">
                <h4>STACKED CV ACCURACY</h4>
                <h2>{acc:.2%}</h2>
                <p>5-fold out-of-fold</p>
            </div>
            <div class="kpi kpi-purple">
                <h4>PREDICTED SKIPS</h4>
                <h2>{ns}</h2>
                <p>{ns/nt:.1%} of sessions</p>
            </div>
            <div class="kpi kpi-blue">
                <h4>PREDICTED PLAYS</h4>
                <h2>{nt - ns}</h2>
                <p>{(nt-ns)/nt:.1%} of sessions</p>
            </div>
            <div class="kpi kpi-teal">
                <h4>FEATURES USED</h4>
                <h2>{len(results['task1_features'])}</h2>
                <p>Engineered features</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Predictions", "Feature Analysis", "Methodology"])

    with tab1:
        c1, c2 = st.columns([1, 1])
        with c1:
            skip_counts = s1_sub["predicted_skip_label(0/1)"].value_counts().reset_index()
            skip_counts.columns = ["Label", "Count"]
            skip_counts["Label"] = skip_counts["Label"].map({0: "Play (0)", 1: "Skip (1)"})
            fig = px.pie(skip_counts, names="Label", values="Count",
                         color="Label",
                         color_discrete_map={"Play (0)": "#34d399", "Skip (1)": "#f87171"},
                         hole=0.5, title="Prediction Distribution")
            fig.update_layout(height=400, margin=dict(t=40, b=40))
            fig.update_traces(textinfo="value+percent", textfont_size=14)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            merged = s1_sub.merge(sessions_holdout[["session_id", "session_length"]], on="session_id", how="left")
            fig = px.histogram(
                merged, x="session_length", color="predicted_skip_label(0/1)",
                barmode="overlay", opacity=0.7, nbins=30,
                color_discrete_map={0: "#34d399", 1: "#f87171"},
                title="Session Length by Prediction",
                labels={"predicted_skip_label(0/1)": "Prediction"},
            )
            fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">Submission Table</div>', unsafe_allow_html=True)
        st.dataframe(
            s1_sub.style.applymap(
                lambda v: "background-color: #fecaca" if v == 1 else "background-color: #d1fae5",
                subset=["predicted_skip_label(0/1)"]
            ),
            use_container_width=True, height=350,
        )

    with tab2:
        if results:
            t1_feats = results["task1_features"]
            top20 = sorted(t1_feats.items(), key=lambda x: -x[1])[:20]

            fig = go.Figure(go.Bar(
                x=[v for _, v in top20], y=[k for k, _ in top20],
                orientation="h",
                marker=dict(
                    color=[v for _, v in top20],
                    colorscale="Viridis",
                    colorbar=dict(title="Importance"),
                ),
            ))
            fig.update_layout(
                height=550, yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=30, b=30),
                title="Top 20 Feature Importances (XGBoost)",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Feature category breakdown
            categories = {
                "Skip History": ["skip_rate_session", "skip_rate_last_3", "skip_rate_last_5",
                                 "skip_rate_last_10", "skip_streak_end", "play_streak_end",
                                 "last_skip", "second_last_skip", "third_last_skip",
                                 "skip_acceleration", "skip_variance", "skip_entropy",
                                 "weighted_skip_rate", "n_skips_session"],
                "Track Features": ["last_track_skip_rate", "last_track_play_count",
                                   "last_track_is_rare"] + [f"last_{a}" for a in
                                   ["valence", "energy", "danceability", "popularity", "tempo", "loudness"]],
                "Contrast": ["skip_rate_contrast"] + [f"contrast_{a}" for a in
                             ["valence", "energy", "danceability", "tempo", "loudness", "popularity"]],
                "User Profile": ["avg_skip_pct", "is_premium", "age", "play_count",
                                 "liked_song_count"],
                "Interactions": ["skip_rate_x_track_skip", "momentum_x_track_skip"],
            }
            cat_totals = []
            for cat, feats in categories.items():
                total = sum(t1_feats.get(f, 0) for f in feats)
                cat_totals.append({"Category": cat, "Total Importance": total})

            cat_df = pd.DataFrame(cat_totals).sort_values("Total Importance", ascending=False)
            fig = px.bar(cat_df, x="Category", y="Total Importance",
                         color="Total Importance", color_continuous_scale="Viridis",
                         title="Feature Importance by Category")
            fig.update_layout(height=350, template="plotly_white", margin=dict(t=40, b=40),
                              coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("""
        <div class="approach-box">
        <h4>Stacked Generalization Pipeline</h4>

        <b>Base Learners (Level 0):</b>
        <table style="width:100%; margin: .5rem 0;">
            <tr><td>XGBoost</td><td>600 trees, depth 6, lr 0.05, regularized</td></tr>
            <tr><td>LightGBM</td><td>600 trees, depth 6, lr 0.05, regularized</td></tr>
            <tr><td>Random Forest</td><td>400 trees, depth 18, sqrt features</td></tr>
            <tr><td>Gradient Boosting</td><td>400 trees, depth 5, lr 0.05</td></tr>
        </table>

        <b>Meta-Learner (Level 1):</b> Logistic Regression on out-of-fold probabilities<br><br>

        <b>Feature Engineering (82 features):</b>
        <ul style="margin-top: .3rem;">
            <li><b>Skip history:</b> Session-level skip rate, recent momentum (last 3/5/10), exponentially weighted rate, streaks, acceleration, entropy</li>
            <li><b>Track audio:</b> Last track features + context averages for all 14 audio dimensions</li>
            <li><b>Contrast:</b> Difference between last track and session context on key audio features</li>
            <li><b>User preferences:</b> Per-user average audio preferences from all training sessions, plus preference-contrast with last track</li>
            <li><b>User profile:</b> Demographics, skip behavior, subscriber type from combined user tables</li>
            <li><b>Interactions:</b> session_skip_rate × track_skip_rate, momentum × track_skip</li>
        </ul>

        <b>Cross-task data:</b> User features from both users_train and users_holdout (Task 2 data) are used.
        </div>
        """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TASK 2
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Task 2 — Promotions":
    st.markdown("# 💰 Task 2: Promotion Allocation")
    st.caption("Select 125 of 500 at-risk users to maximize total retained CLV")

    if results:
        st.markdown(f"""
        <div class="kpi-row">
            <div class="kpi kpi-orange">
                <h4>STACKED CV R²</h4>
                <h2>{results['task2_cv_r2']:.3f}</h2>
                <p>5-fold out-of-fold</p>
            </div>
            <div class="kpi kpi-blue">
                <h4>STACKED CV MAE</h4>
                <h2>${results['task2_cv_mae']:.0f}</h2>
                <p>Mean absolute error</p>
            </div>
            <div class="kpi kpi-green">
                <h4>USERS SELECTED</h4>
                <h2>{results['task2_n_selected']} / 500</h2>
                <p>Top predicted CLV</p>
            </div>
            <div class="kpi kpi-purple">
                <h4>FEATURES USED</h4>
                <h2>{len(results['task2_features'])}</h2>
                <p>Engineered features</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    merged_sub = s2_sub.merge(users_holdout, on="user_id", how="left")
    if holdout_clv is not None:
        merged_sub = merged_sub.merge(holdout_clv, on="user_id", how="left")

    merged_sub["Status"] = merged_sub["selected(0/1)"].map({0: "Not Selected", 1: "Selected"})
    selected = merged_sub[merged_sub["selected(0/1)"] == 1]
    not_selected = merged_sub[merged_sub["selected(0/1)"] == 0]

    tab1, tab2, tab3, tab4 = st.tabs(["Selection Overview", "Deep Dive", "Feature Analysis", "Methodology"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            if "predicted_clv" in merged_sub.columns:
                fig = px.histogram(
                    merged_sub, x="predicted_clv", color="Status",
                    barmode="overlay", opacity=0.7, nbins=35,
                    color_discrete_map={"Selected": "#34d399", "Not Selected": "#94a3b8"},
                    title="Predicted CLV: Selected vs Not Selected",
                )
                fig.add_vline(
                    x=selected["predicted_clv"].min(),
                    line_dash="dash", line_color="#ef4444",
                    annotation_text="Selection threshold",
                )
                fig.update_layout(height=420, template="plotly_white", margin=dict(t=40, b=40))
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.scatter(
                merged_sub, x="total_profit", y="predicted_clv" if "predicted_clv" in merged_sub.columns else "total_profit",
                color="Status",
                color_discrete_map={"Selected": "#34d399", "Not Selected": "#94a3b8"},
                opacity=0.6, size="play_count", size_max=15,
                hover_data=["user_id", "subscriber_type", "age", "country"],
                title="Past Profit vs Predicted CLV",
            )
            fig.update_layout(height=420, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        # Summary stats side by side
        c3, c4 = st.columns(2)
        with c3:
            sub_dist = selected["subscriber_type"].value_counts().reset_index()
            sub_dist.columns = ["Type", "Count"]
            fig = px.pie(sub_dist, names="Type", values="Count",
                         color_discrete_sequence=["#34d399", "#7c3aed"],
                         title="Selected: Subscriber Type", hole=0.45)
            fig.update_layout(height=350, margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with c4:
            if "predicted_clv" in selected.columns:
                summary = pd.DataFrame({
                    "Metric": ["Mean CLV", "Median CLV", "Min CLV", "Max CLV", "Total CLV"],
                    "Selected": [
                        f"${selected['predicted_clv'].mean():.0f}",
                        f"${selected['predicted_clv'].median():.0f}",
                        f"${selected['predicted_clv'].min():.0f}",
                        f"${selected['predicted_clv'].max():.0f}",
                        f"${selected['predicted_clv'].sum():.0f}",
                    ],
                    "Not Selected": [
                        f"${not_selected['predicted_clv'].mean():.0f}",
                        f"${not_selected['predicted_clv'].median():.0f}",
                        f"${not_selected['predicted_clv'].min():.0f}",
                        f"${not_selected['predicted_clv'].max():.0f}",
                        f"${not_selected['predicted_clv'].sum():.0f}",
                    ],
                })
                st.markdown('<div class="section-header">CLV Summary Statistics</div>', unsafe_allow_html=True)
                st.dataframe(summary, use_container_width=True, hide_index=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                merged_sub, x="avg_skip_pct", y="predicted_clv" if "predicted_clv" in merged_sub.columns else "total_profit",
                color="Status",
                color_discrete_map={"Selected": "#34d399", "Not Selected": "#94a3b8"},
                opacity=0.6, title="Skip Rate vs Predicted CLV",
                hover_data=["user_id"],
            )
            fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = px.scatter(
                merged_sub, x="age", y="predicted_clv" if "predicted_clv" in merged_sub.columns else "total_profit",
                color="Status",
                color_discrete_map={"Selected": "#34d399", "Not Selected": "#94a3b8"},
                opacity=0.6, title="Age vs Predicted CLV",
            )
            fig.update_layout(height=400, template="plotly_white", margin=dict(t=40, b=40))
            st.plotly_chart(fig, use_container_width=True)

        # Country breakdown
        country_selected = selected["country"].value_counts().head(10).reset_index()
        country_selected.columns = ["Country", "Selected Count"]
        fig = px.bar(country_selected, x="Country", y="Selected Count",
                     color="Selected Count", color_continuous_scale="Greens",
                     title="Top 10 Countries in Selected Users")
        fig.update_layout(height=380, template="plotly_white", margin=dict(t=40, b=40),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">Full Holdout Table</div>', unsafe_allow_html=True)
        display_cols = ["user_id", "selected(0/1)", "subscriber_type", "total_profit",
                        "avg_skip_pct", "play_count", "age", "country"]
        if "predicted_clv" in merged_sub.columns:
            display_cols.insert(2, "predicted_clv")
        st.dataframe(
            merged_sub[display_cols].sort_values("selected(0/1)", ascending=False),
            use_container_width=True, height=400,
        )

    with tab3:
        if results:
            t2_feats = results["task2_features"]
            top20 = sorted(t2_feats.items(), key=lambda x: -x[1])[:20]

            fig = go.Figure(go.Bar(
                x=[v for _, v in top20], y=[k for k, _ in top20],
                orientation="h",
                marker=dict(color=[v for _, v in top20], colorscale="Magma",
                            colorbar=dict(title="Importance")),
            ))
            fig.update_layout(
                height=550, yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=30, b=30),
                title="Top 20 Feature Importances (XGBoost)",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("""
        <div class="approach-box">
        <h4>Stacked Generalization Pipeline</h4>

        <b>Base Learners (Level 0):</b>
        <table style="width:100%; margin: .5rem 0;">
            <tr><td>XGBoost</td><td>600 trees, depth 5, lr 0.05, regularized</td></tr>
            <tr><td>LightGBM</td><td>600 trees, depth 5, lr 0.05, regularized</td></tr>
            <tr><td>Random Forest</td><td>400 trees, depth 18, sqrt features</td></tr>
            <tr><td>Gradient Boosting</td><td>400 trees, depth 5, lr 0.05</td></tr>
        </table>

        <b>Meta-Learner (Level 1):</b> Ridge Regression on out-of-fold predictions<br><br>

        <b>Feature Engineering (40+ features):</b>
        <ul style="margin-top: .3rem;">
            <li><b>Profit metrics:</b> total_profit, profit_per_play, skip_adjusted_profit, expected_profit (from pricing formula), profit_residual</li>
            <li><b>Engagement:</b> play_count, engagement_score, song_diversity, like_rate, likes_per_play</li>
            <li><b>Session behavior:</b> avg/median/max session length, skip rate mean/std/range, last-song skip rate</li>
            <li><b>Audio preferences:</b> per-user average valence, energy, danceability, tempo + standard deviations</li>
            <li><b>Demographics:</b> age (+ squared, log), gender, country frequency</li>
            <li><b>Interactions:</b> skip×plays, skip×profit, diversity×likes, engagement×likes, premium×play_count</li>
        </ul>

        <b>Cross-task data:</b> User session statistics and track audio preferences from all 269k training sessions.
        </div>
        """, unsafe_allow_html=True)
