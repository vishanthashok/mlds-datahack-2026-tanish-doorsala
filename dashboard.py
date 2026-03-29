"""
Lyra DataHack 2026 — Streamlit Dashboard
Usage: streamlit run dashboard.py
"""

import os, json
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

st.set_page_config(page_title="Lyra Analytics", page_icon="🎵", layout="wide", initial_sidebar_state="expanded")

PLOTLY_TEMPLATE = "plotly_white"
PALETTE = {
    "primary": "#6366f1", "primary_light": "#a5b4fc",
    "green": "#10b981", "green_light": "#6ee7b7",
    "rose": "#f43f5e", "rose_light": "#fda4af",
    "amber": "#f59e0b", "amber_light": "#fcd34d",
    "cyan": "#06b6d4", "cyan_light": "#67e8f9",
    "slate": "#64748b", "slate_light": "#cbd5e1",
    "bg": "#f8fafc", "card": "#ffffff", "border": "#e2e8f0",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Plus Jakarta Sans', sans-serif; }}
.block-container {{ padding: 1.2rem 2.5rem 3rem 2.5rem; max-width: 1440px; }}
h1 {{ font-weight: 800 !important; letter-spacing: -0.02em; }}
h2 {{ font-weight: 700 !important; }}
h3 {{ font-weight: 600 !important; color: #334155; }}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background: linear-gradient(175deg, #0f172a 0%, #1e1b4b 45%, #312e81 100%);
}}
section[data-testid="stSidebar"] * {{ color: #e0e7ff !important; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.12) !important; }}

/* ── KPI Cards ── */
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: .85rem; margin: .8rem 0 1.6rem 0; }}
.kpi-card {{
    border-radius: 16px; padding: 1.3rem 1.1rem; text-align: center;
    color: #fff; position: relative; overflow: hidden;
    box-shadow: 0 4px 20px rgba(0,0,0,.08);
    transition: transform .15s ease;
}}
.kpi-card:hover {{ transform: translateY(-2px); }}
.kpi-card::after {{
    content: ''; position: absolute; top: -40%; right: -30%;
    width: 120px; height: 120px; border-radius: 50%;
    background: rgba(255,255,255,.08);
}}
.kpi-card .label {{ font-size: .68rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; opacity: .85; margin: 0; }}
.kpi-card .value {{ font-size: 1.85rem; font-weight: 800; margin: .25rem 0 .1rem 0; line-height: 1.1; }}
.kpi-card .sub {{ font-size: .65rem; opacity: .65; margin: 0; }}
.kpi-indigo  {{ background: linear-gradient(135deg, #4f46e5, #818cf8); }}
.kpi-emerald {{ background: linear-gradient(135deg, #059669, #34d399); }}
.kpi-amber   {{ background: linear-gradient(135deg, #d97706, #fbbf24); }}
.kpi-sky     {{ background: linear-gradient(135deg, #0284c7, #38bdf8); }}
.kpi-rose    {{ background: linear-gradient(135deg, #e11d48, #fb7185); }}
.kpi-teal    {{ background: linear-gradient(135deg, #0d9488, #5eead4); }}

/* ── Cards / Panels ── */
.glass-card {{
    background: white; border: 1px solid {PALETTE['border']}; border-radius: 16px;
    padding: 1.4rem 1.6rem; margin: .8rem 0;
    box-shadow: 0 1px 8px rgba(0,0,0,.04);
}}
.glass-card h4 {{ margin: 0 0 .6rem 0; font-weight: 700; color: #1e293b; font-size: 1rem; }}
.divider {{ height: 1px; background: {PALETTE['border']}; margin: 1.2rem 0; }}
.tag {{
    display: inline-block; padding: .2rem .65rem; border-radius: 20px;
    font-size: .7rem; font-weight: 600; margin: .15rem .2rem;
}}
.tag-indigo {{ background: #eef2ff; color: #4338ca; }}
.tag-emerald {{ background: #ecfdf5; color: #047857; }}
.tag-amber {{ background: #fffbeb; color: #b45309; }}
.tag-rose {{ background: #fff1f2; color: #be123c; }}

/* ── Section titles ── */
.sec-title {{
    font-size: 1.05rem; font-weight: 700; color: #1e293b;
    margin: 1.4rem 0 .6rem 0; display: flex; align-items: center; gap: .5rem;
}}
.sec-title .dot {{ width: 8px; height: 8px; border-radius: 50%; }}
</style>
""", unsafe_allow_html=True)

def kpi(label, value, sub, style):
    return f'<div class="kpi-card {style}"><p class="label">{label}</p><p class="value">{value}</p><p class="sub">{sub}</p></div>'

def sec(title, color="#6366f1"):
    st.markdown(f'<div class="sec-title"><span class="dot" style="background:{color}"></span>{title}</div>', unsafe_allow_html=True)


@st.cache_data
def load_data():
    tracks = pd.read_csv(os.path.join(DATA_DIR, "tracks.csv"))
    ut = pd.read_csv(os.path.join(DATA_DIR, "users_train.csv"))
    uh = pd.read_csv(os.path.join(DATA_DIR, "users_holdout.csv"))
    sh = pd.read_csv(os.path.join(DATA_DIR, "streaming_sessions_holdout.csv"))
    sm = pd.read_csv(os.path.join(DATA_DIR, "streaming_sessions_train.csv"), usecols=["session_id","user_id","session_length"])
    return tracks, ut, uh, sh, sm

@st.cache_data
def load_subs():
    return pd.read_csv(os.path.join(SUBMISSION_DIR,"streaming_sessions_submission.csv")), pd.read_csv(os.path.join(SUBMISSION_DIR,"users_submission.csv"))

@st.cache_data
def load_artifacts():
    rp, cp = os.path.join(ARTIFACTS_DIR,"results.json"), os.path.join(ARTIFACTS_DIR,"holdout_clv_predictions.csv")
    r = json.load(open(rp)) if os.path.exists(rp) else None
    c = pd.read_csv(cp) if os.path.exists(cp) else None
    return r, c

tracks, users_train, users_holdout, sessions_holdout, sess_meta = load_data()
s1, s2 = load_subs()
results, holdout_clv = load_artifacts()

# ── Sidebar ──
with st.sidebar:
    st.markdown("### 🎵 Lyra Analytics")
    st.caption("DataHack 2026 Dashboard")
    st.markdown("---")
    page = st.radio("Navigate", ["Overview", "Track Explorer", "User Analytics", "Task 1 — Skips", "Task 2 — Promotions"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Data**")
    st.caption(f"🎶 {len(tracks):,} tracks")
    st.caption(f"👥 {len(users_train)+len(users_holdout):,} users")
    st.caption(f"📊 {len(sess_meta):,} sessions")
    st.caption(f"🧪 {len(sessions_holdout)} holdout")
    st.markdown("---")
    st.caption("Built with Streamlit + Plotly")


# ════════════════════════════════════════════════════════════════
# OVERVIEW
# ════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("# 🎵 Lyra DataHack 2026")
    st.markdown("**Skip prediction** and **promotion allocation** for a music streaming platform.")
    st.markdown("")

    if results:
        acc = results["task1_cv_accuracy"]
        ns, nt = results["task1_n_skips"], results["task1_n_total"]
        st.markdown(f"""<div class="kpi-grid">
            {kpi("Task 1 Accuracy", f"{acc:.1%}", "Stacked CV", "kpi-emerald")}
            {kpi("Skips Predicted", f"{ns}/{nt}", f"{ns/nt:.1%} skip rate", "kpi-indigo")}
            {kpi("Task 2 R²", f"{results['task2_cv_r2']:.3f}", "Stacked CV", "kpi-amber")}
            {kpi("Task 2 MAE", f"${results['task2_cv_mae']:.0f}", "Mean abs error", "kpi-sky")}
            {kpi("Promoted", str(results['task2_n_selected']), "of 500 users", "kpi-rose")}
            {kpi("Runtime", f"{results['elapsed_seconds']:.0f}s", "End-to-end", "kpi-teal")}
        </div>""", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            sec("Task 1 — Top Features", "#10b981")
            t1f = sorted(results["task1_features"].items(), key=lambda x:-x[1])[:12]
            fig = go.Figure(go.Bar(x=[v for _,v in t1f], y=[k for k,_ in t1f], orientation="h",
                marker=dict(color=[v for _,v in t1f], colorscale="Emrld")))
            fig.update_layout(height=400, yaxis=dict(autorange="reversed"), template=PLOTLY_TEMPLATE,
                margin=dict(l=10,r=10,t=10,b=30), xaxis_title="Importance")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            sec("Task 2 — Top Features", "#f59e0b")
            t2f = sorted(results["task2_features"].items(), key=lambda x:-x[1])[:12]
            fig = go.Figure(go.Bar(x=[v for _,v in t2f], y=[k for k,_ in t2f], orientation="h",
                marker=dict(color=[v for _,v in t2f], colorscale="OrRd")))
            fig.update_layout(height=400, yaxis=dict(autorange="reversed"), template=PLOTLY_TEMPLATE,
                margin=dict(l=10,r=10,t=10,b=30), xaxis_title="Importance")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("""<div class="glass-card">
        <h4>Architecture</h4>
        <span class="tag tag-indigo">XGBoost</span>
        <span class="tag tag-emerald">LightGBM</span>
        <span class="tag tag-amber">Random Forest</span>
        <span class="tag tag-rose">Gradient Boosting</span>
        <br><br>
        Stacked ensemble with <b>meta-learner</b> (Logistic Regression for Task 1, Ridge for Task 2).
        Cross-task data sharing: combined user tables + per-user session behavior feed both tasks.
        93+ engineered features including skip momentum, audio contrast, artist affinity, and temporal signals.
        </div>""", unsafe_allow_html=True)
    else:
        st.info("Run `python main.py` first to generate model artifacts.")


# ════════════════════════════════════════════════════════════════
# TRACK EXPLORER
# ════════════════════════════════════════════════════════════════
elif page == "Track Explorer":
    st.markdown("# 🎶 Track Explorer")
    st.caption(f"Explore audio features and skip patterns across {len(tracks):,} tracks")

    audio_cols = ["valence","acousticness","danceability","energy","speechiness","instrumentalness","liveness","loudness","tempo"]

    tab1, tab2, tab3 = st.tabs(["Feature Map", "Skip Drivers", "Year Trends"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        feat_x = c1.selectbox("X axis", audio_cols, index=0)
        feat_y = c2.selectbox("Y axis", audio_cols, index=3)
        color_by = c3.selectbox("Color", ["avg_skip_pct","popularity","year","explicit"])

        sample = tracks.dropna(subset=[feat_x,feat_y]).sample(min(8000,len(tracks)), random_state=42)
        fig = px.scatter(sample, x=feat_x, y=feat_y, color=color_by,
            color_continuous_scale="RdYlGn_r" if color_by=="avg_skip_pct" else "Viridis",
            opacity=0.4, hover_data=["track_name","artist_name"])
        fig.update_traces(marker_size=3)
        fig.update_layout(height=520, template=PLOTLY_TEMPLATE, margin=dict(t=20,b=40),
            coloraxis_colorbar=dict(thickness=12, len=0.5))
        st.plotly_chart(fig, use_container_width=True)

        sec("Feature Distributions")
        sel = st.multiselect("Compare", audio_cols, default=["valence","energy","danceability"])
        if sel:
            fig = go.Figure()
            colors = ["#6366f1","#10b981","#f59e0b","#f43f5e","#06b6d4","#8b5cf6","#ec4899","#14b8a6","#eab308"]
            for i,f in enumerate(sel):
                fig.add_trace(go.Violin(y=tracks[f].dropna().sample(min(10000,len(tracks)),random_state=42),
                    name=f, fillcolor=colors[i%len(colors)], opacity=0.6, line_color=colors[i%len(colors)]))
            fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=10,b=30))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        valid = tracks[tracks["avg_skip_pct"].notna()].copy()
        valid["skip_bucket"] = pd.cut(valid["avg_skip_pct"], bins=5, labels=["Very Low","Low","Medium","High","Very High"])

        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(valid, x="avg_skip_pct", nbins=60, color_discrete_sequence=[PALETTE["primary"]])
            fig.update_layout(height=340, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Skip Rate Distribution", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            corrs = [{"Feature":f, "r": valid[[f,"avg_skip_pct"]].dropna().corr().iloc[0,1]} for f in audio_cols]
            cdf = pd.DataFrame(corrs).sort_values("r")
            fig = go.Figure(go.Bar(x=cdf["r"], y=cdf["Feature"], orientation="h",
                marker_color=[PALETTE["rose"] if v<0 else PALETTE["green"] for v in cdf["r"]]))
            fig.update_layout(height=340, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30,l=10),
                title=dict(text="Correlation with Skip Rate", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

        cf = st.selectbox("Breakdown by skip bucket", audio_cols, index=2)
        fig = px.box(valid, x="skip_bucket", y=cf, color="skip_bucket",
            color_discrete_sequence=["#c4b5fd","#a78bfa","#8b5cf6","#7c3aed","#6d28d9"])
        fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30), showlegend=False,
            title=dict(text=f"{cf.title()} by Skip Bucket", font=dict(size=14)))
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        ys = tracks.groupby("year").agg(count=("track_id","count"), avg_skip=("avg_skip_pct","mean"),
            avg_pop=("popularity","mean"), avg_energy=("energy","mean"), avg_valence=("valence","mean")).reset_index()
        ys = ys[ys["year"]>=1960]
        mc = st.selectbox("Overlay metric", ["avg_skip","avg_pop","avg_energy","avg_valence"])
        fig = make_subplots(specs=[[{"secondary_y":True}]])
        fig.add_trace(go.Bar(x=ys["year"],y=ys["count"],name="Tracks",opacity=0.25,marker_color=PALETTE["primary_light"]),secondary_y=False)
        fig.add_trace(go.Scatter(x=ys["year"],y=ys[mc],name=mc.replace("_"," ").title(),
            line=dict(color=PALETTE["rose"],width=3)),secondary_y=True)
        fig.update_layout(height=420, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
            title=dict(text="Tracks by Year", font=dict(size=14)))
        fig.update_yaxes(title_text="Count",secondary_y=False)
        fig.update_yaxes(title_text=mc.replace("_"," ").title(),secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# USER ANALYTICS
# ════════════════════════════════════════════════════════════════
elif page == "User Analytics":
    st.markdown("# 👥 User Analytics")
    st.caption("Behavior, demographics, and CLV patterns")

    tab1, tab2, tab3 = st.tabs(["CLV", "Demographics", "Engagement"])

    with tab1:
        c1, c2 = st.columns(2)
        cmap = {"premium": PALETTE["primary"], "base": PALETTE["green"]}
        with c1:
            fig = px.histogram(users_train, x="future_clv", nbins=60, color="subscriber_type",
                color_discrete_map=cmap, barmode="overlay", opacity=0.7)
            fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="CLV Distribution", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.box(users_train, x="subscriber_type", y="future_clv", color="subscriber_type",
                color_discrete_map=cmap, points="outliers")
            fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                showlegend=False, title=dict(text="CLV by Type", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

        sec("CLV Drivers")
        dx = st.selectbox("Feature", ["play_count","total_profit","avg_skip_pct","unique_song_count","liked_song_count","age"])
        fig = px.scatter(users_train, x=dx, y="future_clv", color="subscriber_type",
            color_discrete_map=cmap, opacity=0.45,
            hover_data=["user_id","country"])
        fig.update_layout(height=440, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
            title=dict(text=f"{dx.replace('_',' ').title()} vs CLV", font=dict(size=14)))
        st.plotly_chart(fig, use_container_width=True)

        sec("Correlation Matrix")
        nc = ["future_clv","total_profit","play_count","avg_skip_pct","unique_song_count","liked_song_count","age"]
        corr = users_train[nc].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="equal")
        fig.update_layout(height=480, template=PLOTLY_TEMPLATE, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(users_train, x="age", nbins=30, color="subscriber_type",
                color_discrete_map=cmap, barmode="overlay", opacity=0.7)
            fig.update_layout(height=360, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Age Distribution", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            gd = users_train["gender"].value_counts().reset_index()
            gd.columns = ["Gender","Count"]
            fig = px.pie(gd, names="Gender", values="Count",
                color_discrete_sequence=[PALETTE["primary"],PALETTE["green"],PALETTE["amber"]], hole=0.45)
            fig.update_layout(height=360, margin=dict(t=30,b=30),
                title=dict(text="Gender Split", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

        cc = users_train.groupby("country").agg(avg_clv=("future_clv","mean"),n=("user_id","count")).reset_index()
        cc = cc[cc["n"]>=10].sort_values("avg_clv",ascending=False).head(15)
        fig = px.bar(cc, x="country", y="avg_clv", color="avg_clv", color_continuous_scale="Viridis",
            text=cc["n"].apply(lambda x: f"n={x}"))
        fig.update_layout(height=400, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
            coloraxis_showscale=False, title=dict(text="Avg CLV by Country (min 10)", font=dict(size=14)))
        fig.update_traces(textposition="outside", textfont_size=9)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(users_train, x="play_count", y="unique_song_count",
                color="avg_skip_pct", color_continuous_scale="RdYlGn_r", opacity=0.5)
            fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Plays vs Unique Songs", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            utc = users_train.copy()
            utc["diversity"] = utc["unique_song_count"]/utc["play_count"].clip(lower=1)
            fig = px.scatter(utc, x="diversity", y="future_clv", color="subscriber_type",
                color_discrete_map=cmap, opacity=0.45)
            fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Song Diversity vs CLV", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

        ss = sess_meta.groupby("user_id").agg(n_sess=("session_id","count"),avg_sl=("session_length","mean")).reset_index()
        uws = users_train.merge(ss, on="user_id", how="left")
        fig = px.scatter(uws.dropna(subset=["n_sess"]), x="n_sess", y="future_clv",
            color="avg_skip_pct", color_continuous_scale="RdYlGn_r", opacity=0.5,
            hover_data=["user_id","subscriber_type"])
        fig.update_layout(height=400, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
            title=dict(text="Sessions vs CLV", font=dict(size=14)))
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════
# TASK 1
# ════════════════════════════════════════════════════════════════
elif page == "Task 1 — Skips":
    st.markdown("# 🎯 Task 1: Skip Prediction")
    st.caption("Predict whether the last song in each holdout session will be skipped")

    if results:
        acc = results["task1_cv_accuracy"]
        ns, nt = results["task1_n_skips"], results["task1_n_total"]
        nf = len(results["task1_features"])
        st.markdown(f"""<div class="kpi-grid">
            {kpi("CV Accuracy", f"{acc:.2%}", "Stacked OOF", "kpi-emerald")}
            {kpi("Skips", str(ns), f"{ns/nt:.1%} of sessions", "kpi-rose")}
            {kpi("Plays", str(nt-ns), f"{(nt-ns)/nt:.1%} of sessions", "kpi-indigo")}
            {kpi("Features", str(nf), "Engineered", "kpi-teal")}
        </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Results", "Features", "Method"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            sc = s1["predicted_skip_label(0/1)"].value_counts().reset_index()
            sc.columns = ["Label","Count"]
            sc["Label"] = sc["Label"].map({0:"Play",1:"Skip"})
            fig = px.pie(sc, names="Label", values="Count", color="Label",
                color_discrete_map={"Play":PALETTE["green"],"Skip":PALETTE["rose"]}, hole=0.55)
            fig.update_traces(textinfo="value+percent", textfont_size=13, pull=[0,0.04])
            fig.update_layout(height=400, margin=dict(t=30,b=30),
                title=dict(text="Prediction Split", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            mg = s1.merge(sessions_holdout[["session_id","session_length"]], on="session_id", how="left")
            fig = px.histogram(mg, x="session_length", color="predicted_skip_label(0/1)",
                barmode="overlay", opacity=0.65, nbins=30,
                color_discrete_map={0:PALETTE["green"],1:PALETTE["rose"]},
                labels={"predicted_skip_label(0/1)":"Pred"})
            fig.update_layout(height=400, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Session Length by Prediction", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

        sec("Submission Preview")
        st.dataframe(s1, use_container_width=True, height=320)

    with tab2:
        if results:
            tf = results["task1_features"]
            top = sorted(tf.items(), key=lambda x:-x[1])[:20]
            fig = go.Figure(go.Bar(x=[v for _,v in top], y=[k for k,_ in top], orientation="h",
                marker=dict(color=[v for _,v in top], colorscale="Emrld")))
            fig.update_layout(height=560, yaxis=dict(autorange="reversed"), template=PLOTLY_TEMPLATE,
                margin=dict(l=10,r=10,t=30,b=30),
                title=dict(text="Top 20 Features (XGBoost Importance)", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

            sec("Importance by Category")
            cats = {
                "Skip History": [k for k in tf if any(k.startswith(p) for p in ["skip_rate","n_skips","skip_streak","play_streak","last_skip","second_last","third_last","skip_acc","skip_var","skip_ent","weighted"])],
                "Track Features": [k for k in tf if any(k.startswith(p) for p in ["last_track","last_val","last_aco","last_dan","last_ene","last_exp","last_ins","last_key","last_liv","last_lou","last_mod","last_pop","last_spe","last_tem","last_yea","last_art","log_last"])],
                "Context / Contrast": [k for k in tf if any(k.startswith(p) for p in ["ctx_","contrast_"])],
                "User Profile": [k for k in tf if any(k.startswith(p) for p in ["avg_skip","is_prem","age","play_count","unique","liked","user_"])],
                "Interactions": [k for k in tf if any(k.startswith(p) for p in ["skip_rate_x","momentum_x"])],
            }
            cd = [{"Category":c, "Importance":sum(tf.get(f,0) for f in fs)} for c,fs in cats.items()]
            cdf = pd.DataFrame(cd).sort_values("Importance",ascending=False)
            fig = px.bar(cdf, x="Category", y="Importance", color="Importance",
                color_continuous_scale="Emrld", text_auto=".3f")
            fig.update_layout(height=350, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                coloraxis_showscale=False)
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("""<div class="glass-card">
        <h4>Stacked Generalization Pipeline</h4>
        <div class="divider"></div>
        <p><b>Level 0 — Base Learners:</b></p>
        <span class="tag tag-indigo">XGBoost (1000 trees, depth 7)</span>
        <span class="tag tag-emerald">LightGBM (1000 trees, depth 7)</span>
        <span class="tag tag-amber">Random Forest (500 trees, depth 20)</span>
        <span class="tag tag-rose">Extra Trees (500 trees, depth 20)</span>
        <br><br>
        <p><b>Level 1 — Meta-Learner:</b> Logistic Regression on OOF probabilities</p>
        <div class="divider"></div>
        <p><b>93 Engineered Features:</b></p>
        <ul>
            <li><b>Skip history:</b> Session skip rate, last 2/3/5/7/10/20-song momentum, exponentially weighted rate, streaks, acceleration, entropy, variance</li>
            <li><b>Track audio:</b> All 14 audio features for last track + context averages</li>
            <li><b>Contrast:</b> Last track vs session context (valence, energy, danceability, tempo, loudness, popularity)</li>
            <li><b>Artist:</b> Artist-level avg skip rate, popularity, user-artist familiarity</li>
            <li><b>User profile:</b> Demographics, session behavior aggregates, subscriber type</li>
            <li><b>Temporal:</b> Hour of day, weekend flag</li>
            <li><b>Interactions:</b> skip_rate x track_skip, momentum x track_skip</li>
        </ul>
        </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# TASK 2
# ════════════════════════════════════════════════════════════════
elif page == "Task 2 — Promotions":
    st.markdown("# 💰 Task 2: Promotion Allocation")
    st.caption("Select 125 of 500 at-risk users to maximize total retained CLV")

    if results:
        st.markdown(f"""<div class="kpi-grid">
            {kpi("CV R²", f"{results['task2_cv_r2']:.3f}", "Stacked OOF", "kpi-amber")}
            {kpi("CV MAE", f"${results['task2_cv_mae']:.0f}", "Mean abs error", "kpi-sky")}
            {kpi("Selected", f"{results['task2_n_selected']}/500", "Top CLV users", "kpi-emerald")}
            {kpi("Features", str(len(results['task2_features'])), "Engineered", "kpi-indigo")}
        </div>""", unsafe_allow_html=True)

    ms = s2.merge(users_holdout, on="user_id", how="left")
    if holdout_clv is not None:
        ms = ms.merge(holdout_clv, on="user_id", how="left")
    ms["Status"] = ms["selected(0/1)"].map({0:"Not Selected",1:"Selected"})
    sel = ms[ms["selected(0/1)"]==1]
    nsel = ms[ms["selected(0/1)"]==0]

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Deep Dive", "Features", "Method"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            if "predicted_clv" in ms.columns:
                fig = px.histogram(ms, x="predicted_clv", color="Status", barmode="overlay",
                    opacity=0.7, nbins=35,
                    color_discrete_map={"Selected":PALETTE["green"],"Not Selected":PALETTE["slate_light"]})
                fig.add_vline(x=sel["predicted_clv"].min(), line_dash="dash", line_color=PALETTE["rose"],
                    annotation_text="Threshold")
                fig.update_layout(height=420, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                    title=dict(text="Predicted CLV Distribution", font=dict(size=14)))
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            ycol = "predicted_clv" if "predicted_clv" in ms.columns else "total_profit"
            fig = px.scatter(ms, x="total_profit", y=ycol, color="Status",
                color_discrete_map={"Selected":PALETTE["green"],"Not Selected":PALETTE["slate_light"]},
                opacity=0.6, size="play_count", size_max=14,
                hover_data=["user_id","subscriber_type","age","country"])
            fig.update_layout(height=420, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Profit vs Predicted CLV", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            sd = sel["subscriber_type"].value_counts().reset_index()
            sd.columns = ["Type","Count"]
            fig = px.pie(sd, names="Type", values="Count",
                color_discrete_sequence=[PALETTE["green"],PALETTE["primary"]], hole=0.5)
            fig.update_layout(height=340, margin=dict(t=30,b=30),
                title=dict(text="Selected by Type", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            if "predicted_clv" in sel.columns:
                summary = pd.DataFrame({
                    "Metric":["Mean","Median","Min","Max","Total"],
                    "Selected": [f"${sel['predicted_clv'].mean():.0f}",f"${sel['predicted_clv'].median():.0f}",
                        f"${sel['predicted_clv'].min():.0f}",f"${sel['predicted_clv'].max():.0f}",
                        f"${sel['predicted_clv'].sum():,.0f}"],
                    "Not Selected": [f"${nsel['predicted_clv'].mean():.0f}",f"${nsel['predicted_clv'].median():.0f}",
                        f"${nsel['predicted_clv'].min():.0f}",f"${nsel['predicted_clv'].max():.0f}",
                        f"${nsel['predicted_clv'].sum():,.0f}"],
                })
                sec("CLV Summary", PALETTE["amber"])
                st.dataframe(summary, use_container_width=True, hide_index=True)

    with tab2:
        c1, c2 = st.columns(2)
        ycol = "predicted_clv" if "predicted_clv" in ms.columns else "total_profit"
        smap = {"Selected":PALETTE["green"],"Not Selected":PALETTE["slate_light"]}
        with c1:
            fig = px.scatter(ms, x="avg_skip_pct", y=ycol, color="Status", color_discrete_map=smap, opacity=0.6)
            fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Skip % vs CLV", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.scatter(ms, x="age", y=ycol, color="Status", color_discrete_map=smap, opacity=0.6)
            fig.update_layout(height=380, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
                title=dict(text="Age vs CLV", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

        cs = sel["country"].value_counts().head(10).reset_index()
        cs.columns = ["Country","Count"]
        fig = px.bar(cs, x="Country", y="Count", color="Count", color_continuous_scale="Greens", text="Count")
        fig.update_layout(height=360, template=PLOTLY_TEMPLATE, margin=dict(t=30,b=30),
            coloraxis_showscale=False, title=dict(text="Top Countries (Selected)", font=dict(size=14)))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

        sec("Full Holdout Table")
        dc = ["user_id","selected(0/1)","subscriber_type","total_profit","avg_skip_pct","play_count","age","country"]
        if "predicted_clv" in ms.columns:
            dc.insert(2,"predicted_clv")
        st.dataframe(ms[dc].sort_values("selected(0/1)",ascending=False), use_container_width=True, height=400)

    with tab3:
        if results:
            tf = results["task2_features"]
            top = sorted(tf.items(), key=lambda x:-x[1])[:20]
            fig = go.Figure(go.Bar(x=[v for _,v in top], y=[k for k,_ in top], orientation="h",
                marker=dict(color=[v for _,v in top], colorscale="OrRd")))
            fig.update_layout(height=560, yaxis=dict(autorange="reversed"), template=PLOTLY_TEMPLATE,
                margin=dict(l=10,r=10,t=30,b=30),
                title=dict(text="Top 20 Features (XGBoost Importance)", font=dict(size=14)))
            st.plotly_chart(fig, use_container_width=True)

    with tab4:
        st.markdown("""<div class="glass-card">
        <h4>Stacked Generalization Pipeline</h4>
        <div class="divider"></div>
        <p><b>Level 0 — Base Learners:</b></p>
        <span class="tag tag-indigo">XGBoost (800 trees, depth 5)</span>
        <span class="tag tag-emerald">LightGBM (800 trees, depth 5)</span>
        <span class="tag tag-amber">Random Forest (500 trees, depth 20)</span>
        <span class="tag tag-rose">Extra Trees (500 trees, depth 20)</span>
        <br><br>
        <p><b>Level 1 — Meta-Learner:</b> Ridge Regression on OOF predictions</p>
        <div class="divider"></div>
        <p><b>40 Engineered Features:</b></p>
        <ul>
            <li><b>Profit:</b> total_profit, profit_per_play, skip_adjusted_profit, expected_profit (pricing formula), profit_residual</li>
            <li><b>Engagement:</b> play_count, engagement_score, song_diversity, like_rate, likes_per_play</li>
            <li><b>Session behavior:</b> avg/median/max session length, skip rate mean/std/range, last-song skip rate</li>
            <li><b>Demographics:</b> age (+squared, +log), gender, country frequency</li>
            <li><b>Interactions:</b> skip x plays, skip x profit, diversity x likes, premium x play_count</li>
        </ul>
        </div>""", unsafe_allow_html=True)
