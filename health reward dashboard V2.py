import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import re
import warnings
import io
import time
import subprocess
import sys
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# AUTO-INSTALL ML DEPENDENCIES
# Runs once if any required package is missing. Safe to re-run on every start.
# ─────────────────────────────────────────────────────────────────────────────
_ML_PACKAGES = [
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "catboost",
]

def _ensure_packages(packages):
    missing = []
    for pkg in packages:
        import_name = pkg.replace("-", "_").split("==")[0]
        # Map install name → import name for packages that differ
        _IMPORT_MAP = {
            "scikit_learn": "sklearn",
        }
        import_name = _IMPORT_MAP.get(import_name, import_name)
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg)

    if missing:
        with st.sidebar:
            st.warning(f"⚙️ Installing: {', '.join(missing)} …")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet"] + missing
        )
        st.rerun()

_ensure_packages(_ML_PACKAGES)

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR TOKENS
# ─────────────────────────────────────────────────────────────────────────────
_BLACK    = "#111827"            # chart text, table text, all labels
_SUBTEXT  = "#374151"            # secondary text / labels
_GRID     = "rgba(0,0,0,0.06)"
_ZEROLINE = "rgba(0,0,0,0.10)"
_BG       = "rgba(0,0,0,0)"     # transparent chart bg → white page shows through


# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────────────────────────────────────
def apply_theme(fig, height=None, **extra):
    """
    Unified Plotly theme:
      • transparent plot/paper background
      • all text/ticks/labels in _BLACK (#111827)
      • correct colorbar path: coloraxis.colorbar.title.font  (not titlefont)
    """
    kw = dict(
        plot_bgcolor  = _BG,
        paper_bgcolor = _BG,
        font          = dict(family="DM Sans", color=_BLACK),
        legend        = dict(bgcolor=_BG, font=dict(color=_BLACK, family="DM Sans")),
        coloraxis     = dict(
            colorbar=dict(
                tickfont = dict(color=_BLACK, family="DM Sans"),
                title    = dict(font=dict(color=_BLACK, family="DM Sans")),
            )
        ),
    )
    if height:
        kw["height"] = height
    kw.update(extra)
    fig.update_layout(**kw)
    ax = dict(
        title_font    = dict(color=_BLACK, family="DM Sans"),
        tickfont      = dict(color=_BLACK, family="DM Sans"),
        gridcolor     = _GRID,
        zerolinecolor = _ZEROLINE,
        linecolor     = "rgba(0,0,0,0.12)",
    )
    fig.update_xaxes(**ax)
    fig.update_yaxes(**ax)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# TABLE HELPER  — white background, black text via pandas Styler
# ─────────────────────────────────────────────────────────────────────────────
def show_table(df: pd.DataFrame, height: int = None):
    styled = (
        df.style
        .set_properties(**{
            "background-color": "#ffffff",
            "color":            _BLACK,
            "border-color":     "#e5e7eb",
            "font-family":      "DM Sans, sans-serif",
            "font-size":        "0.88rem",
        })
        .set_table_styles([
            {"selector": "thead th", "props": [
                ("background-color", "#f1f5f9"),
                ("color",            _BLACK),
                ("font-family",      "DM Sans, sans-serif"),
                ("font-weight",      "700"),
                ("font-size",        "0.82rem"),
                ("text-transform",   "uppercase"),
                ("letter-spacing",   "0.04em"),
                ("border-bottom",    "2px solid #d1d5db"),
            ]},
            {"selector": "tbody tr:hover td", "props": [
                ("background-color", "#f8fafc"),
            ]},
            {"selector": "td", "props": [
                ("border-bottom", "1px solid #f1f5f9"),
                ("padding",       "8px 12px"),
            ]},
        ])
        .hide(axis="index")
    )
    kw = dict(use_container_width=True)
    if height:
        kw["height"] = height
    st.dataframe(styled, **kw)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsureHealth Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
h1,h2,h3 { font-family:'Syne',sans-serif !important; color:#111827 !important; }

/* ── Page background ──────────────────────────────────── */
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main .block-container { background:#f5f7fb !important; }

/* ── Sidebar ──────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg,#0d1b2a 0%,#1b2e4a 60%,#0d2a1e 100%);
    border-right: 1px solid rgba(255,255,255,0.07);
}
[data-testid="stSidebar"] * { color:#e0f0ff !important; }
[data-testid="stSidebar"] .stRadio label { font-size:0.95rem; padding:6px 0; }

/* ── File uploader boxes → black background, white text ── */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #111827 !important;
    border-radius: 10px !important;
    padding: 6px !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #ffffff !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: #1f2937 !important;
    border: 1px dashed rgba(255,255,255,0.35) !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #374151 !important;
    color: #ffffff !important;
    border: none !important;
}

/* ── Metric cards ─────────────────────────────────────── */
.metric-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 20px 24px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border-left: 4px solid #1a6bff;
    margin-bottom: 10px;
}
.metric-card.green  { border-left-color:#00b894; }
.metric-card.orange { border-left-color:#e17055; }
.metric-card.purple { border-left-color:#6c5ce7; }
.metric-card.gold   { border-left-color:#d4a017; }
.metric-val {
    font-family:'Syne',sans-serif; font-size:2rem;
    font-weight:700; color:#111827; line-height:1.1;
}
.metric-label {
    font-size:0.8rem; color:#6b7280;
    text-transform:uppercase; letter-spacing:0.05em; margin-top:4px;
}

/* ── Section headers ──────────────────────────────────── */
.section-header {
    font-family:'Syne',sans-serif; font-size:1.35rem; font-weight:700;
    color:#111827; margin:24px 0 12px 0;
    padding-bottom:8px; border-bottom:2px solid #e8ecf4;
}

/* ── Upload zone (main area) ──────────────────────────── */
.upload-zone {
    background:#ffffff; border-radius:16px; padding:28px;
    box-shadow:0 2px 12px rgba(0,0,0,0.06); text-align:center;
    border:2px dashed #c7d2e8; margin-bottom:16px;
}
.upload-zone h3 { color:#111827; font-family:'Syne',sans-serif; margin:8px 0 4px; }
.upload-zone p  { color:#6b7280; margin:0; }

/* ── Page hero ────────────────────────────────────────── */
.page-hero {
    background: linear-gradient(135deg,#0d1b2a 0%,#1a3a6b 100%);
    border-radius:20px; padding:36px 40px; margin-bottom:28px;
}
.page-hero h1 {
    font-family:'Syne',sans-serif !important; font-size:2rem;
    font-weight:800; margin:0 0 6px 0; color:#ffffff !important;
}
.page-hero p { color:rgba(255,255,255,0.75); margin:0; font-size:1rem; }

/* ── Score result card ────────────────────────────────── */
.score-result-card {
    background:#ffffff; border-radius:16px; padding:28px;
    box-shadow:0 2px 16px rgba(0,0,0,0.08); text-align:center;
    margin:16px 0; border:1px solid #e8ecf4;
}
.score-label {
    font-family:'Syne',sans-serif; font-size:0.85rem; color:#6b7280;
    text-transform:uppercase; letter-spacing:0.1em;
}
.score-disc { font-size:1.2rem; font-weight:600; color:#111827; margin:8px 0; }

/* ── Streamlit widget labels → black ─────────────────── */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
.stSelectbox label, .stSlider label,
label[data-testid="stWidgetLabel"] { color:#111827 !important; font-weight:500; }

/* ── Dataframe wrapper → white background ─────────────── */
[data-testid="stDataFrame"] > div { background:#ffffff !important; }

/* ── Animation ────────────────────────────────────────── */
@keyframes fadeUp {
    from{opacity:0;transform:translateY(16px);}
    to  {opacity:1;transform:translateY(0);}
}
.animate { animation:fadeUp 0.4s ease both; }

div[data-testid="stSelectbox"] > div { border-radius:10px !important; }
div[data-testid="stFileUploader"] > div { border-radius:12px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 InsureHealth")
    st.markdown("### Analytics Dashboard")
    st.markdown("---")
    st.markdown("#### 📂 Upload Data Files")
    cleaned_file = st.file_uploader(
        "Cleaned Survey CSV", type=["csv"], key="cleaned_csv",
        help="Used for Visualizations and Scorecard pages")
    raw_file = st.file_uploader(
        "Raw Survey CSV", type=["csv"], key="raw_csv",
        help="Used for ML Modeling page")
    st.markdown("---")
    st.markdown("#### 🗺 Navigation")
    page = st.radio(
        "", ["📊 Survey Insights","🤖 ML Modeling","🎯 Health Scorecard","📋 Data Explorer"],
        label_visibility="collapsed")
    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem;color:rgba(255,255,255,0.4);text-align:center'>"
        "Insurance Wellness & Lifestyle<br>Capstone Project © 2025</div>",
        unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS & DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────
ARABIC_RE = re.compile(
    r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+')


@st.cache_data(show_spinner=False)
def load_cleaned(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_and_clean_raw(file_bytes):
    df = pd.read_csv(io.BytesIO(file_bytes))

    def _s(t):
        if not isinstance(t, str): return t
        t = ARABIC_RE.sub('', t)
        t = re.sub(r'[/،,]+\s*$', '', t); t = re.sub(r'^\s*[/،,]+', '', t)
        t = re.sub(r'\s{2,}', ' ', t);    t = re.sub(r'\s*/\s*', '/', t)
        return t.strip(' \t\n/،,–-')

    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].map(_s)
    rc = [re.sub(r'\n+', ' ', _s(c)).strip() for c in df.columns]
    for i, n in enumerate(rc):
        if not n or n.isspace(): rc[i] = f"__col_{i}__"
    df.columns = rc
    cols = pd.Series(df.columns)
    for dup in cols[cols.duplicated()].unique():
        for rank, idx in enumerate(cols[cols == dup].index[1:], 1):
            cols[idx] = f"{cols[idx]}_{rank}"
    df.columns = cols.tolist()
    df.drop(columns=df.columns[:4].tolist(), inplace=True)
    if len(df.columns) == 23:
        RM = {
            df.columns[0]:"area",            df.columns[1]:"age_group",
            df.columns[2]:"gender",           df.columns[3]:"occupation",
            df.columns[4]:"exercise_freq",    df.columns[5]:"sleep_hours",
            df.columns[6]:"healthy_meals_week",df.columns[7]:"chronic_conditions",
            df.columns[8]:"track_vitals",     df.columns[9]:"share_wearable_data",
            df.columns[10]:"relaxation_freq", df.columns[11]:"travel_importance",
            df.columns[12]:"risky_behaviors", df.columns[13]:"preferred_benefits",
            df.columns[14]:"sportswear_purchase",df.columns[15]:"healthy_meals_purchase",
            df.columns[16]:"gym_purchase",    df.columns[17]:"motivation_share_data",
            df.columns[18]:"insurance_satisfaction",
            df.columns[19]:"insurance_supports_health",
            df.columns[20]:"interest_health_reward",
            df.columns[21]:"preferred_info_channel",
            df.columns[22]:"additional_features",
        }
        df.rename(columns=RM, inplace=True)
    df["chronic_conditions"]  = df["chronic_conditions"].fillna("Not reported")
    df["healthy_meals_week"]  = df.groupby("occupation")["healthy_meals_week"].transform(
        lambda s: s.fillna(s.mode()[0] if not s.mode().empty else s))
    df["healthy_meals_week"]  = df["healthy_meals_week"].fillna(df["healthy_meals_week"].mode()[0])
    df["additional_features"] = df["additional_features"].fillna("Not reported")

    def mv(v):
        if pd.isna(v): return "No tracking"
        return "Wearable device" if "wearable" in str(v).lower() else "Medical checkups"
    df["track_vitals"] = df["track_vitals"].map(mv)

    AM = {"Zahleh":"Bekaa","Baalbek":"Bekaa","Bourj Hammoud":"Beirut","Dahiyeh":"Beirut",
          "Saida":"South Lebanon","Aramoun":"Mount Lebanon","Kesrouan":"Keserwen"}
    df["area"] = df["area"].str.strip().replace(AM).str.split("/").str[0].str.strip()
    df["motivation_share_data"] = (
        df["motivation_share_data"].str.replace(r"\s*,\s*$", "", regex=True).str.strip())
    return df


def no_file_warning(which="cleaned"):
    label = "cleaned CSV" if which == "cleaned" else "raw CSV"
    st.markdown(f"""
    <div class="upload-zone">
        <div style="font-size:2.5rem">📁</div>
        <h3>Upload Required</h3>
        <p>Please upload the <strong>{label}</strong> in the sidebar to continue.</p>
    </div>""", unsafe_allow_html=True)


def metric_card(val, label, cls=""):
    st.markdown(
        f'<div class="metric-card {cls}">'
        f'<div class="metric-val">{val}</div>'
        f'<div class="metric-label">{label}</div>'
        f'</div>', unsafe_allow_html=True)


def section_hdr(title):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


# Shared palette constants
C5    = ["#ef4444","#f97316","#3b82f6","#22c55e","#15803d"]
ORDER = ["Not interested","Slightly interested","Moderately interested",
         "Very interested","Extremely interested"]


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — SURVEY INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Survey Insights":
    st.markdown("""
    <div class="page-hero">
        <h1>📊 Survey Insights</h1>
        <p>Explore how Lebanese respondents feel about health reward programs —
           demographics, behaviours, and attitudes.</p>
    </div>""", unsafe_allow_html=True)

    if cleaned_file is None:
        no_file_warning("cleaned"); st.stop()

    df    = load_cleaned(cleaned_file.read())
    total = len(df)
    hi    = df["interest_health_reward"].isin(["Very interested","Extremely interested"]).sum()
    ysw   = (df["share_wearable_data"] == "Yes").sum()
    avgs  = df["insurance_satisfaction"].mean()

    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card(f"{total:,}",           "Total Respondents")
    with c2: metric_card(f"{hi/total*100:.1f}%", "High Interest Rate",         "green")
    with c3: metric_card(f"{ysw/total*100:.1f}%","Wearable Sharing Willing",   "orange")
    with c4: metric_card(f"{avgs:.2f}/5",        "Avg Insurance Satisfaction", "purple")

    # Visual 1
    section_hdr("Visual 1 — Distribution of Interest in Health Reward Programs")
    counts_v = df["interest_health_reward"].value_counts().reindex(ORDER).fillna(0)
    pcts_v   = (counts_v / total * 100).round(1)
    fig1 = go.Figure(go.Bar(
        x=counts_v.values, y=ORDER, orientation='h',
        marker_color=C5,
        text=[f"{int(c)}  ({p}%)" for c, p in zip(counts_v.values, pcts_v.values)],
        textposition='outside',
        textfont=dict(color=_BLACK, family="DM Sans"),
        hovertemplate='%{y}: %{x} respondents<extra></extra>',
    ))
    apply_theme(fig1, height=360,
                xaxis_title="Number of Respondents",
                margin=dict(l=10, r=150, t=30, b=30),
                showlegend=False)
    st.plotly_chart(fig1, use_container_width=True)

    # Visual 2
    col_a, col_b = st.columns(2)
    with col_a:
        section_hdr("Visual 2A — Interest by Gender")
        gct  = pd.crosstab(df["interest_health_reward"], df["gender"],
                           normalize="columns").reindex(ORDER) * 100
        fig2a = go.Figure()
        gcols = {"Female":"#6c5ce7","Male":"#0984e3","Prefer not to say":"#636e72"}
        for g in gct.columns:
            fig2a.add_trace(go.Bar(name=g, x=ORDER, y=gct[g],
                                   marker_color=gcols.get(g, "#888")))
        apply_theme(fig2a, height=340, barmode='group',
                    yaxis_title="% within Gender",
                    legend=dict(orientation="h", y=1.1, bgcolor=_BG,
                                font=dict(color=_BLACK)),
                    margin=dict(l=10, r=10, t=20, b=80))
        fig2a.update_xaxes(tickangle=-25)
        st.plotly_chart(fig2a, use_container_width=True)

    with col_b:
        section_hdr("Visual 2B — Interest by Occupation")
        oct_ = pd.crosstab(df["interest_health_reward"], df["occupation"],
                           normalize="columns").reindex(ORDER) * 100
        fig2b = go.Figure()
        ocols = ["#00b894","#fdcb6e","#e17055"]
        for i, occ in enumerate(oct_.columns):
            fig2b.add_trace(go.Bar(name=occ.split("/")[0].strip(), x=ORDER,
                                   y=oct_[occ], marker_color=ocols[i % 3]))
        apply_theme(fig2b, height=340, barmode='group',
                    yaxis_title="% within Occupation",
                    legend=dict(orientation="h", y=1.1, bgcolor=_BG,
                                font=dict(color=_BLACK)),
                    margin=dict(l=10, r=10, t=20, b=80))
        fig2b.update_xaxes(tickangle=-25)
        st.plotly_chart(fig2b, use_container_width=True)

    # Visual 3
    section_hdr("Visual 3 — Interest vs Insurance Satisfaction Heatmap")
    ct3     = pd.crosstab(df["interest_health_reward"],
                          df["insurance_satisfaction"]).reindex(ORDER)
    ct3_pct = ct3.div(ct3.sum(axis=1), axis=0) * 100
    ct3_pct.columns = [f"Sat {c}" for c in ct3_pct.columns]
    fig3 = px.imshow(ct3_pct.round(1), text_auto=True,
                     color_continuous_scale="YlGnBu",
                     labels=dict(x="Insurance Satisfaction Level",
                                 y="Interest Level", color="% within Interest"),
                     aspect="auto", height=360)
    fig3.update_traces(textfont=dict(color=_BLACK, family="DM Sans"))
    apply_theme(fig3,
                title="Interest vs Insurance Satisfaction — Row-Normalized %",
                margin=dict(l=10, r=10, t=50, b=30))
    st.plotly_chart(fig3, use_container_width=True)

    # Visual 4 & 5
    col_c, col_d = st.columns(2)
    with col_c:
        section_hdr("Visual 4 — Wearable Sharing by Interest Level")
        sorder  = ["Yes","Maybe, if benefits are clear","No"]
        ct4     = pd.crosstab(df["interest_health_reward"],
                              df["share_wearable_data"]).reindex(ORDER)
        for s in sorder:
            if s not in ct4.columns: ct4[s] = 0
        ct4_pct = ct4[sorder].div(ct4[sorder].sum(axis=1), axis=0) * 100
        scols   = {"Yes":"#00b894","Maybe, if benefits are clear":"#fdcb6e","No":"#e17055"}
        fig4    = go.Figure()
        for sc in sorder:
            fig4.add_trace(go.Bar(name=sc, x=ORDER, y=ct4_pct[sc],
                                  marker_color=scols[sc],
                                  text=ct4_pct[sc].round(1),
                                  textposition='inside',
                                  textfont=dict(color="#ffffff")))
        apply_theme(fig4, height=360, barmode='stack',
                    yaxis_title="%",
                    legend=dict(orientation="h", y=1.08, bgcolor=_BG,
                                font=dict(color=_BLACK)),
                    margin=dict(l=10, r=10, t=20, b=80))
        fig4.update_xaxes(tickangle=-25)
        st.plotly_chart(fig4, use_container_width=True)

    with col_d:
        section_hdr("Visual 5 — Exercise Frequency by Interest Level")
        exorder = ["Rarely/Never","1 to 2 times a week",
                   "3 to 5 times a week","Daily"]
        ct5 = pd.crosstab(df["exercise_freq"],
                          df["interest_health_reward"]).reindex(exorder, fill_value=0)
        for lvl in ORDER:
            if lvl not in ct5.columns: ct5[lvl] = 0
        ct5_pct = ct5[ORDER].div(ct5[ORDER].sum(axis=1), axis=0) * 100
        fig5    = go.Figure()
        for i, lvl in enumerate(ORDER):
            fig5.add_trace(go.Bar(name=lvl, x=exorder, y=ct5_pct[lvl],
                                  marker_color=C5[i],
                                  text=ct5_pct[lvl].round(1),
                                  textposition='inside',
                                  textfont=dict(color="#ffffff")))
        apply_theme(fig5, height=360, barmode='stack',
                    yaxis_title="%",
                    legend=dict(orientation="h", y=1.08, bgcolor=_BG,
                                font=dict(color=_BLACK)),
                    margin=dict(l=10, r=10, t=20, b=60))
        st.plotly_chart(fig5, use_container_width=True)

    # Visual 6
    section_hdr("Visual 6 — Motivation to Share Data by Interest Level")

    def simplify_motivation(val):
        if pd.isna(val): return "Other"
        if "Lower premiums" in val and "Tangible" in val and "Health" in val:
            return "All Three Combined"
        elif "Lower premiums" in val and "Tangible" in val: return "Lower Premiums + Discounts"
        elif "Lower premiums" in val and "Health" in val:   return "Lower Premiums + Insights"
        elif "Lower premiums" in val:                        return "Lower Premiums Only"
        elif "Tangible" in val and "Health" in val:          return "Discounts + Insights"
        elif "Tangible" in val:                              return "Tangible Discounts Only"
        elif "Health" in val:                                return "Health Insights Only"
        return "Other"

    df["motivation_simple"] = df["motivation_share_data"].apply(simplify_motivation)
    ct6     = pd.crosstab(df["motivation_simple"], df["interest_health_reward"])
    for lvl in ORDER:
        if lvl not in ct6.columns: ct6[lvl] = 0
    ct6     = ct6[ORDER]
    ct6     = ct6.loc[ct6.sum(axis=1).sort_values(ascending=True).index]
    ct6_pct = ct6.div(ct6.sum(axis=1), axis=0) * 100
    fig6    = go.Figure()
    for i, lvl in enumerate(ORDER):
        fig6.add_trace(go.Bar(name=lvl, y=ct6_pct.index, x=ct6_pct[lvl],
                              orientation='h', marker_color=C5[i],
                              text=ct6_pct[lvl].round(1), textposition='inside',
                              textfont=dict(color="#ffffff")))
    apply_theme(fig6, height=400, barmode='stack',
                xaxis_title="%",
                legend=dict(orientation="h", y=1.05, bgcolor=_BG,
                            font=dict(color=_BLACK)),
                margin=dict(l=10, r=10, t=20, b=30))
    st.plotly_chart(fig6, use_container_width=True)

    # Visual 7
    section_hdr("Visual 7 — Preferred Benefits Heatmap")

    def simplify_benefit(val):
        if pd.isna(val): return None
        if "Lower premiums" in val and "wearable" in val:          return "Premiums + Wearable Discounts"
        elif "Lower premiums" in val and "travel" in val.lower():  return "Premiums + Travel"
        elif "Lower premiums" in val and "Wellness" in val:        return "Premiums + Wellness Apps"
        elif "Lower premiums" in val and len(val.split("/")) >= 3: return "Premiums + Multiple Benefits"
        elif "Lower premiums" in val:   return "Lower Premiums Only"
        elif "wearable" in val.lower(): return "Wearable Discounts Only"
        elif "travel" in val.lower():   return "Travel Packages Only"
        elif "kitchen" in val.lower() or "meal" in val.lower(): return "Healthy Food Discounts"
        elif "Wellness" in val:         return "Wellness Apps Only"
        return "Other"

    df["benefit_simple"] = df["preferred_benefits"].apply(simplify_benefit)
    ct7     = pd.crosstab(df["benefit_simple"], df["interest_health_reward"])
    for lvl in ORDER:
        if lvl not in ct7.columns: ct7[lvl] = 0
    ct7     = ct7.reindex(columns=ORDER).dropna()
    ct7_pct = ct7.div(ct7.sum(axis=0), axis=1) * 100
    fig7 = px.imshow(ct7_pct.round(1), text_auto=True,
                     color_continuous_scale="RdYlGn",
                     labels=dict(x="Interest Level", y="Preferred Benefit",
                                 color="% of Interest Group"),
                     aspect="auto", height=400)
    fig7.update_traces(textfont=dict(color=_BLACK, family="DM Sans"))
    apply_theme(fig7,
                title="Preferred Benefits by Interest Level (Column-Normalized %)",
                margin=dict(l=10, r=10, t=50, b=30))
    st.plotly_chart(fig7, use_container_width=True)

    # Visual 8
    section_hdr("Visual 8 — Geographic Distribution")
    ac = df["area"].value_counts().reset_index()
    ac.columns = ["area","count"]
    fig8 = px.bar(ac.sort_values("count", ascending=True),
                  x="count", y="area", orientation='h',
                  color="count", color_continuous_scale="Blues",
                  labels={"count":"Respondents","area":"Region"})
    apply_theme(fig8, height=420, showlegend=False,
                margin=dict(l=10, r=10, t=20, b=30))
    st.plotly_chart(fig8, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — ML MODELING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Modeling":
    st.markdown("""
    <div class="page-hero" style="background:linear-gradient(135deg,#1a0533 0%,#3a1060 100%)">
        <h1>🤖 ML Modeling</h1>
        <p>Full pipeline — cleaning, encoding, training & comparison across 8 classifiers.</p>
    </div>""", unsafe_allow_html=True)

    if raw_file is None:
        no_file_warning("raw"); st.stop()

    with st.spinner("⚙️ Running data cleaning pipeline..."):
        df_raw = load_and_clean_raw(raw_file.read())
    st.success(f"✅ Data cleaned — {len(df_raw):,} rows, {df_raw.shape[1]} columns")

    with st.expander("🔍 View Cleaning Summary", expanded=False):
        cc1,cc2,cc3 = st.columns(3)
        cc1.metric("Rows",          len(df_raw))
        cc2.metric("Columns",       df_raw.shape[1])
        cc3.metric("Missing Values",df_raw.isnull().sum().sum())
        show_table(df_raw.head(5))

    @st.cache_data(show_spinner=False)
    def prepare_model_data(file_bytes):
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        from sklearn.impute import SimpleImputer
        from sklearn.model_selection import train_test_split

        df = pd.read_csv(io.BytesIO(file_bytes))
        AR = re.compile(
            r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+')

        def _s(t):
            if not isinstance(t, str): return t
            t = AR.sub('', t)
            t = re.sub(r'[/،,]+\s*$', '', t); t = re.sub(r'^\s*[/،,]+', '', t)
            t = re.sub(r'\s{2,}', ' ', t);    t = re.sub(r'\s*/\s*', '/', t)
            return t.strip(' \t\n/،,–-')

        for col in df.select_dtypes(include='object').columns:
            df[col] = df[col].map(_s)
        rc = [re.sub(r'\n+', ' ', _s(c)).strip() for c in df.columns]
        for i, n in enumerate(rc):
            if not n or n.isspace(): rc[i] = f"__col_{i}__"
        df.columns = rc
        cols = pd.Series(df.columns)
        for dup in cols[cols.duplicated()].unique():
            for rank, idx in enumerate(cols[cols == dup].index[1:], 1):
                cols[idx] = f"{cols[idx]}_{rank}"
        df.columns = cols.tolist()
        df.drop(columns=df.columns[:4].tolist(), inplace=True)
        if len(df.columns) == 23:
            RM = {
                df.columns[0]:"area",            df.columns[1]:"age_group",
                df.columns[2]:"gender",           df.columns[3]:"occupation",
                df.columns[4]:"exercise_freq",    df.columns[5]:"sleep_hours",
                df.columns[6]:"healthy_meals_week",df.columns[7]:"chronic_conditions",
                df.columns[8]:"track_vitals",     df.columns[9]:"share_wearable_data",
                df.columns[10]:"relaxation_freq", df.columns[11]:"travel_importance",
                df.columns[12]:"risky_behaviors", df.columns[13]:"preferred_benefits",
                df.columns[14]:"sportswear_purchase",df.columns[15]:"healthy_meals_purchase",
                df.columns[16]:"gym_purchase",    df.columns[17]:"motivation_share_data",
                df.columns[18]:"insurance_satisfaction",
                df.columns[19]:"insurance_supports_health",
                df.columns[20]:"interest_health_reward",
                df.columns[21]:"preferred_info_channel",
                df.columns[22]:"additional_features",
            }
            df.rename(columns=RM, inplace=True)

        df["chronic_conditions"]  = df["chronic_conditions"].fillna("Not reported")
        df["healthy_meals_week"]  = df.groupby("occupation")["healthy_meals_week"].transform(
            lambda s: s.fillna(s.mode()[0] if not s.mode().empty else s))
        df["healthy_meals_week"]  = df["healthy_meals_week"].fillna(df["healthy_meals_week"].mode()[0])
        df["additional_features"] = df["additional_features"].fillna("Not reported")

        def mv(v):
            if pd.isna(v): return "No tracking"
            return "Wearable device" if "wearable" in str(v).lower() else "Medical checkups"
        df["track_vitals"] = df["track_vitals"].map(mv)

        AM = {"Zahleh":"Bekaa","Baalbek":"Bekaa","Bourj Hammoud":"Beirut","Dahiyeh":"Beirut",
              "Saida":"South Lebanon","Aramoun":"Mount Lebanon","Kesrouan":"Keserwen"}
        df["area"] = df["area"].str.strip().replace(AM).str.split("/").str[0].str.strip()
        df["motivation_share_data"] = (
            df["motivation_share_data"].str.replace(r"\s*,\s*$", "", regex=True).str.strip())

        OM = {
            "exercise_freq":{"Rarely/Never":0,"1-2 times a week":1,"3-5 times a week":2,"Daily":3},
            "sleep_hours":{"<5":0,"5-6":1,"7-8":2,">8":3},
            "healthy_meals_week":{"1-2":0,"3-4":1,"5+":2},
            "relaxation_freq":{"Never":0,"Occasionally":1,"Weekly":2,"Daily":3},
            "travel_importance":{"Not important":0,"Somewhat important":1,"Very important":2},
            "risky_behaviors":{"Never":0,"Rarely":1,"Often":2,"Always":3},
            "sportswear_purchase":{"Rarely":0,"Sometimes":1,"Frequently":2},
            "healthy_meals_purchase":{"Rarely":0,"Sometimes":1,"Frequently":2},
            "gym_purchase":{"Rarely":0,"Sometimes":1,"Frequently":2},
            "insurance_supports_health":{"Not at all":0,"Slightly":1,"Moderately":2,
                                         "Very well":3,"Extremely well":4},
            "interest_health_reward":{"Not interested":0,"Slightly interested":1,
                                      "Moderately interested":2,"Very interested":3,
                                      "Extremely interested":4},
            "share_wearable_data":{"No":0,"Maybe, if benefits are clear":1,"Yes":2},
            "occupation":{"Sedentary (mostly desk-based)":0,"Moderately active":1,
                          "Physically active":2},
        }
        for col, mapping in OM.items():
            def enc(v, m=mapping):
                if pd.isna(v): return np.nan
                if v in m: return m[v]
                vl = str(v).lower().strip()
                for k, c in m.items():
                    if k.lower() in vl or vl in k.lower(): return c
                return np.nan
            df[col] = df[col].map(enc)

        df["insurance_satisfaction"] = df["insurance_satisfaction"] - 1
        df["gender"]      = df["gender"].map({"Male":1,"Female":0,"Prefer not to say":0})
        df["track_vitals"] = df["track_vitals"].map(
            {"No tracking":0,"Medical checkups":1,"Wearable device":2})
        df = pd.get_dummies(df, columns=["area","age_group"], drop_first=False, dtype=int)
        df["interest_health_reward"] = df["interest_health_reward"].apply(
            lambda v: 0 if v in [0, 1] else 1)

        X = df.drop(columns=["interest_health_reward"])
        y = df["interest_health_reward"]

        def ec(v):
            if pd.isna(v): return 0
            v = str(v).strip().lower()
            if v in ["not reported","none","","no","0","no chronic conditions"]: return 0
            try:
                fv = float(v); return 0 if fv==0 else (1 if fv==1 else 2)
            except: pass
            p = [x.strip() for x in v.split(",")
                 if x.strip() and x.strip().lower() not in ["none",""]]
            return min(len(p), 2)

        X["chronic_conditions"]  = X["chronic_conditions"].map(ec)
        X["additional_features"] = X["additional_features"].apply(
            lambda v: 0 if pd.isna(v) or str(v).strip().lower()=="not reported" else 1)
        for col in X.select_dtypes(include='object').columns:
            le = LabelEncoder(); X[col] = le.fit_transform(X[col].astype(str))

        Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        imp = SimpleImputer(strategy="median")
        Xtr = pd.DataFrame(imp.fit_transform(Xtr), columns=Xtr.columns, index=Xtr.index)
        Xte = pd.DataFrame(imp.transform(Xte),     columns=Xte.columns, index=Xte.index)
        sc  = StandardScaler()
        Xts = pd.DataFrame(sc.fit_transform(Xtr),  columns=Xtr.columns, index=Xtr.index)
        Xtes= pd.DataFrame(sc.transform(Xte),      columns=Xte.columns, index=Xte.index)
        return Xtr, Xte, Xts, Xtes, ytr, yte, X.columns.tolist()

    raw_file.seek(0)
    with st.spinner("⚙️ Encoding and splitting data..."):
        X_train,X_test,X_train_s,X_test_s,y_train,y_test,feat_names = \
            prepare_model_data(raw_file.read())
    st.success(f"✅ Ready — Train: {X_train.shape} | Test: {X_test.shape} | "
               f"Positive rate: {y_train.mean()*100:.1f}%")

    section_hdr("🔽 Select a Model to Train & Evaluate")
    MODEL_OPTIONS = {
        "Baseline (Most Frequent)":"dummy",
        "Logistic Regression":"lr",
        "K-Nearest Neighbors (KNN)":"knn",
        "Random Forest":"rf",
        "Gradient Boosting":"gb",
        "XGBoost":"xgb",
        "LightGBM":"lgbm",
        "CatBoost":"cat",
    }
    sel = st.selectbox("Choose Model", list(MODEL_OPTIONS.keys()), index=1)
    run = st.button(f"▶ Train & Evaluate: {sel}", type="primary", use_container_width=True)
    ck  = f"model_result_{sel}"

    if run or ck in st.session_state:
        if run or ck not in st.session_state:
            from sklearn.dummy import DummyClassifier
            from sklearn.linear_model import LogisticRegression
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix,
                                         roc_curve, classification_report)

            mk = MODEL_OPTIONS[sel]
            CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            with st.spinner(f"⚙️ Training {sel}..."):
                t0 = time.time()
                if mk == "dummy":
                    m = DummyClassifier(strategy="most_frequent", random_state=42)
                    m.fit(X_train, y_train)
                    yp = m.predict(X_test); ypr = None
                    cv = cross_val_score(m, X_train, y_train, cv=CV, scoring='accuracy', n_jobs=-1)
                elif mk == "lr":
                    m = LogisticRegression(solver='lbfgs', max_iter=1000, C=1.0, random_state=42)
                    m.fit(X_train_s, y_train)
                    yp = m.predict(X_test_s); ypr = m.predict_proba(X_test_s)[:,1]
                    cv = cross_val_score(m, X_train_s, y_train, cv=CV, scoring='accuracy', n_jobs=-1)
                elif mk == "knn":
                    bk, bs = 5, 0
                    for k in range(1, 21):
                        s = cross_val_score(KNeighborsClassifier(n_neighbors=k),
                                            X_train_s, y_train, cv=5, scoring='accuracy').mean()
                        if s > bs: bs, bk = s, k
                    m = KNeighborsClassifier(n_neighbors=bk)
                    m.fit(X_train_s, y_train)
                    yp = m.predict(X_test_s); ypr = m.predict_proba(X_test_s)[:,1]
                    cv = cross_val_score(m, X_train_s, y_train, cv=CV, scoring='accuracy', n_jobs=-1)
                elif mk == "rf":
                    m = RandomForestClassifier(n_estimators=300, min_samples_split=5,
                                               min_samples_leaf=2, class_weight='balanced',
                                               random_state=42, n_jobs=-1)
                    m.fit(X_train, y_train)
                    yp = m.predict(X_test); ypr = m.predict_proba(X_test)[:,1]
                    cv = cross_val_score(m, X_train, y_train, cv=CV, scoring='accuracy', n_jobs=-1)
                elif mk == "gb":
                    m = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1,
                                                   max_depth=4, subsample=0.8, random_state=42)
                    m.fit(X_train, y_train)
                    yp = m.predict(X_test); ypr = m.predict_proba(X_test)[:,1]
                    cv = cross_val_score(m, X_train, y_train, cv=CV, scoring='accuracy', n_jobs=-1)
                elif mk == "xgb":
                    from xgboost import XGBClassifier
                    m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                                      subsample=0.8, colsample_bytree=0.8,
                                      eval_metric='logloss', random_state=42, n_jobs=-1)
                    m.fit(X_train, y_train)
                    yp = m.predict(X_test); ypr = m.predict_proba(X_test)[:,1]
                    cv = cross_val_score(m, X_train, y_train, cv=CV, scoring='accuracy', n_jobs=-1)
                elif mk == "lgbm":
                    from lightgbm import LGBMClassifier
                    m = LGBMClassifier(n_estimators=300, learning_rate=0.05, max_depth=-1,
                                       num_leaves=31, subsample=0.8, class_weight='balanced',
                                       random_state=42, n_jobs=-1, verbose=-1)
                    m.fit(X_train, y_train)
                    yp = m.predict(X_test); ypr = m.predict_proba(X_test)[:,1]
                    cv = cross_val_score(m, X_train, y_train, cv=CV, scoring='accuracy', n_jobs=-1)
                elif mk == "cat":
                    from catboost import CatBoostClassifier
                    m = CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6,
                                           random_seed=42, auto_class_weights='Balanced',
                                           verbose=0)
                    m.fit(X_train, y_train)
                    yp = m.predict(X_test); ypr = m.predict_proba(X_test)[:,1]
                    cv = cross_val_score(m, X_train, y_train, cv=CV, scoring='accuracy', n_jobs=-1)

                elapsed = time.time() - t0
                acc = accuracy_score(y_test, yp)
                roc = roc_auc_score(y_test, ypr) if ypr is not None else None
                cm_ = confusion_matrix(y_test, yp, labels=[0,1])
                rep = classification_report(y_test, yp, labels=[0,1],
                                            target_names=["Low Interest","High Interest"],
                                            output_dict=True)
                fpr_v, tpr_v = [0,1], [0,1]
                if ypr is not None:
                    fpr_v, tpr_v, _ = roc_curve(y_test, ypr)
                fi = None
                if hasattr(m, 'coef_'):
                    fi = pd.Series(np.abs(m.coef_[0]), index=feat_names).nlargest(15)
                elif hasattr(m, 'feature_importances_'):
                    fi = pd.Series(m.feature_importances_, index=feat_names).nlargest(15)

                st.session_state[ck] = dict(
                    acc=acc, roc=roc, cv_mean=cv.mean(), cv_std=cv.std(),
                    cm=cm_, rep=rep, fpr=fpr_v, tpr=tpr_v, fi=fi, elapsed=elapsed)

        res = st.session_state[ck]
        m1,m2,m3,m4 = st.columns(4)
        with m1: metric_card(f"{res['acc']*100:.2f}%",    "Test Accuracy")
        with m2: metric_card(f"{res['cv_mean']*100:.2f}%",
                             f"CV Mean ± {res['cv_std']*100:.2f}%","green")
        with m3: metric_card(f"{res['roc']:.4f}" if res['roc'] else "N/A",
                             "ROC-AUC Score","orange")
        with m4: metric_card(f"{res['elapsed']:.1f}s","Training Time","purple")

        cl, cr = st.columns(2)
        with cl:
            section_hdr("Confusion Matrix")
            cm_df = pd.DataFrame(res['cm'],
                                 index=["Actual Low","Actual High"],
                                 columns=["Pred Low","Pred High"])
            fig_cm = px.imshow(cm_df, text_auto=True,
                               color_continuous_scale="Blues",
                               aspect="equal", height=320)
            fig_cm.update_traces(textfont=dict(color=_BLACK, size=14, family="DM Sans"))
            apply_theme(fig_cm, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig_cm, use_container_width=True)

        with cr:
            section_hdr("ROC Curve")
            if res['roc']:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(
                    x=res['fpr'], y=res['tpr'],
                    name=f"AUC = {res['roc']:.3f}",
                    line=dict(color='#1a6bff', width=2.5)))
                fig_roc.add_trace(go.Scatter(
                    x=[0,1], y=[0,1], name='Random',
                    line=dict(color='#9ca3af', dash='dash')))
                apply_theme(fig_roc, height=320,
                            xaxis_title='False Positive Rate',
                            yaxis_title='True Positive Rate',
                            legend=dict(x=0.6, y=0.1, bgcolor=_BG,
                                        font=dict(color=_BLACK)),
                            margin=dict(l=10,r=10,t=10,b=10))
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.info("ROC curve not available for Dummy classifier.")

        section_hdr("Classification Report")
        rp = res['rep']
        show_table(pd.DataFrame({
            "Class":    ["Low Interest","High Interest","Macro Avg","Weighted Avg"],
            "Precision":[round(rp["Low Interest"]["precision"],4),
                         round(rp["High Interest"]["precision"],4),
                         round(rp["macro avg"]["precision"],4),
                         round(rp["weighted avg"]["precision"],4)],
            "Recall":   [round(rp["Low Interest"]["recall"],4),
                         round(rp["High Interest"]["recall"],4),
                         round(rp["macro avg"]["recall"],4),
                         round(rp["weighted avg"]["recall"],4)],
            "F1-Score": [round(rp["Low Interest"]["f1-score"],4),
                         round(rp["High Interest"]["f1-score"],4),
                         round(rp["macro avg"]["f1-score"],4),
                         round(rp["weighted avg"]["f1-score"],4)],
            "Support":  [int(rp["Low Interest"]["support"]),
                         int(rp["High Interest"]["support"]),
                         int(rp["macro avg"]["support"]),
                         int(rp["weighted avg"]["support"])],
        }))

        if res['fi'] is not None:
            section_hdr("Top 15 Feature Importances")
            fi = res['fi'].sort_values()
            fig_fi = go.Figure(go.Bar(
                x=fi.values, y=fi.index, orientation='h',
                marker_color='#1a6bff',
                hovertemplate='%{y}: %{x:.4f}<extra></extra>'))
            apply_theme(fig_fi, height=420, xaxis_title="Importance",
                        margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig_fi, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — HEALTH SCORECARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Health Scorecard":
    st.markdown("""
    <div class="page-hero" style="background:linear-gradient(135deg,#003d1a 0%,#006633 100%)">
        <h1>🎯 Health Reward Scorecard</h1>
        <p>Insurance Premium Discount Engine — V3 with signed chronic condition penalty.</p>
    </div>""", unsafe_allow_html=True)

    if cleaned_file is None:
        no_file_warning("cleaned"); st.stop()

    SCORECARD_FEATURES = [
        "exercise_freq","risky_behaviors","share_wearable_data","track_vitals",
        "sleep_hours","healthy_meals_purchase","chronic_conditions",
        "relaxation_freq","insurance_supports_health","insurance_satisfaction",
    ]
    RAW_POINTS = {
        "exercise_freq":2.0,          "risky_behaviors":1.8,
        "share_wearable_data":1.5,    "track_vitals":1.2,
        "sleep_hours":0.5,            "healthy_meals_purchase":0.5,
        "chronic_conditions":0.8,     "relaxation_freq":0.7,
        "insurance_supports_health":0.6,"insurance_satisfaction":0.4,
    }
    raw_points = pd.Series(RAW_POINTS)

    SCORING_RULES = {
        "exercise_freq":             {0:0.00,1:0.33,2:0.67,3:1.00},
        "risky_behaviors":           {0:1.00,1:0.67,2:0.25,3:0.00},
        "share_wearable_data":       {0:0.00,1:0.50,2:1.00},
        "track_vitals":              {0:0.00,1:0.50,2:1.00},
        "sleep_hours":               {0:0.00,1:0.50,2:1.00,3:0.75},
        "healthy_meals_purchase":    {0:0.00,1:0.50,2:1.00},
        "relaxation_freq":           {0:0.00,1:0.33,2:0.67,3:1.00},
        "insurance_supports_health": {0:0.00,1:0.25,2:0.50,3:0.75,4:1.00},
        "insurance_satisfaction":    {0:0.00,1:0.25,2:0.50,3:0.75,4:1.00},
        "chronic_conditions":        {"__signed__":True,0:0.8,1:0.0,2:-0.8},
    }
    OM_SC = {
        "exercise_freq":{"Rarely/Never":0,"1-2 times a week":1,"1 to 2 times a week":1,
                         "3-5 times a week":2,"3 to 5 times a week":2,"Daily":3},
        "sleep_hours":  {"<5":0,"5-6":1,"5 to 6":1,"7-8":2,"7 to 8":2,">8":3},
        "healthy_meals_purchase":{"Rarely":0,"Sometimes":1,"Frequently":2},
        "relaxation_freq":{"Never":0,"Occasionally":1,"Weekly":2,"Daily":3},
        "risky_behaviors":{"Never":0,"Rarely":1,"Often":2,"Always":3},
        "share_wearable_data":{"No":0,"Maybe, if benefits are clear":1,"Yes":2},
        "track_vitals":{"No":0,"No tracking":0,"Medical checkups":1,"Wearable device":2},
        "insurance_supports_health":{"Not at all":0,"Slightly":1,"Moderately":2,
                                     "Very well":3,"Extremely well":4},
    }
    FL = {
        "exercise_freq":"Exercise Frequency",
        "risky_behaviors":"Risky Behaviors (inverse)",
        "share_wearable_data":"Wearable Data Sharing",
        "track_vitals":"Vital Tracking",
        "sleep_hours":"Sleep Hours",
        "healthy_meals_purchase":"Healthy Meals Purchase",
        "chronic_conditions":"Chronic Conditions (SIGNED ±)",
        "relaxation_freq":"Relaxation Frequency",
        "insurance_supports_health":"Insurance Supports Health",
        "insurance_satisfaction":"Insurance Satisfaction",
    }

    def encode_chronic_sc(val):
        if pd.isna(val): return 0
        v = str(val).strip().lower()
        if v in ["not reported","none","","no","0","no chronic conditions"]: return 0
        try:
            fv = float(v); return 0 if fv==0 else (1 if fv==1 else 2)
        except: pass
        p = [x.strip() for x in v.split(",")
             if x.strip() and x.strip().lower() not in ["none",""]]
        return min(len(p), 2)

    def prepare_sc_row(row):
        r = {}
        for feat in SCORECARD_FEATURES:
            if feat not in row.index:
                r[feat] = np.nan; continue
            val = row[feat]
            if feat == "chronic_conditions":
                r[feat] = encode_chronic_sc(val)
            elif feat == "insurance_satisfaction":
                try:
                    v = int(float(val))
                    r[feat] = max(0, v - 1) if v >= 1 else v
                except: r[feat] = np.nan
            elif feat in OM_SC:
                m = OM_SC[feat]
                if val in m:
                    r[feat] = m[val]
                else:
                    vl = str(val).lower().strip(); found = False
                    for k, c in m.items():
                        if k.lower() in vl or vl in k.lower():
                            r[feat] = c; found = True; break
                    if not found:
                        try: r[feat] = int(float(val))
                        except: r[feat] = np.nan
            else:
                try: r[feat] = float(val)
                except: r[feat] = np.nan
        return pd.Series(r)

    def compute_scorecard(row):
        breakdown = {}; total = 0.0
        for feat in SCORECARD_FEATURES:
            mp     = raw_points[feat]
            val    = row.get(feat, np.nan)
            rules  = SCORING_RULES.get(feat, {})
            signed = rules.get("__signed__", False)
            if pd.isna(val):
                earned = 0.0
            elif signed:
                vi   = int(round(float(val)))
                keys = {k:v for k,v in rules.items() if k != "__signed__"}
                earned = float(keys.get(vi,
                    keys.get(min(keys.keys(), key=lambda k: abs(k-vi)), 0.0)))
            else:
                vi   = int(round(float(val)))
                frac = rules.get(vi,
                    rules.get(min((k for k in rules), key=lambda k: abs(k-vi)), 0.0))
                earned = round(mp * frac, 2)
            earned = round(earned, 2)
            breakdown[feat] = {"value":val,"max":mp,"earned":earned,"signed":signed}
            total += earned
        total = round(max(0.0, min(10.0, total)), 2)
        if   total >= 8.5: disc = 5
        elif total >= 7.5: disc = 4
        elif total >= 6.5: disc = 3
        elif total >= 5.0: disc = 2
        elif total >= 3.0: disc = 1
        else:              disc = 0
        return {"total_score":total,"breakdown":breakdown,
                "discount_pct":disc,"eligible":disc > 0}

    @st.cache_data(show_spinner=False)
    def score_all(file_bytes):
        df = pd.read_csv(io.BytesIO(file_bytes))
        ids,scores,discs,eligs,cpts = [],[],[],[],[]
        for idx in range(len(df)):
            try:
                r = compute_scorecard(prepare_sc_row(df.iloc[idx]))
                ids.append(idx);    scores.append(r["total_score"])
                discs.append(r["discount_pct"]); eligs.append(r["eligible"])
                cpts.append(r["breakdown"]["chronic_conditions"]["earned"])
            except:
                ids.append(idx);  scores.append(0.0)
                discs.append(0);  eligs.append(False); cpts.append(0.0)
        return pd.DataFrame({"respondent_id":ids,"total_score":scores,
                              "discount_pct":discs,"eligible":eligs,"chronic_pts":cpts})

    cleaned_file.seek(0)
    with st.spinner("🎯 Computing scorecards..."):
        scores_df = score_all(cleaned_file.read())

    elig_n = scores_df["eligible"].sum()
    avg_sc = scores_df["total_score"].mean()
    top5_n = (scores_df["discount_pct"] == 5).sum()
    pen_n  = (scores_df["chronic_pts"] < 0).sum()

    c1,c2,c3,c4 = st.columns(4)
    with c1: metric_card(f"{avg_sc:.2f}/10",                "Avg Health Score")
    with c2: metric_card(f"{elig_n/len(scores_df)*100:.1f}%","Eligible for Discount","green")
    with c3: metric_card(str(top5_n),                       "Qualify for 5% Discount","gold")
    with c4: metric_card(str(pen_n),                        "Chronic Penalty Applied","orange")

    section_hdr("Scorecard Feature Weights (V3)")
    wdf = pd.DataFrame([
        {"Feature":FL.get(f,f), "Max Points":RAW_POINTS[f],
         "Type":"± SIGNED" if f=="chronic_conditions" else "Standard"}
        for f in SCORECARD_FEATURES
    ])
    fig_w = px.bar(wdf.sort_values("Max Points", ascending=True),
                   x="Max Points", y="Feature", orientation='h',
                   color="Type",
                   color_discrete_map={"Standard":"#1a6bff","± SIGNED":"#e17055"},
                   text="Max Points")
    fig_w.update_traces(textfont=dict(color=_BLACK, family="DM Sans"))
    apply_theme(fig_w, height=400, xaxis_title="Max Points",
                legend=dict(bgcolor=_BG, font=dict(color=_BLACK)),
                margin=dict(l=10,r=10,t=10,b=10))
    st.plotly_chart(fig_w, use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        section_hdr("Score Distribution")
        fig_dist = px.histogram(scores_df, x="total_score", nbins=30,
                                color_discrete_sequence=["#1a6bff"],
                                labels={"total_score":"Health Score (0–10)"})
        apply_theme(fig_dist, height=300, bargap=0.05,
                    margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_r:
        section_hdr("Discount Tier Distribution")
        tl = {0:"Not Eligible",1:"1% Discount",2:"2% Discount",
              3:"3% Discount",4:"4% Discount",5:"5% Discount"}
        tc = scores_df["discount_pct"].value_counts().sort_index()
        tc.index = [tl[i] for i in tc.index]
        fig_tier = px.pie(values=tc.values, names=tc.index, hole=0.45,
                          color_discrete_sequence=["#ef4444","#f97316","#3b82f6",
                                                   "#22c55e","#16a34a","#15803d"])
        apply_theme(fig_tier, height=300,
                    legend=dict(orientation="v", x=1.0, bgcolor=_BG,
                                font=dict(color=_BLACK)),
                    margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig_tier, use_container_width=True)

    section_hdr("Discount Tier Reference")
    show_table(pd.DataFrame([
        {"Score Range":"0.0 – 2.9",  "Discount":"Not Eligible",        "Status":"❌"},
        {"Score Range":"3.0 – 4.9",  "Discount":"1% Premium Discount", "Status":"✅"},
        {"Score Range":"5.0 – 6.4",  "Discount":"2% Premium Discount", "Status":"✅"},
        {"Score Range":"6.5 – 7.4",  "Discount":"3% Premium Discount", "Status":"✅"},
        {"Score Range":"7.5 – 8.4",  "Discount":"4% Premium Discount", "Status":"✅"},
        {"Score Range":"8.5 – 10.0", "Discount":"5% Premium Discount", "Status":"🏆"},
    ]))

    section_hdr("V2 vs V3 — Signed Penalty Impact")
    show_table(pd.DataFrame([
        {"Level":"None (0 conditions)","V2 Points":"+0.8 pts","V3 Points":"+0.8 pts",
         "Change":"No change"},
        {"Level":"One condition (1)",  "V2 Points":"+0.4 pts","V3 Points":"0.0 pts",
         "Change":"Neutral — no reward, no penalty"},
        {"Level":"Multiple (2+)",      "V2 Points":"0.0 pts", "V3 Points":"−0.8 pts",
         "Change":"Active penalty applied"},
    ]))

    section_hdr("🧮 Individual Score Calculator")
    with st.form("score_form"):
        fc1, fc2 = st.columns(2)
        with fc1:
            s_ex = st.selectbox("Exercise Frequency",
                ["Rarely/Never","1-2 times a week","3-5 times a week","Daily"])
            s_sl = st.selectbox("Sleep Hours", ["<5","5-6","7-8",">8"])
            s_ri = st.selectbox("Risky Behaviors", ["Never","Rarely","Often","Always"])
            s_sh = st.selectbox("Share Wearable Data",
                ["No","Maybe, if benefits are clear","Yes"])
            s_tr = st.selectbox("Track Vitals",
                ["No tracking","Medical checkups","Wearable device"])
        with fc2:
            s_me  = st.selectbox("Healthy Meals Purchase", ["Rarely","Sometimes","Frequently"])
            s_re  = st.selectbox("Relaxation Frequency",
                ["Never","Occasionally","Weekly","Daily"])
            s_ch  = st.selectbox("Chronic Conditions",
                ["None (0)","One condition (1)","Multiple (2)"])
            s_su  = st.selectbox("Insurance Supports Health",
                ["Not at all","Slightly","Moderately","Very well","Extremely well"])
            s_sat = st.slider("Insurance Satisfaction (1–5)", 1, 5, 3)
        sub = st.form_submit_button("🎯 Calculate Score", type="primary",
                                    use_container_width=True)

    if sub:
        cmap = {"None (0)":0,"One condition (1)":1,"Multiple (2)":2}
        sr = pd.Series({
            "exercise_freq":           OM_SC["exercise_freq"].get(s_ex, 0),
            "sleep_hours":             OM_SC["sleep_hours"].get(s_sl, 0),
            "risky_behaviors":         OM_SC["risky_behaviors"].get(s_ri, 0),
            "share_wearable_data":     OM_SC["share_wearable_data"].get(s_sh, 0),
            "track_vitals":            OM_SC["track_vitals"].get(s_tr, 0),
            "healthy_meals_purchase":  OM_SC["healthy_meals_purchase"].get(s_me, 0),
            "relaxation_freq":         OM_SC["relaxation_freq"].get(s_re, 0),
            "chronic_conditions":      cmap.get(s_ch, 0),
            "insurance_supports_health":OM_SC["insurance_supports_health"].get(s_su, 0),
            "insurance_satisfaction":  s_sat - 1,
        })
        res2   = compute_scorecard(sr)
        sc_v   = res2["total_score"]
        disc   = res2["discount_pct"]
        sc_col = "#15803d" if sc_v >= 6.5 else ("#d97706" if sc_v >= 3.0 else "#dc2626")
        badge  = "🏆" if disc == 5 else ("✅" if disc > 0 else "❌")
        elig_t = "Eligible!" if disc > 0 else "Not Eligible"

        st.markdown(f"""
        <div class="score-result-card">
            <div class="score-label">Health Reward Score</div>
            <div style="font-family:'Syne',sans-serif;font-size:4rem;font-weight:800;
                        color:{sc_col};line-height:1.1">{sc_v}/10</div>
            <div class="score-disc">{badge} {disc}% Premium Discount — {elig_t}</div>
        </div>""", unsafe_allow_html=True)

        show_table(pd.DataFrame([{
            "Feature":        FL.get(f, f),
            "Encoded Value":  res2["breakdown"][f]["value"],
            "Max Pts":        res2["breakdown"][f]["max"],
            "Earned":         res2["breakdown"][f]["earned"],
            "Signed":         "Yes" if res2["breakdown"][f]["signed"] else "No",
        } for f in SCORECARD_FEATURES]))


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Data Explorer":
    st.markdown("""
    <div class="page-hero" style="background:linear-gradient(135deg,#1a1a2e 0%,#2d1b69 100%)">
        <h1>📋 Data Explorer</h1>
        <p>Browse, filter, and download the cleaned survey dataset.</p>
    </div>""", unsafe_allow_html=True)

    if cleaned_file is None:
        no_file_warning("cleaned"); st.stop()

    cleaned_file.seek(0)
    df_exp = load_cleaned(cleaned_file.read())

    c1,c2,c3 = st.columns(3)
    with c1: metric_card(f"{len(df_exp):,}",               "Total Rows")
    with c2: metric_card(str(df_exp.shape[1]),              "Columns",        "green")
    with c3: metric_card(str(df_exp.isnull().sum().sum()),  "Missing Values", "orange")

    section_hdr("🔍 Filter & Explore")
    fa, fb, fc = st.columns(3)
    with fa:
        sel_area = st.selectbox("Filter by Area",
            ["All"] + sorted(df_exp["area"].dropna().unique().tolist()))
    with fb:
        sel_gen = st.selectbox("Filter by Gender",
            ["All"] + sorted(df_exp["gender"].dropna().unique().tolist()))
    with fc:
        sel_int = st.selectbox("Filter by Interest Level", ["All"] + ORDER)

    dff = df_exp.copy()
    if sel_area != "All": dff = dff[dff["area"]   == sel_area]
    if sel_gen  != "All": dff = dff[dff["gender"] == sel_gen]
    if sel_int  != "All": dff = dff[dff["interest_health_reward"] == sel_int]

    st.caption(f"Showing {len(dff):,} of {len(df_exp):,} rows")
    show_table(dff, height=420)

    section_hdr("⬇ Download Data")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("📥 Download Full Cleaned CSV",
            data=df_exp.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_insurance_survey.csv", mime="text/csv",
            use_container_width=True)
    with d2:
        st.download_button("📥 Download Filtered CSV",
            data=dff.to_csv(index=False).encode("utf-8"),
            file_name="filtered_insurance_survey.csv", mime="text/csv",
            use_container_width=True)

    section_hdr("📊 Column Statistics")
    col_sel  = st.selectbox("Select column to explore", df_exp.columns.tolist())
    col_data = df_exp[col_sel]

    if col_data.dtype in ['int64','float64']:
        s1, s2 = st.columns(2)
        with s1:
            show_table(
                col_data.describe().round(3).reset_index()
                    .rename(columns={"index":"Statistic", col_sel:"Value"}))
        with s2:
            fig_hist = px.histogram(df_exp, x=col_sel, nbins=20,
                                    color_discrete_sequence=["#1a6bff"])
            apply_theme(fig_hist, height=280, margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig_hist, use_container_width=True)
    else:
        vc = col_data.value_counts().head(15)
        fig_bar = px.bar(x=vc.values, y=vc.index, orientation='h',
                         color_discrete_sequence=["#6c5ce7"],
                         labels={"x":"Count","y":col_sel})
        apply_theme(fig_bar, height=max(280, len(vc)*30),
                    margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig_bar, use_container_width=True)

    section_hdr("🕳 Missing Values by Column")
    miss = df_exp.isnull().sum().reset_index()
    miss.columns = ["Column","Missing Count"]
    miss["Missing %"] = (miss["Missing Count"] / len(df_exp) * 100).round(2)
    miss = miss[miss["Missing Count"] > 0]
    if len(miss) > 0:
        fig_miss = px.bar(miss.sort_values("Missing Count", ascending=True),
                          x="Missing Count", y="Column", orientation='h',
                          text="Missing %", color="Missing %",
                          color_continuous_scale="Reds")
        apply_theme(fig_miss, height=300, margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig_miss, use_container_width=True)
    else:
        st.success("✅ No missing values in the cleaned dataset!")
