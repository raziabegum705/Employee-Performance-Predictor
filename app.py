# ================================================================
#  Employee Performance Predictor  |  Streamlit Dashboard
#  Tech Stack : Python · Pandas · Scikit-learn · Seaborn · Streamlit
#  Theme      : Dark — Emerald (#00c896) + Amber (#f59e0b)  |  NO BLUE
# ================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import io, base64, warnings

from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.preprocessing     import LabelEncoder
from sklearn.metrics           import (accuracy_score, classification_report,
                                        confusion_matrix, f1_score)
from sklearn.pipeline          import Pipeline

warnings.filterwarnings("ignore")

# ── PAGE CONFIG ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── DESIGN TOKENS (NO BLUE ANYWHERE) ────────────────────────────
BG      = "#0e0e14"         # page background
CARD    = "#16161f"         # card surface
CARD2   = "#1c1c28"         # slightly lighter card
BORDER  = "#2a2a3a"         # border lines
GREEN   = "#00c896"         # primary accent — emerald
AMBER   = "#f59e0b"         # secondary accent — amber
ROSE    = "#f43f5e"         # danger / low performance
TEXT    = "#e2e8f0"         # body text
MUTED   = "#6b7280"         # muted label text
CHART_BG= "#16161f"

PALETTE = [GREEN, AMBER, ROSE, "#a78bfa", "#fb923c",
           "#34d399", "#fbbf24", "#f87171"]

# ── GLOBAL CSS ───────────────────────────────────────────────────
st.markdown(f"""
<style>
/* ── Reset / fonts ── */
html, body, [class*="css"] {{
    font-family: 'Segoe UI', 'Inter', sans-serif;
    background-color: {BG};
    color: {TEXT};
}}

/* ── Header banner ── */
.site-header {{
    background: linear-gradient(135deg, #0e0e14 0%, #1a1a28 60%, #0f1f18 100%);
    border: 1px solid {BORDER};
    border-left: 5px solid {GREEN};
    border-radius: 14px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.6rem;
}}
.site-header h1 {{
    color: {GREEN};
    font-size: 2.3rem;
    font-weight: 900;
    margin: 0;
    letter-spacing: -0.5px;
}}
.site-header p {{
    color: {MUTED};
    font-size: 1rem;
    margin: 0.35rem 0 0;
}}

/* ── Section title ── */
.sec-title {{
    font-size: 1.15rem;
    font-weight: 700;
    color: {GREEN};
    border-left: 4px solid {GREEN};
    padding-left: 0.7rem;
    margin: 2rem 0 1rem;
}}

/* ── KPI card ── */
.kpi-card {{
    background: {CARD2};
    border: 1px solid {BORDER};
    border-top: 3px solid {GREEN};
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
    transition: transform .18s;
}}
.kpi-card:hover {{ transform: translateY(-3px); }}
.kpi-val  {{ font-size: 2rem; font-weight: 800; color: {GREEN}; }}
.kpi-label{{ font-size: 0.72rem; color: {MUTED}; text-transform: uppercase;
             letter-spacing: 1px; margin-top: .25rem; }}
.kpi-sub  {{ font-size: .85rem; color: {TEXT}; margin-top: .15rem; font-weight: 600; }}

/* ── Amber KPI variant ── */
.kpi-card-amber {{ border-top-color: {AMBER}; }}
.kpi-card-amber .kpi-val {{ color: {AMBER}; }}

/* ── Rose KPI variant ── */
.kpi-card-rose {{ border-top-color: {ROSE}; }}
.kpi-card-rose .kpi-val {{ color: {ROSE}; }}

/* ── Chart wrapper ── */
.chart-wrap {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
}}

/* ── Insight box ── */
.ins-box {{
    background: {CARD2};
    border-left: 3px solid {GREEN};
    border-radius: 8px;
    padding: .8rem 1.1rem;
    margin-bottom: .6rem;
    font-size: .92rem;
    color: {TEXT};
    line-height: 1.65;
}}

/* ── Prediction result card ── */
.pred-high   {{ background:#0a2e20; border:1px solid {GREEN}; border-radius:12px; padding:1.5rem; text-align:center; }}
.pred-avg    {{ background:#2a220a; border:1px solid {AMBER}; border-radius:12px; padding:1.5rem; text-align:center; }}
.pred-low    {{ background:#2e0a14; border:1px solid {ROSE};  border-radius:12px; padding:1.5rem; text-align:center; }}
.pred-title  {{ font-size:1.6rem; font-weight:900; }}
.pred-sub    {{ font-size:.9rem;  color:{MUTED}; margin-top:.4rem; }}

/* ── Tag pill ── */
.pill {{
    display:inline-block;
    background:{CARD2};
    border:1px solid {GREEN};
    color:{GREEN};
    padding:.2rem .7rem;
    border-radius:20px;
    font-size:.76rem;
    font-weight:600;
    margin:.2rem;
}}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background: #0a0a10 !important;
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] * {{ color: {TEXT} !important; }}

/* ── Divider ── */
.divider {{
    height:1px;
    background: linear-gradient(90deg, {GREEN}, transparent);
    margin:1.5rem 0;
    border:none;
}}

/* ── Footer ── */
.footer {{
    text-align:center;
    color:{MUTED};
    font-size:.8rem;
    padding:1rem 0 2rem;
}}
</style>
""", unsafe_allow_html=True)

# ── CHART HELPERS ────────────────────────────────────────────────
def dark_axes(ax, fig):
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
    ax.grid(color=BORDER, linestyle="--", linewidth=0.5, alpha=0.6)

def render(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=CHART_BG)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    st.markdown(
        f'<div class="chart-wrap">'
        f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:8px;">'
        f'</div>',
        unsafe_allow_html=True
    )
    plt.close(fig)


# ── DATA LOAD & CLEAN ────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(path: str):
    df = pd.read_csv(path, parse_dates=["Join_Date"])

    before = len(df)
    df.drop_duplicates(inplace=True)
    dupes = before - len(df)

    # Fill nulls
    df = df.assign(
        Training_Hours = df["Training_Hours"].fillna(df["Training_Hours"].median()),
        KPI_Score      = df["KPI_Score"].fillna(df["KPI_Score"].median()),
        Engagement     = df["Engagement"].fillna(df["Engagement"].median()),
    )

    # Standardise strings
    for c in ["Gender","Education","Department","Job_Level","Region","Performance"]:
        df[c] = df[c].astype(str).str.strip().str.title()

    df["Tenure_Months"] = ((pd.Timestamp.today() - df["Join_Date"])
                           .dt.days // 30).clip(0)

    perf_map = {"Low": 0, "Average": 1, "High": 2}
    df["Perf_Num"] = df["Performance"].map(perf_map)

    return df, dupes


# ── MODEL TRAINING ───────────────────────────────────────────────
FEATURES = ["Age","Experience_Yrs","Salary","Training_Hours","Projects_Done",
            "Absent_Days","KPI_Score","Engagement","Overtime_Hrs","Tenure_Months"]

CAT_COLS  = ["Gender","Education","Department","Job_Level","Region"]

@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    dfe = df.copy()

    encoders = {}
    for c in CAT_COLS:
        le = LabelEncoder()
        dfe[c + "_enc"] = le.fit_transform(dfe[c])
        encoders[c] = le

    feat_cols = FEATURES + [c + "_enc" for c in CAT_COLS]
    X = dfe[feat_cols]
    y = dfe["Perf_Num"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=12,
        min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred  = clf.predict(X_test)
    acc     = accuracy_score(y_test, y_pred)
    f1      = f1_score(y_test, y_pred, average="weighted")
    cv_sc   = cross_val_score(clf, X, y, cv=5, scoring="accuracy").mean()
    cm      = confusion_matrix(y_test, y_pred)
    report  = classification_report(y_test, y_pred,
                                     target_names=["Low","Average","High"],
                                     output_dict=True)

    return clf, encoders, feat_cols, acc, f1, cv_sc, cm, report, X_test, y_test, y_pred


# ════════════════════════════════════════════════════════════════
#  MAIN APP
# ════════════════════════════════════════════════════════════════
def main():
    # ── HEADER ──────────────────────────────────────────────────
    st.markdown("""
    <div class="site-header">
        <h1>🏆 Employee Performance Predictor</h1>
        <p>AI-powered HR analytics dashboard — predict, analyse & optimise workforce performance</p>
    </div>
    """, unsafe_allow_html=True)

    # ── LOAD DATA ────────────────────────────────────────────────
    with st.spinner("⏳ Loading data & training model…"):
        df_full, dupes = load_data("employee_data.csv")
        (clf, encoders, feat_cols, acc, f1, cv_sc,
         cm, report, X_test, y_test, y_pred) = train_model(df_full)

    # ── SIDEBAR ──────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🎛️ Filter Panel")
        st.markdown("---")

        depts = sorted(df_full["Department"].unique())
        sel_dept = st.multiselect("🏢 Department", depts, default=depts)

        genders = sorted(df_full["Gender"].unique())
        sel_gender = st.multiselect("⚧ Gender", genders, default=genders)

        levels = sorted(df_full["Job_Level"].unique())
        sel_level = st.multiselect("🎖️ Job Level", levels, default=levels)

        perfs = sorted(df_full["Performance"].unique())
        sel_perf = st.multiselect("📊 Performance", perfs, default=perfs)

        sal_min, sal_max = int(df_full["Salary"].min()), int(df_full["Salary"].max())
        sel_sal = st.slider("💰 Salary Range (₹)", sal_min, sal_max,
                            (sal_min, sal_max), step=5000)

        st.markdown("---")
        show_raw  = st.checkbox("📋 Show Raw Data", False)
        show_pred = st.checkbox("🤖 Live Prediction Form", True)

        st.markdown("---")
        st.markdown(f"<small style='color:{MUTED};'>Model Accuracy: "
                    f"<strong style='color:{GREEN};'>{acc*100:.1f}%</strong></small>",
                    unsafe_allow_html=True)
        st.markdown(f"<small style='color:{MUTED};'>CV Score: "
                    f"<strong style='color:{AMBER};'>{cv_sc*100:.1f}%</strong></small>",
                    unsafe_allow_html=True)

    # ── APPLY FILTERS ────────────────────────────────────────────
    df = df_full.copy()
    if sel_dept:   df = df[df["Department"].isin(sel_dept)]
    if sel_gender: df = df[df["Gender"].isin(sel_gender)]
    if sel_level:  df = df[df["Job_Level"].isin(sel_level)]
    if sel_perf:   df = df[df["Performance"].isin(sel_perf)]
    df = df[df["Salary"].between(sel_sal[0], sel_sal[1])]

    if df.empty:
        st.warning("⚠️ No data matches your filters. Please widen your selection.")
        return

    # ══════════════════════════════════════════════════════════════
    #  KPI CARDS
    # ══════════════════════════════════════════════════════════════
    st.markdown('<div class="sec-title">📌 Workforce Overview</div>', unsafe_allow_html=True)

    total      = len(df)
    high_pct   = (df["Performance"] == "High").mean()   * 100
    low_pct    = (df["Performance"] == "Low").mean()    * 100
    avg_kpi    = df["KPI_Score"].mean()
    avg_eng    = df["Engagement"].mean()
    avg_absent = df["Absent_Days"].mean()
    avg_train  = df["Training_Hours"].mean()

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    kpis = [
        (c1, str(total),            "Total Employees",   "Filtered",           ""),
        (c2, f"{high_pct:.1f}%",    "High Performers",   "Top talent",         ""),
        (c3, f"{low_pct:.1f}%",     "Low Performers",    "Need support",       "rose"),
        (c4, f"{avg_kpi:.1f}/100",  "Avg KPI Score",     "Performance metric", "amber"),
        (c5, f"{avg_eng:.2f}/5",    "Avg Engagement",    "Satisfaction index", ""),
        (c6, f"{avg_absent:.1f}d",  "Avg Absent Days",   "Attendance proxy",   "amber"),
    ]
    for col, val, lbl, sub, variant in kpis:
        with col:
            cls = f"kpi-card kpi-card-{variant}" if variant else "kpi-card"
            st.markdown(f"""
            <div class="{cls}">
                <div class="kpi-val">{val}</div>
                <div class="kpi-label">{lbl}</div>
                <div class="kpi-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════
    #  EDA VISUALISATIONS
    # ══════════════════════════════════════════════════════════════
    st.markdown('<div class="sec-title">📊 Exploratory Data Analysis</div>',
                unsafe_allow_html=True)

    # Row 1 ── Performance distribution + Department breakdown
    r1a, r1b = st.columns(2)

    with r1a:
        st.markdown("**🟢 Performance Distribution**")
        perf_cnt = df["Performance"].value_counts()
        colors_p = {c: v for c,v in
                    zip(["High","Average","Low"],[GREEN,AMBER,ROSE])}
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        bars = ax.bar(perf_cnt.index,
                      perf_cnt.values,
                      color=[colors_p.get(x, GREEN) for x in perf_cnt.index],
                      edgecolor="none", width=0.55, zorder=3)
        for b, v in zip(bars, perf_cnt.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+1.5,
                    str(v), ha="center", va="bottom", color=TEXT, fontsize=9, fontweight="bold")
        ax.set_title("Employee Performance Levels", fontsize=11, fontweight="bold", pad=10)
        ax.set_ylabel("Count")
        dark_axes(ax, fig)
        render(fig)

    with r1b:
        st.markdown("**🟡 Department-wise Performance (Stacked)**")
        pivot = (df.groupby(["Department","Performance"])
                   .size().unstack(fill_value=0))
        col_order = [c for c in ["High","Average","Low"] if c in pivot.columns]
        pivot = pivot[col_order]
        fig, ax = plt.subplots(figsize=(6, 3.8))
        bottom = np.zeros(len(pivot))
        clrs   = [GREEN, AMBER, ROSE]
        for i, col in enumerate(col_order):
            ax.bar(pivot.index, pivot[col], bottom=bottom,
                   color=clrs[i], label=col, edgecolor=CHART_BG, width=0.6)
            bottom += pivot[col].values
        ax.set_title("Performance by Department", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Department")
        ax.set_ylabel("Count")
        plt.xticks(rotation=30, ha="right", fontsize=8)
        ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER,
                  labelcolor=TEXT, loc="upper right")
        dark_axes(ax, fig)
        render(fig)

    # Row 2 ── Salary dist + KPI boxplot
    r2a, r2b = st.columns(2)

    with r2a:
        st.markdown("**🟠 Salary Distribution by Performance**")
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        for perf, clr in [("High",GREEN),("Average",AMBER),("Low",ROSE)]:
            sub = df[df["Performance"] == perf]["Salary"]
            if not sub.empty:
                ax.hist(sub, bins=20, alpha=0.75, color=clr, label=perf,
                        edgecolor="none")
        ax.set_title("Salary Distribution", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Annual Salary (₹)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
        dark_axes(ax, fig)
        render(fig)

    with r2b:
        st.markdown("**🔴 KPI Score by Job Level**")
        level_order = ["Junior","Mid","Senior","Lead","Manager"]
        present = [l for l in level_order if l in df["Job_Level"].unique()]
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        data_bp = [df[df["Job_Level"]==l]["KPI_Score"].values for l in present]
        bp = ax.boxplot(data_bp, labels=present, patch_artist=True,
                        medianprops=dict(color=ROSE, linewidth=2),
                        whiskerprops=dict(color=MUTED),
                        capprops=dict(color=MUTED),
                        flierprops=dict(markerfacecolor=AMBER, markersize=4,
                                        marker="o", linestyle="none"))
        for patch, clr in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(clr)
            patch.set_alpha(0.7)
        ax.set_title("KPI Score Distribution by Job Level",
                     fontsize=11, fontweight="bold", pad=10)
        ax.set_ylabel("KPI Score")
        dark_axes(ax, fig)
        render(fig)

    # Row 3 ── Heatmap + Training vs KPI scatter
    r3a, r3b = st.columns(2)

    with r3a:
        st.markdown("**🟣 Correlation Heatmap**")
        num_cols = ["Age","Experience_Yrs","Salary","Training_Hours",
                    "Projects_Done","Absent_Days","KPI_Score","Engagement",
                    "Overtime_Hrs","Perf_Num"]
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, ax=ax, mask=mask, annot=True, fmt=".2f",
                    cmap="RdYlGn", linewidths=0.4, linecolor=BORDER,
                    annot_kws={"size":7}, cbar_kws={"shrink":0.75})
        ax.set_title("Feature Correlation Matrix", fontsize=11,
                     fontweight="bold", pad=10)
        ax.tick_params(colors=MUTED, labelsize=7)
        fig.patch.set_facecolor(CHART_BG)
        ax.set_facecolor(CHART_BG)
        render(fig)

    with r3b:
        st.markdown("**🟤 Training Hours vs KPI Score**")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for perf, clr in [("High",GREEN),("Average",AMBER),("Low",ROSE)]:
            sub = df[df["Performance"] == perf]
            ax.scatter(sub["Training_Hours"], sub["KPI_Score"],
                       c=clr, label=perf, alpha=0.65, s=25, edgecolors="none")
        ax.set_xlabel("Training Hours")
        ax.set_ylabel("KPI Score")
        ax.set_title("Training vs KPI by Performance", fontsize=11,
                     fontweight="bold", pad=10)
        ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
        dark_axes(ax, fig)
        render(fig)

    # Row 4 ── Donut pie + Avg metrics bar
    r4a, r4b = st.columns(2)

    with r4a:
        st.markdown("**⚫ Education Level Split**")
        edu_cnt = df["Education"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.8))
        wedges, texts, autos = ax.pie(
            edu_cnt.values, labels=edu_cnt.index, autopct="%1.1f%%",
            colors=PALETTE[:len(edu_cnt)], startangle=130,
            pctdistance=0.82,
            wedgeprops=dict(width=0.55, edgecolor=CHART_BG, linewidth=2))
        for t in texts:  t.set_color(MUTED); t.set_fontsize(8)
        for a in autos:  a.set_color(TEXT);  a.set_fontsize(8); a.set_fontweight("bold")
        ax.set_title("Education Distribution", fontsize=11, fontweight="bold", pad=10)
        fig.patch.set_facecolor(CHART_BG)
        render(fig)

    with r4b:
        st.markdown("**📉 Avg Absent Days by Department**")
        dept_abs = (df.groupby("Department")["Absent_Days"]
                    .mean().sort_values(ascending=True))
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        clr_map = [ROSE if v > dept_abs.mean() else GREEN for v in dept_abs.values]
        ax.barh(dept_abs.index, dept_abs.values, color=clr_map,
                edgecolor="none", height=0.5)
        for i, v in enumerate(dept_abs.values):
            ax.text(v + 0.1, i, f"{v:.1f}", va="center",
                    color=TEXT, fontsize=8)
        ax.axvline(dept_abs.mean(), color=AMBER, linestyle="--",
                   linewidth=1.2, label=f"Avg: {dept_abs.mean():.1f}d")
        ax.set_xlabel("Avg Absent Days")
        ax.set_title("Absenteeism by Department", fontsize=11,
                     fontweight="bold", pad=10)
        ax.legend(fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT)
        dark_axes(ax, fig)
        render(fig)

    # ══════════════════════════════════════════════════════════════
    #  MODEL PERFORMANCE
    # ══════════════════════════════════════════════════════════════
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="sec-title">🤖 Model Performance</div>',
                unsafe_allow_html=True)

    ma, mb, mc, md = st.columns(4)
    for col, val, lbl, variant in [
        (ma, f"{acc*100:.1f}%",  "Test Accuracy",  ""),
        (mb, f"{f1*100:.1f}%",   "Weighted F1",    "amber"),
        (mc, f"{cv_sc*100:.1f}%","5-Fold CV Score", ""),
        (md, "Random Forest",    "Algorithm",       "amber"),
    ]:
        with col:
            cls = f"kpi-card kpi-card-{variant}" if variant else "kpi-card"
            st.markdown(f"""
            <div class="{cls}">
                <div class="kpi-val">{val}</div>
                <div class="kpi-label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("")
    cm_col, fi_col = st.columns(2)

    with cm_col:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(5, 3.8))
        lbl_names = ["Low","Average","High"]
        cm_df = pd.DataFrame(cm, index=lbl_names, columns=lbl_names)
        sns.heatmap(cm_df, ax=ax, annot=True, fmt="d", cmap="YlOrRd",
                    linewidths=0.5, linecolor=BORDER,
                    annot_kws={"size":11,"fontweight":"bold"},
                    cbar=False)
        ax.set_xlabel("Predicted", color=MUTED)
        ax.set_ylabel("Actual",    color=MUTED)
        ax.set_title("Confusion Matrix", fontsize=11, fontweight="bold", pad=10)
        ax.tick_params(colors=MUTED, labelsize=9)
        fig.patch.set_facecolor(CHART_BG)
        ax.set_facecolor(CHART_BG)
        render(fig)

    with fi_col:
        st.markdown("**Top 12 Feature Importances**")
        importances = clf.feature_importances_
        fi_series   = pd.Series(importances, index=feat_cols).sort_values(ascending=True).tail(12)
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        clrs_fi = [GREEN if v >= fi_series.median() else AMBER for v in fi_series.values]
        ax.barh(fi_series.index, fi_series.values, color=clrs_fi,
                edgecolor="none", height=0.55)
        ax.set_xlabel("Importance Score")
        ax.set_title("Feature Importance", fontsize=11, fontweight="bold", pad=10)
        dark_axes(ax, fig)
        render(fig)

    # ── Classification Report Table ──────────────────────────────
    with st.expander("📄 Full Classification Report"):
        rpt_df = pd.DataFrame(report).T.round(3).drop("support", axis=1, errors="ignore")
        st.dataframe(rpt_df, use_container_width=True)

    # ══════════════════════════════════════════════════════════════
    #  LIVE PREDICTION FORM
    # ══════════════════════════════════════════════════════════════
    if show_pred:
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown('<div class="sec-title">🎯 Live Performance Prediction</div>',
                    unsafe_allow_html=True)
        st.markdown(
            "<small style='color:#6b7280;'>Fill in employee details below "
            "and click Predict to get an AI-powered performance forecast.</small>",
            unsafe_allow_html=True
        )
        st.markdown("")

        p1, p2, p3 = st.columns(3)
        with p1:
            p_age  = st.slider("Age", 22, 58, 30)
            p_exp  = st.slider("Experience (years)", 0, 35, 5)
            p_sal  = st.number_input("Annual Salary (₹)", 30000, 200000, 60000, step=5000)
            p_dept = st.selectbox("Department", sorted(df_full["Department"].unique()))
        with p2:
            p_train  = st.slider("Training Hours", 5, 120, 40)
            p_proj   = st.slider("Projects Completed", 1, 25, 8)
            p_absent = st.slider("Absent Days", 0, 30, 5)
            p_level  = st.selectbox("Job Level", sorted(df_full["Job_Level"].unique()))
        with p3:
            p_kpi     = st.slider("KPI Score", 40.0, 100.0, 75.0, step=0.5)
            p_engage  = st.slider("Engagement (1-5)", 1.0, 5.0, 3.5, step=0.1)
            p_over    = st.slider("Overtime Hours", 0, 20, 5)
            p_gender  = st.selectbox("Gender",    sorted(df_full["Gender"].unique()))
            p_edu     = st.selectbox("Education", sorted(df_full["Education"].unique()))
            p_region  = st.selectbox("Region",    sorted(df_full["Region"].unique()))

        if st.button("🚀 Predict Performance", use_container_width=True):
            inp = {
                "Age": p_age, "Experience_Yrs": p_exp, "Salary": p_sal,
                "Training_Hours": p_train, "Projects_Done": p_proj,
                "Absent_Days": p_absent, "KPI_Score": p_kpi,
                "Engagement": p_engage, "Overtime_Hrs": p_over,
                "Tenure_Months": 12,
                "Gender_enc":     encoders["Gender"].transform([p_gender])[0],
                "Education_enc":  encoders["Education"].transform([p_edu])[0],
                "Department_enc": encoders["Department"].transform([p_dept])[0],
                "Job_Level_enc":  encoders["Job_Level"].transform([p_level])[0],
                "Region_enc":     encoders["Region"].transform([p_region])[0],
            }
            row    = pd.DataFrame([inp])[feat_cols]
            pred   = clf.predict(row)[0]
            proba  = clf.predict_proba(row)[0]
            labels = {0:"Low", 1:"Average", 2:"High"}
            pred_label = labels[pred]

            emoji  = {"High":"🌟","Average":"📈","Low":"⚠️"}[pred_label]
            clss   = {"High":"pred-high","Average":"pred-avg","Low":"pred-low"}[pred_label]
            clr    = {"High":GREEN,"Average":AMBER,"Low":ROSE}[pred_label]

            st.markdown(f"""
            <div class="{clss}" style="margin-top:1rem;">
                <div class="pred-title" style="color:{clr};">{emoji} {pred_label} Performer</div>
                <div class="pred-sub">Model confidence scores →
                    Low: {proba[0]*100:.1f}% &nbsp;|&nbsp;
                    Average: {proba[1]*100:.1f}% &nbsp;|&nbsp;
                    High: {proba[2]*100:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Probability bar chart
            st.markdown("")
            fig, ax = plt.subplots(figsize=(5, 1.8))
            ax.barh(list(labels.values()), proba*100,
                    color=[ROSE, AMBER, GREEN], edgecolor="none", height=0.45)
            for i, v in enumerate(proba*100):
                ax.text(v+0.5, i, f"{v:.1f}%", va="center",
                        color=TEXT, fontsize=9, fontweight="bold")
            ax.set_xlabel("Confidence (%)")
            ax.set_title("Prediction Probability", color=TEXT,
                         fontsize=10, fontweight="bold")
            dark_axes(ax, fig)
            render(fig)

    # ══════════════════════════════════════════════════════════════
    #  AUTO INSIGHTS
    # ══════════════════════════════════════════════════════════════
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="sec-title">💡 Auto-Generated HR Insights</div>',
                unsafe_allow_html=True)

    top_dept   = df.groupby("Department")["Perf_Num"].mean().idxmax()
    low_dept   = df.groupby("Department")["Perf_Num"].mean().idxmin()
    top_lv     = df.groupby("Job_Level")["KPI_Score"].mean().idxmax()
    corr_train = df["Training_Hours"].corr(df["KPI_Score"])
    hi_eng     = df[df["Performance"]=="High"]["Engagement"].mean()
    lo_eng     = df[df["Performance"]=="Low"]["Engagement"].mean()
    hi_abs     = df[df["Performance"]=="Low"]["Absent_Days"].mean()
    lo_abs     = df[df["Performance"]=="High"]["Absent_Days"].mean()

    insights = [
        f"🏢 **{top_dept}** has the highest average performance score — a benchmark department for HR to study and replicate.",
        f"⚠️ **{low_dept}** shows the lowest average performance. Targeted training and engagement programs are recommended.",
        f"📚 Training Hours & KPI Score have a **{corr_train:+.2f} correlation** — investing in employee learning directly boosts output.",
        f"🌟 High performers average **{hi_eng:.2f}/5 engagement** vs Low performers at **{lo_eng:.2f}/5** — engagement is a strong predictor.",
        f"📅 Low performers average **{hi_abs:.1f} absent days** vs High performers at **{lo_abs:.1f} days** — absenteeism is a key risk signal.",
        f"🎖️ **{top_lv}** level employees score highest on KPI — leadership investment correlates with output quality.",
        f"🤖 Random Forest model achieved **{acc*100:.1f}% accuracy** with {len(df_full)} training samples — ready for real HR deployment.",
        f"📊 {high_pct:.1f}% of the filtered workforce are High performers — use them as internal mentors to upskill Average performers.",
    ]

    for ins in insights:
        # Markdown bold workaround for custom HTML
        ins_html = ins.replace("**","<strong>",1)
        while "**" in ins_html:
            ins_html = ins_html.replace("**","</strong>",1)
        st.markdown(f'<div class="ins-box">{ins_html}</div>',
                    unsafe_allow_html=True)

    tags = ["RandomForest","HRAnalytics","PythonML","Streamlit","DataScience",
            "Pandas","Seaborn","FeatureEngineering","EDA","ScikitLearn"]
    st.markdown(" ".join([f'<span class="pill">{t}</span>' for t in tags]),
                unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════
    #  RAW DATA TABLE
    # ══════════════════════════════════════════════════════════════
    if show_raw:
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown('<div class="sec-title">📋 Raw Employee Data</div>',
                    unsafe_allow_html=True)
        show_cols = ["Employee_ID","Department","Job_Level","Gender",
                     "Experience_Yrs","Salary","KPI_Score","Training_Hours",
                     "Absent_Days","Engagement","Performance"]
        st.dataframe(df[show_cols].reset_index(drop=True),
                     use_container_width=True, height=380)
        st.caption(f"Showing {len(df):,} rows · {dupes} duplicate rows removed during cleaning.")

    # ── FOOTER ──────────────────────────────────────────────────
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("""
    <div class="footer">
        🏆 Employee Performance Predictor &nbsp;|&nbsp;
        Built with Python · Streamlit · Scikit-learn &nbsp;|&nbsp;
        Data Science Portfolio Project 
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
