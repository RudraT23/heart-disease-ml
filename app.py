import os
from math import sqrt
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import streamlit as st

import ml_engine as eng

st.set_page_config(
    page_title="Heart Disease ML · Spatial Analytics Lab",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# SPATIAL UI DESIGN SYSTEM (Translucent Glass, Hairline Luminance, Depth)
# ---------------------------------------------------------------------------
SPATIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-canvas: radial-gradient(circle at 12% 10%, #E7F0F9 0%, #EEF2F7 42%, #E5EBF3 100%);
    --glass-surface: rgba(255, 255, 255, 0.72);
    --glass-elevated: rgba(255, 255, 255, 0.86);
    --glass-border: rgba(255, 255, 255, 0.85);
    --glass-stroke: rgba(15, 23, 42, 0.08);
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --accent-blue: #0A84FF;
    --accent-teal: #14B8A6;
    --accent-coral: #EF4444;
    --shadow-spatial: 0 18px 42px -14px rgba(15, 23, 42, 0.10), 0 2px 8px -2px rgba(15, 23, 42, 0.04);
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg-canvas) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-primary);
}

[data-testid="stHeader"] {
    background: rgba(238, 242, 247, 0.55) !important;
    backdrop-filter: blur(18px) !important;
    -webkit-backdrop-filter: blur(18px) !important;
}

/* Spatial Frosted Sidebar */
[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.64) !important;
    backdrop-filter: blur(26px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(26px) saturate(160%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.9) !important;
    box-shadow: 8px 0 32px -12px rgba(15, 23, 42, 0.08) !important;
}

/* Spatial Glass Card */
.spatial-card {
    background: var(--glass-surface);
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    border: 1px solid var(--glass-border);
    outline: 1px solid var(--glass-stroke);
    border-radius: 22px;
    padding: 1.25rem 1.45rem;
    margin-bottom: 1rem;
    box-shadow: var(--shadow-spatial);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.spatial-hero {
    background: linear-gradient(135deg, rgba(255,255,255,0.86) 0%, rgba(240,247,255,0.74) 100%);
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid rgba(255, 255, 255, 0.95);
    outline: 1px solid rgba(10, 132, 255, 0.14);
    border-radius: 26px;
    padding: 1.4rem 1.75rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 22px 48px -16px rgba(10, 132, 255, 0.14);
}

.spatial-pill {
    display: inline-block;
    padding: 0.28rem 0.78rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    background: rgba(10, 132, 255, 0.11);
    color: #0066CC;
    border: 1px solid rgba(10, 132, 255, 0.22);
    margin-right: 0.4rem;
}

.spatial-pill-green {
    background: rgba(20, 184, 166, 0.12);
    color: #0F766E;
    border: 1px solid rgba(20, 184, 166, 0.25);
}

.spatial-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #0F172A;
    margin: 0.35rem 0 0.2rem 0;
}

.spatial-sub {
    font-size: 0.92rem;
    color: #475569;
    margin: 0;
}

/* Spatial Metric Tiles */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.76) !important;
    backdrop-filter: blur(18px) !important;
    border: 1px solid rgba(255, 255, 255, 0.92) !important;
    outline: 1px solid rgba(15, 23, 42, 0.06) !important;
    border-radius: 18px !important;
    padding: 0.85rem 1rem !important;
    box-shadow: 0 10px 26px -12px rgba(15, 23, 42, 0.10) !important;
}

/* Spatial Floating Pill Tabs */
div[data-baseweb="tab-list"] {
    background: rgba(255, 255, 255, 0.62) !important;
    backdrop-filter: blur(18px) !important;
    border: 1px solid rgba(255, 255, 255, 0.9) !important;
    outline: 1px solid rgba(15, 23, 42, 0.07) !important;
    border-radius: 999px !important;
    padding: 0.32rem !important;
    gap: 0.35rem !important;
    box-shadow: 0 10px 28px -12px rgba(15, 23, 42, 0.09) !important;
}

button[data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 0.45rem 1.1rem !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    color: #334155 !important;
    border: none !important;
    transition: all 0.18s ease !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: #FFFFFF !important;
    color: #0066CC !important;
    box-shadow: 0 4px 14px rgba(10, 132, 255, 0.18) !important;
}

div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {
    display: none !important;
}

/* Code & Path Block */
.path-box {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    background: rgba(15, 23, 42, 0.04);
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 14px;
    padding: 0.75rem 1rem;
    color: #0F172A;
    margin-bottom: 0.5rem;
}

[data-testid="stMetric"] *,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] div,
[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #0F172A !important;
}
div[data-baseweb="tab-list"] {
    background: rgba(255, 255, 255, 0.78) !important;
    border: 1px solid rgba(15, 23, 42, 0.12) !important;
}
button[data-baseweb="tab"] p,
button[data-baseweb="tab"] span {
    color: #334155 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: #FFFFFF !important;
    box-shadow: 0 4px 14px rgba(10, 132, 255, 0.22) !important;
}
button[data-baseweb="tab"][aria-selected="true"] p,
button[data-baseweb="tab"][aria-selected="true"] span {
    color: #0066CC !important;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] {
    background-color: rgba(255, 255, 255, 0.88) !important;
    color: #0F172A !important;
    border: 1px solid rgba(15, 23, 42, 0.14) !important;
    border-radius: 14px !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] div,
input {
    color: #0F172A !important;
}
</style>

"""
st.markdown(SPATIAL_CSS, unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": "#F8FAFC",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "font.sans-serif": "DejaVu Sans",
    "font.size": 9.5
})


@st.cache_resource(show_spinner="Initializing 100% Pure-Python ML Engine...")
def get_pipeline_state():
    return eng.run_full_pipeline("data/processed.cleveland.data")


def render_spatial_card(title, subtitle, tag=None):
    tag_html = f'<span class="spatial-pill">{tag}</span>' if tag else ""
    html = (
        f'<div class="spatial-card">{tag_html}'
        f'<div style="font-size:1.1rem;font-weight:700;color:#0F172A;margin-top:0.2rem;">{title}</div>'
        f'<div style="font-size:0.88rem;color:#475569;margin-top:0.2rem;">{subtitle}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def blend_hex(c1, c2, frac):
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    return "#{:02X}{:02X}{:02X}".format(
        round(r1 + (r2 - r1) * frac),
        round(g1 + (g2 - g1) * frac),
        round(b1 + (b2 - b1) * frac)
    )


state = get_pipeline_state()

# ---------------------------------------------------------------------------
# SIDEBAR: SPATIAL NAVIGATION
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.4rem 0 0.8rem 0;">
            <span class="spatial-pill">ZERO-SKLEARN · PURE PYTHON</span>
            <div style="font-size:1.25rem;font-weight:700;color:#0F172A;margin-top:0.45rem;">
                🫀 Heart Disease ML
            </div>
            <div style="font-size:0.82rem;color:#475569;">
                Pure-Python ML ? Spatial Lab
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    workspace_mode = st.radio(
        "Workspace View",
        ["📅 Milestone Timeline Explorer", "🩺 Live Clinical Risk Simulator"],
        index=0
    )

    st.markdown("---")
    if workspace_mode == "📅 Milestone Timeline Explorer":
        date_options = [f"{item['date']}  ({item['phase'].split('·')[0].strip()})" for item in eng.DATE_CATALOG]
        selected_idx = st.selectbox(
            "Select Pipeline Milestone Date",
            range(len(date_options)),
            format_func=lambda i: date_options[i]
        )
        selected_entry = eng.DATE_CATALOG[selected_idx]

        st.markdown(
            f"""
            <div class="spatial-card" style="padding:0.95rem 1.05rem;">
                <div style="font-size:0.74rem;font-weight:700;color:#0066CC;text-transform:uppercase;">
                    {selected_entry['phase']}
                </div>
                <div style="font-size:0.82rem;color:#334155;margin-top:0.45rem;line-height:1.45;">
                    • {selected_entry['tasks'][0]}<br>
                    • {selected_entry['tasks'][1]}<br>
                    • {selected_entry['tasks'][2]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        """
        <div style="font-size:0.78rem;color:#64748B;line-height:1.5;">
            <b>Constraints Honored:</b><br>
            ✓ No Pandas / Scikit-Learn / Seaborn<br>
            ✓ Manual Math, Stats, Trees & Boosting<br>
            ✓ Full End-to-End Pipeline Interactive
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------------------------------------------------------------------
# HERO BANNER
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="spatial-hero">
        <span class="spatial-pill">HEART DISEASE ML LAB</span>
        <span class="spatial-pill spatial-pill-green">END-TO-END FROM-SCRATCH PIPELINE</span>
        <div class="spatial-title">Heart Disease Prediction — From-Scratch Machine Learning Lab</div>
        <p class="spatial-sub">
            Interactive spatial showcase of every data ingestion, statistical test, custom Matplotlib visualization,
            and from-scratch classifier (Logistic Regression, Decision Tree, Random Forest & XGBoost) built without external ML libraries.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------------------------
# MODE 1: MILESTONE TIMELINE EXPLORER
# ---------------------------------------------------------------------------
if workspace_mode == "📅 Milestone Timeline Explorer":
    entry = eng.DATE_CATALOG[selected_idx]
    st.markdown(
        f"### 📅 {entry['date']} — {entry['phase']}"
    )
    tab1, tab2, tab3 = st.tabs(entry["tasks"])

    # =======================================================================
    # DATE 1: 24 AUG 2026
    # =======================================================================
    if entry["date"] == "24 Aug 2026":
        with tab1:
            render_spatial_card(
                "Manual CSV Loader, Delimiter Parser, Pagination & Sorting",
                "Parsed data/processed.cleveland.data line-by-line without Pandas, converting '?' to None and multi-class target (1-4) into binary diagnosis."
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Patient Rows", len(state["raw_rows"]))
            c2.metric("Clinical Features", len(eng.COLUMN_NAMES) - 1)
            c3.metric("Healthy (0)", sum(1 for r in state["raw_rows"] if r["target"] == 0))
            c4.metric("Heart Disease (1)", sum(1 for r in state["raw_rows"] if r["target"] == 1))

            ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 1, 1, 1])
            sort_col = ctrl1.selectbox("Sort Dataset By Column", ["None"] + eng.COLUMN_NAMES, index=1)
            sort_desc = ctrl2.toggle("Descending Order", value=False)
            page_sz = ctrl3.selectbox("Rows Per Page", [10, 15, 25, 50], index=0)
            max_pg = (len(state["raw_rows"]) + page_sz - 1) // page_sz
            page_no = ctrl4.number_input("Page", min_value=1, max_value=max_pg, value=1)

            page_rows, total_r = eng.get_sorted_paginated_rows(
                state["raw_rows"],
                page=int(page_no),
                page_size=int(page_sz),
                sort_by=None if sort_col == "None" else sort_col,
                reverse=sort_desc
            )
            st.caption(f"Showing page {page_no} of {max_pg} ({total_r} total records)")
            st.dataframe(page_rows, use_container_width=True, hide_index=True)

        with tab2:
            render_spatial_card(
                "Manual Summary Statistics (Mean, Median, Mode, Min, Max, Sample Std)",
                "Computed purely via custom loops and sorting without NumPy/Pandas statistical helpers."
            )
            stats_table = []
            for feat in eng.NUMERIC_FEATURES:
                vals = eng.get_column_values(state["raw_rows"], feat)
                stats_table.append({
                    "Feature": feat,
                    "Count": len(vals),
                    "Mean": round(eng.calc_mean(vals), 2),
                    "Median": round(eng.calc_median(vals), 2),
                    "Mode": round(eng.calc_mode(vals), 2),
                    "Min": round(eng.calc_min(vals), 2),
                    "Max": round(eng.calc_max(vals), 2),
                    "Sample Std": round(eng.calc_std(vals), 2)
                })
            st.dataframe(stats_table, use_container_width=True, hide_index=True)

        with tab3:
            render_spatial_card(
                "Manual Missing Value Detection & Imputation Justification",
                "Detected missing entries ('?') via explicit iteration and compared Mean vs Median vs Mode imputation across discrete clinical columns."
            )
            miss_rows = []
            for col in eng.COLUMN_NAMES:
                mc = sum(1 for r in state["raw_rows"] if r[col] is None)
                if mc > 0:
                    vals = eng.get_column_values(state["raw_rows"], col)
                    miss_rows.append({
                        "Column": col,
                        "Missing Count": mc,
                        "Missing %": f"{mc / len(state['raw_rows']) * 100:.2f}%",
                        "Mean (Fractional)": round(eng.calc_mean(vals), 4),
                        "Median (Discrete)": eng.calc_median(vals),
                        "Mode (Discrete)": eng.calc_mode(vals),
                        "Chosen Strategy": "Median (0.0)" if col == "ca" else "Mode (3.0)"
                    })
            st.dataframe(miss_rows, use_container_width=True, hide_index=True)
            st.info(
                "**Imputation Report:** `ca` represents discrete major vessels (0–3) and `thal` represents discrete defect categories (3, 6, 7). "
                "Mean imputation produces invalid fractional codes (`0.6722` and `4.7342`). Median (`0.0`) for `ca` and Mode (`3.0`) for `thal` preserve valid clinical states with 0 remaining missing values."
            )

    # =======================================================================
    # DATE 2: 25 AUG 2026
    # =======================================================================
    elif entry["date"] == "25 Aug 2026":
        with tab1:
            render_spatial_card(
                "Custom Row-by-Row Duplicate Detection & Removal",
                "Verified exact dictionary equality across all 14 attributes without DataFrame.drop_duplicates()."
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows Before Check", len(state["clean_rows"]))
            c2.metric("Unique Rows Retained", len(state["unique_rows"]))
            c3.metric("Duplicates Removed", len(state["clean_rows"]) - len(state["unique_rows"]))

            st.markdown("**Synthetic Verification Test (2 identical records + 1 distinct record):**")
            test_dup = [
                {"age": 52.0, "sex": 1.0, "target": 0},
                {"age": 52.0, "sex": 1.0, "target": 0},
                {"age": 60.0, "sex": 0.0, "target": 1}
            ]
            deduped = eng.remove_duplicate_rows(test_dup)
            st.write(f"Input rows: `{len(test_dup)}` → Output unique rows: `{len(deduped)}`")
            st.dataframe(deduped, use_container_width=True, hide_index=True)

        with tab2:
            render_spatial_card(
                "Raw Matplotlib Numerical Distributions & Diagnosis Comparison",
                "Manual bin-edge computation and frequency counting with Mean & Median callout annotations."
            )
            bin_cnt = st.slider("Number of Manual Histogram Bins", 6, 18, 10)
            fig, axes = plt.subplots(2, 3, figsize=(14, 7.8))
            colors = ["#0A84FF", "#F97316", "#14B8A6", "#8B5CF6", "#EF4444"]
            for idx, feat in enumerate(eng.NUMERIC_FEATURES):
                ax = axes[idx // 3][idx % 3]
                vals = eng.get_column_values(state["unique_rows"], feat)
                lo, hi = eng.calc_min(vals), eng.calc_max(vals)
                bw = (hi - lo) / bin_cnt if hi > lo else 1.0
                edges = [lo + i * bw for i in range(bin_cnt + 1)]
                freqs = [0] * bin_cnt
                for v in vals:
                    b = min(int((v - lo) / bw), bin_cnt - 1)
                    freqs[b] += 1
                centers = [(edges[i] + edges[i + 1]) / 2 for i in range(bin_cnt)]
                ax.bar(centers, freqs, width=bw * 0.82, color=colors[idx], edgecolor="#1E293B", linewidth=0.5)
                ax.axvline(eng.calc_mean(vals), color="#DC2626", linestyle="--", linewidth=1.6, label="Mean")
                ax.axvline(eng.calc_median(vals), color="#1D4ED8", linestyle=":", linewidth=1.8, label="Median")
                ax.set_title(feat.upper(), fontweight="bold")
                ax.set_ylabel("Patients")
                ax.grid(axis="y", color="#E2E8F0", linewidth=0.6)
                ax.legend(frameon=False, fontsize=8)
            axes[1][2].axis("off")
            fig.tight_layout()
            st.pyplot(fig)

        with tab3:
            render_spatial_card(
                "Manual Categorical Mapping with Dynamic Unseen Category Handling",
                "Maps clinical codes into zero-indexed integers and safely routes unseen future values to -1 while logging anomalies."
            )
            test_val = st.number_input("Test Unseen Chest Pain ('cp') Code", value=9.0, step=1.0)
            probe_row = state["unique_rows"][0].copy()
            probe_row["cp"] = float(test_val)
            enc_probe, unseen_log = eng.encode_categorical_columns([probe_row], eng.CATEGORY_MAPS)
            st.write(f"Encoded `cp={test_val}` → **`{enc_probe[0]['cp']}`** | Unseen Log: `{unseen_log}`")
            st.dataframe(state["encoded_rows"][:10], use_container_width=True, hide_index=True)

    # =======================================================================
    # DATE 3: 26 AUG 2026
    # =======================================================================
    elif entry["date"] == "26 Aug 2026":
        with tab1:
            render_spatial_card(
                "Domain-Driven 'risk_factor' Feature Engineering (chol & thalach)",
                "Combines normalized cholesterol-to-heart-rate ratio (25%), physiological interaction term (25%), and weighted percentile rank (50%)."
            )
            r0 = [r["risk_factor"] for r in state["featured_rows"] if r["target"] == 0]
            r1 = [r["risk_factor"] for r in state["featured_rows"] if r["target"] == 1]
            c1, c2 = st.columns(2)
            c1.metric("No Disease Mean Risk Factor", f"{eng.calc_mean(r0):.2f}", f"Median: {eng.calc_median(r0):.2f}")
            c2.metric("Heart Disease Mean Risk Factor", f"{eng.calc_mean(r1):.2f}", f"Median: {eng.calc_median(r1):.2f}")

            rf_fig, rf_ax = plt.subplots(figsize=(9, 3.8))
            rf_ax.hist(r0, bins=14, alpha=0.65, color="#0A84FF", label="No Disease (0)")
            rf_ax.hist(r1, bins=14, alpha=0.65, color="#EF4444", label="Heart Disease (1)")
            rf_ax.set_title("Engineered 'risk_factor' Separation by Diagnosis")
            rf_ax.set_xlabel("Composite Risk Factor Score (0–100)")
            rf_ax.set_ylabel("Patient Count")
            rf_ax.legend(frameon=False)
            rf_ax.grid(axis="y", color="#E2E8F0")
            rf_fig.tight_layout()
            st.pyplot(rf_fig)

        with tab2:
            render_spatial_card(
                "Dynamic One-Hot Encoding (Auto-Adapts to Unseen Future Categories)",
                "Expands multi-class categorical columns (cp, restecg, slope, thal) and backfills new columns with 0 if an unseen category arrives."
            )
            sample_a = state["featured_rows"][0].copy()
            sample_b = state["featured_rows"][1].copy()
            sample_b["cp"] = 9.0
            oh_demo, _, created_demo = eng.transform_one_hot([sample_a, sample_b], state["known_cats"])
            st.success(f"Dynamic Unseen Category Test: Created new column `{created_demo}` on the fly and backfilled prior rows with `0`.")
            st.dataframe(state["onehot_rows"][:8], use_container_width=True, hide_index=True)

        with tab3:
            render_spatial_card(
                "Manual Normalization & Standardization (Z-Score vs Min-Max vs Robust)",
                "Compares scaling sensitivity on skewed clinical variables (`chol`, `oldpeak`). Robust scaling uses Median & IQR."
            )
            scaler_choice = st.selectbox("Inspect Scaled Dataset", ["Robust Scaling (Median / IQR)", "Z-Score Standardization", "Min-Max Normalization"])
            chosen_rows = (
                state["robust_rows"] if "Robust" in scaler_choice
                else (state["zscore_rows"] if "Z-Score" in scaler_choice else state["minmax_rows"])
            )
            comp_rows = []
            for f in eng.SCALE_FEATURES:
                raw_v = eng.get_column_values(state["onehot_rows"], f)
                z_v = eng.get_column_values(state["zscore_rows"], f)
                mm_v = eng.get_column_values(state["minmax_rows"], f)
                rb_v = eng.get_column_values(state["robust_rows"], f)
                comp_rows.append({
                    "Feature": f,
                    "Raw Range": f"{eng.calc_min(raw_v):.1f} .. {eng.calc_max(raw_v):.1f}",
                    "Z-Score Range": f"{eng.calc_min(z_v):.2f} .. {eng.calc_max(z_v):.2f}",
                    "Min-Max Range": f"{eng.calc_min(mm_v):.2f} .. {eng.calc_max(mm_v):.2f}",
                    "Robust Range": f"{eng.calc_min(rb_v):.2f} .. {eng.calc_max(rb_v):.2f}"
                })
            st.dataframe(comp_rows, use_container_width=True, hide_index=True)
            st.dataframe(chosen_rows[:8], use_container_width=True, hide_index=True)

    # =======================================================================
    # DATE 4: 27 AUG 2026
    # =======================================================================
    elif entry["date"] == "27 Aug 2026":
        with tab1:
            render_spatial_card(
                "Manual Quartiles, IQR Fences & Raw Rectangle Boxplots",
                "Drawn strictly using Matplotlib Rectangle patches and line primitives without plt.boxplot()."
            )
            bp_fig, bp_axes = plt.subplots(1, 5, figsize=(15, 4.2))
            for idx, feat in enumerate(eng.NUMERIC_FEATURES):
                vals = eng.get_column_values(state["unique_rows"], feat)
                q1, med, q3 = eng.calc_quartile(vals, 25), eng.calc_median(vals), eng.calc_quartile(vals, 75)
                iqr = q3 - q1
                lf, uf = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                non_out = [v for v in vals if lf <= v <= uf]
                outs = [v for v in vals if v < lf or v > uf]
                lw, uw = eng.calc_min(non_out), eng.calc_max(non_out)
                ax = bp_axes[idx]
                ax.add_patch(Rectangle((0.7, q1), 0.6, q3 - q1, facecolor="#7DD3FC", edgecolor="#0369A1", linewidth=1.4))
                ax.plot([0.7, 1.3], [med, med], color="#DC2626", linewidth=2)
                ax.plot([1.0, 1.0], [lw, q1], color="#0369A1", linewidth=1.3)
                ax.plot([1.0, 1.0], [q3, uw], color="#0369A1", linewidth=1.3)
                ax.plot([0.85, 1.15], [lw, lw], color="#0369A1", linewidth=1.3)
                ax.plot([0.85, 1.15], [uw, uw], color="#0369A1", linewidth=1.3)
                if outs:
                    ax.scatter([1.0] * len(outs), outs, color="#EF4444", s=28, zorder=4)
                ax.set_xlim(0.5, 1.5)
                ax.set_xticks([])
                ax.set_title(f"{feat}\n({len(outs)} outliers)", fontsize=9.5, fontweight="bold")
                ax.grid(axis="y", color="#E2E8F0")
            bp_fig.tight_layout()
            st.pyplot(bp_fig)

        with tab2:
            render_spatial_card(
                "Custom Manual Histograms with Percentage & Relative Density",
                "Manual bin intervals with peak percentage callouts across clinical features and engineered risk_factor."
            )
            sel_h_feat = st.selectbox("Select Feature for Detailed Manual Histogram", ["age", "trestbps", "chol", "thalach", "oldpeak", "risk_factor"])
            h_vals = eng.get_column_values(state["featured_rows"], sel_h_feat)
            n_b = st.slider("Bin Resolution", 8, 16, 12)
            lo, hi = eng.calc_min(h_vals), eng.calc_max(h_vals)
            bw = (hi - lo) / n_b
            edges = [lo + i * bw for i in range(n_b + 1)]
            freqs = [0] * n_b
            for v in h_vals:
                freqs[min(int((v - lo) / bw), n_b - 1)] += 1
            pcts = [f / len(h_vals) * 100 for f in freqs]
            hf, ha = plt.subplots(figsize=(9.5, 3.8))
            ha.bar(edges[:-1], pcts, width=bw, align="edge", color="#0A84FF", edgecolor="#FFFFFF")
            ha.set_title(f"Manual Percentage Histogram: {sel_h_feat}")
            ha.set_xlabel("Clinical Value Range")
            ha.set_ylabel("Patients in Bin (%)")
            ha.grid(axis="y", color="#E2E8F0")
            hf.tight_layout()
            st.pyplot(hf)

        with tab3:
            render_spatial_card(
                "Manual CSV Serialization & Storage Efficiency",
                "Strips trailing decimal zeros and writes UTF-8 CSV directly via Python file streams without DataFrame overhead."
            )
            csv_p = "data/processed_heart_27aug.csv"
            if os.path.exists(csv_p):
                sz = os.path.getsize(csv_p)
                st.metric("Exported File Size (data/processed_heart_27aug.csv)", f"{sz:,} bytes", "303 rows × 23 columns")
                with open(csv_p, "r", encoding="utf-8") as f:
                    preview = [f.readline().strip() for _ in range(6)]
                st.code("\n".join(preview), language="csv")

    # =======================================================================
    # DATE 5: 22 OCT 2026
    # =======================================================================
    elif entry["date"] == "22 Oct 2026":
        with tab1:
            render_spatial_card(
                "Dynamic Correlated Pair Selection & OLS Trendline Scatter Plots",
                "Computes Pearson correlation coefficients manually and plots pairs exceeding |r| >= threshold with ordinary least squares regression lines."
            )
            r_thresh = st.slider("Correlation Threshold |r|", 0.15, 0.50, 0.25, 0.05)
            c_feats = ["age", "trestbps", "chol", "thalach", "oldpeak", "risk_factor"]
            pairs = []
            for i in range(len(c_feats)):
                for j in range(i + 1, len(c_feats)):
                    xv = eng.get_column_values(state["featured_rows"], c_feats[i])
                    yv = eng.get_column_values(state["featured_rows"], c_feats[j])
                    r = eng.calc_pearson_corr(xv, yv)
                    if abs(r) >= r_thresh:
                        pairs.append((c_feats[i], c_feats[j], r))
            pairs.sort(key=lambda x: abs(x[2]), reverse=True)
            if not pairs:
                st.warning("No pairs exceed the selected threshold.")
            else:
                cols_n = 2
                rows_n = (len(pairs) + 1) // 2
                pf, pax = plt.subplots(rows_n, cols_n, figsize=(12, 3.8 * rows_n), squeeze=False)
                for idx, (xf, yf, r_val) in enumerate(pairs):
                    ax = pax[idx // 2][idx % 2]
                    xv = eng.get_column_values(state["featured_rows"], xf)
                    yv = eng.get_column_values(state["featured_rows"], yf)
                    slp, icp = eng.calc_ols_line(xv, yv)
                    x0, x1 = eng.calc_min(xv), eng.calc_max(xv)
                    ax.scatter(xv, yv, color="#0A84FF", alpha=0.55, s=18)
                    ax.plot([x0, x1], [slp * x0 + icp, slp * x1 + icp], color="#EF4444", linewidth=2)
                    ax.set_title(f"{xf} vs {yf} (r = {r_val:.2f})", fontweight="bold")
                    ax.grid(color="#E2E8F0", linewidth=0.6)
                for k in range(len(pairs), rows_n * cols_n):
                    pax[k // 2][k % 2].axis("off")
                pf.tight_layout()
                st.pyplot(pf)

        with tab2:
            render_spatial_card(
                "Manual Missing-Value Grid Heatmap (Raw Patch Matrix)",
                "Visualizes the exact raw rows containing '?' missing values with +/-2 surrounding context rows."
            )
            miss_idx = [i for i, r in enumerate(state["raw_rows"]) if any(r[c] is None for c in eng.COLUMN_NAMES)]
            ctx_idx = sorted({j for i in miss_idx for j in range(max(0, i - 2), min(len(state["raw_rows"]), i + 3))})
            col_miss = {c: sum(1 for r in state["raw_rows"] if r[c] is None) for c in eng.COLUMN_NAMES}

            hf, ha = plt.subplots(figsize=(13, max(4.5, len(ctx_idx) * 0.3)))
            for ri, src_i in enumerate(ctx_idx):
                for ci, col in enumerate(eng.COLUMN_NAMES):
                    if state["raw_rows"][src_i][col] is None:
                        fc = "#EF4444"
                    elif col_miss[col] > 0:
                        fc = "#F59E0B"
                    else:
                        fc = "#E2E8F0"
                    ha.add_patch(Rectangle((ci, ri), 1, 1, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.8))
            ha.set_xlim(0, len(eng.COLUMN_NAMES))
            ha.set_ylim(0, len(ctx_idx))
            ha.invert_yaxis()
            ha.set_xticks([i + 0.5 for i in range(len(eng.COLUMN_NAMES))])
            ha.set_xticklabels(eng.COLUMN_NAMES, rotation=40, ha="right")
            ha.set_yticks([i + 0.5 for i in range(len(ctx_idx))])
            ha.set_yticklabels([str(i + 1) for i in ctx_idx])
            ha.set_title("Missingness Context Map (Red = Missing Cell, Amber = Affected Column)")
            hf.tight_layout()
            st.pyplot(hf)

        with tab3:
            render_spatial_card(
                "Dynamic Categorical Bar Charts via Raw Rectangle Primitives",
                "Auto-scales bar widths based on category cardinality and annotates exact counts and group shares."
            )
            cat_col = st.selectbox("Select Categorical Feature", ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"], index=1)
            counts = {}
            for r in state["unique_rows"]:
                counts[r[cat_col]] = counts.get(r[cat_col], 0) + 1
            cats = sorted(counts.keys())
            tot = sum(counts.values())
            palette = ["#0A84FF", "#F97316", "#14B8A6", "#8B5CF6", "#EF4444"]
            cf, ca = plt.subplots(figsize=(8.5, 4.0))
            bw = min(0.6, 2.0 / len(cats))
            for idx, c in enumerate(cats):
                cnt = counts[c]
                ca.add_patch(Rectangle((idx - bw / 2, 0), bw, cnt, facecolor=palette[idx % len(palette)], edgecolor="#FFFFFF"))
                ca.text(idx, cnt + max(counts.values()) * 0.03, f"{cnt} ({cnt / tot * 100:.1f}%)", ha="center", fontsize=9, fontweight="bold")
            ca.set_xlim(-0.6, len(cats) - 0.4)
            ca.set_ylim(0, max(counts.values()) * 1.2)
            ca.set_xticks(range(len(cats)))
            ca.set_xticklabels([eng.CLINICAL_LABELS[cat_col].get(c, str(c)) for c in cats])
            ca.set_ylabel("Patient Count")
            ca.set_title(f"Category Distribution: {cat_col.upper()}")
            ca.grid(axis="y", color="#E2E8F0")
            cf.tight_layout()
            st.pyplot(cf)

    # =======================================================================
    # DATE 6: 26 OCT 2026
    # =======================================================================
    elif entry["date"] == "26 Oct 2026":
        with tab1:
            render_spatial_card(
                "Manual Gaussian Kernel Density Estimation (KDE) Violin Plots",
                "Computes Silverman bandwidth and Gaussian kernel densities from scratch with embedded IQR & Median markers."
            )
            vf, vaxes = plt.subplots(1, 5, figsize=(15, 4.2))
            for idx, feat in enumerate(eng.NUMERIC_FEATURES):
                ax = vaxes[idx]
                all_v = eng.get_column_values(state["unique_rows"], feat)
                bw = 1.06 * eng.calc_std(all_v) * (len(all_v) ** (-0.2))
                g0, g1 = eng.calc_min(all_v) - 2.5 * bw, eng.calc_max(all_v) + 2.5 * bw
                grid = [g0 + (g1 - g0) * k / 79 for k in range(80)]
                for tv, pos, col in [(0, 0.8, "#0A84FF"), (1, 1.8, "#EF4444")]:
                    gv = [r[feat] for r in state["unique_rows"] if r["target"] == tv]
                    dens = eng.calc_gaussian_kde(gv, grid)
                    md = eng.calc_max(dens) or 1.0
                    hw = [d / md * 0.35 for d in dens]
                    ax.fill_betweenx(grid, [pos - w for w in hw], [pos + w for w in hw], color=col, alpha=0.55)
                    q1, med, q3 = eng.calc_quartile(gv, 25), eng.calc_median(gv), eng.calc_quartile(gv, 75)
                    ax.plot([pos, pos], [q1, q3], color="#0F172A", linewidth=4)
                    ax.scatter([pos], [med], color="#FFFFFF", edgecolor="#0F172A", s=30, zorder=5)
                ax.set_xticks([0.8, 1.8])
                ax.set_xticklabels(["No", "Yes"])
                ax.set_title(feat, fontweight="bold")
                ax.grid(axis="y", color="#E2E8F0")
            vf.tight_layout()
            st.pyplot(vf)

        with tab2:
            render_spatial_card(
                "Multi-Attribute Dynamic Scatter Explorer (Size = Age, Color = Diagnosis)",
                "Encodes 4 clinical dimensions simultaneously in a single custom scatter projection."
            )
            sc1, sc2 = st.columns(2)
            x_ax = sc1.selectbox("X-Axis Feature", ["chol", "age", "trestbps", "oldpeak"], index=0)
            y_ax = sc2.selectbox("Y-Axis Feature", ["thalach", "risk_factor", "oldpeak", "chol"], index=0)
            xv = [r[x_ax] for r in state["featured_rows"]]
            yv = [r[y_ax] for r in state["featured_rows"]]
            ages = [r["age"] for r in state["featured_rows"]]
            amin, amax = eng.calc_min(ages), eng.calc_max(ages)
            sizes = [25 + (a - amin) / (amax - amin) * 155 for a in ages]
            cols = ["#EF4444" if r["target"] == 1 else "#0A84FF" for r in state["featured_rows"]]
            sf, sa = plt.subplots(figsize=(9.5, 4.3))
            sa.scatter(xv, yv, s=sizes, c=cols, alpha=0.62, edgecolors="#FFFFFF", linewidth=0.5)
            sa.set_title(f"{x_ax} vs {y_ax} (r = {eng.calc_pearson_corr(xv, yv):.2f} | Bubble Size = Age)")
            sa.set_xlabel(x_ax)
            sa.set_ylabel(y_ax)
            sa.grid(color="#E2E8F0")
            sf.tight_layout()
            st.pyplot(sf)

        with tab3:
            render_spatial_card(
                "Manual Pearson Correlation Heatmap Matrix",
                "Constructed with custom RGB color interpolation and Rectangle patches without sns.heatmap()."
            )
            m_feats = ["age", "trestbps", "chol", "thalach", "oldpeak", "risk_factor", "target"]
            n_m = len(m_feats)
            hm_f, hm_a = plt.subplots(figsize=(7.5, 6.2))
            for ri in range(n_m):
                for ci in range(n_m):
                    r_val = eng.calc_pearson_corr(
                        eng.get_column_values(state["featured_rows"], m_feats[ri]),
                        eng.get_column_values(state["featured_rows"], m_feats[ci])
                    )
                    fill = blend_hex("#1D4ED8", "#F8FAFC", r_val + 1) if r_val <= 0 else blend_hex("#F8FAFC", "#DC2626", r_val)
                    dr = n_m - ri - 1
                    hm_a.add_patch(Rectangle((ci, dr), 1, 1, facecolor=fill, edgecolor="#FFFFFF", linewidth=1.2))
                    hm_a.text(ci + 0.5, dr + 0.5, f"{r_val:.2f}", ha="center", va="center", color="#FFFFFF" if abs(r_val) > 0.55 else "#0F172A", fontsize=9)
            hm_a.set_xlim(0, n_m)
            hm_a.set_ylim(0, n_m)
            hm_a.set_xticks([i + 0.5 for i in range(n_m)])
            hm_a.set_xticklabels(m_feats, rotation=35, ha="right")
            hm_a.set_yticks([i + 0.5 for i in range(n_m)])
            hm_a.set_yticklabels(list(reversed(m_feats)))
            hm_a.set_title("Manual Correlation Matrix")
            hm_f.tight_layout()
            st.pyplot(hm_f)

    # =======================================================================
    # DATE 7: 27 OCT 2026
    # =======================================================================
    elif entry["date"] == "27 Oct 2026":
        with tab1:
            render_spatial_card(
                "Dual-Rule Anomaly Detection (IQR Fences vs |Z-Score| > 3)",
                "Identifies mild distribution tails (IQR-only) versus extreme 3-sigma outliers (IQR + Z-score overlap)."
            )
            out_tbl = []
            for f in eng.NUMERIC_FEATURES:
                vals = eng.get_column_values(state["unique_rows"], f)
                q1, q3 = eng.calc_quartile(vals, 25), eng.calc_quartile(vals, 75)
                iqr = q3 - q1
                lo_i, hi_i = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                mu, sd = eng.calc_mean(vals), eng.calc_std(vals)
                iqr_c = sum(1 for v in vals if v < lo_i or v > hi_i)
                z_c = sum(1 for v in vals if abs((v - mu) / sd) > 3.0)
                ov_c = sum(1 for v in vals if (v < lo_i or v > hi_i) and abs((v - mu) / sd) > 3.0)
                out_tbl.append({
                    "Feature": f,
                    "IQR Bounds": f"{lo_i:.1f} to {hi_i:.1f}",
                    "Z-Score (±3σ) Bounds": f"{mu - 3*sd:.1f} to {mu + 3*sd:.1f}",
                    "IQR Outliers": iqr_c,
                    "Z-Score Outliers": z_c,
                    "Both Rules Overlap": ov_c
                })
            st.dataframe(out_tbl, use_container_width=True, hide_index=True)

        with tab2:
            render_spatial_card(
                "Raw Patch 100% Stacked Bar Chart (Sex vs Heart Disease Proportion)",
                "Built strictly from Rectangle patches showing exact intra-group diagnosis proportions."
            )
            sf, sa = plt.subplots(figsize=(6.8, 4.3))
            for idx, (sv, lbl) in enumerate([(0.0, "Female"), (1.0, "Male")]):
                sub = [r for r in state["unique_rows"] if r["sex"] == sv]
                c0 = sum(1 for r in sub if r["target"] == 0)
                c1 = len(sub) - c0
                p0, p1 = c0 / len(sub) * 100, c1 / len(sub) * 100
                sa.add_patch(Rectangle((idx - 0.28, 0), 0.56, p0, facecolor="#0A84FF", edgecolor="#FFFFFF"))
                sa.add_patch(Rectangle((idx - 0.28, p0), 0.56, p1, facecolor="#EF4444", edgecolor="#FFFFFF"))
                sa.text(idx, p0 / 2, f"No Disease\n{c0} ({p0:.1f}%)", ha="center", va="center", color="#FFFFFF", fontweight="bold")
                sa.text(idx, p0 + p1 / 2, f"Disease\n{c1} ({p1:.1f}%)", ha="center", va="center", color="#FFFFFF", fontweight="bold")
            sa.set_xlim(-0.6, 1.6)
            sa.set_ylim(0, 100)
            sa.set_xticks([0, 1])
            sa.set_xticklabels(["Female (n=97)", "Male (n=206)"])
            sa.set_ylabel("Group Share (%)")
            sa.set_title("Heart Disease Prevalence by Sex")
            sf.tight_layout()
            st.pyplot(sf)

        with tab3:
            render_spatial_card(
                "Manual Chi-Square Hypothesis Test (Simpson's Numerical Integration for p-Value)",
                "Computes contingency tables, expected frequencies, chi-square statistics, and gamma-density p-values without SciPy."
            )
            chi_res = [eng.manual_chi_square_test(state["unique_rows"], c) for c in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]]
            chi_res.sort(key=lambda x: x["chi_square"], reverse=True)
            st.dataframe([
                {
                    "Feature": r["feature"],
                    "Chi-Square": round(r["chi_square"], 3),
                    "df": r["df"],
                    "p-Value": f"{r['p_value']:.3e}",
                    "Critical (α=0.05)": r["critical"],
                    "Statistically Significant": "Yes ✅" if r["significant"] else "No ❌"
                }
                for r in chi_res
            ], use_container_width=True, hide_index=True)

    # =======================================================================
    # DATE 8: 02 NOV 2026
    # =======================================================================
    elif entry["date"] == "02 Nov 2026":
        with tab1:
            render_spatial_card(
                "From-Scratch Decision Tree Gini Feature Importance Ranking",
                "Aggregates sample-weighted Gini impurity reductions across recursive tree splits."
            )
            ranked = sorted(state["dt_imp_02nov"].items(), key=lambda x: x[1], reverse=True)
            fig, ax = plt.subplots(figsize=(8.8, 4.3))
            ax.barh([x[0] for x in reversed(ranked)], [x[1] * 100 for x in reversed(ranked)], color="#0A84FF")
            ax.set_xlabel("Normalized Gini Importance (%)")
            ax.set_title("Manual Decision Tree Feature Importance Ranking")
            ax.grid(axis="x", color="#E2E8F0")
            fig.tight_layout()
            st.pyplot(fig)

        with tab2:
            render_spatial_card(
                "Manual Variance Inflation Factor (VIF) via Gaussian Elimination",
                "Solves normal equations (XᵀX)β = Xᵀy with partial pivoting for every continuous predictor without Statsmodels."
            )
            st.dataframe(state["vif_table"], use_container_width=True, hide_index=True)
            st.caption("Original clinical features all exhibit VIF < 1.5 (Low multicollinearity), while engineered `risk_factor` intentionally shares variance with `chol` and `thalach`.")

        with tab3:
            render_spatial_card(
                "Outlier Handling Strategy Comparison (IQR Winsorization vs 5/95% vs Log1p)",
                "Evaluates distribution stabilization while preserving all 303 patient rows and clinical interpretability."
            )
            sel_s_feat = st.selectbox("Inspect Skewed Clinical Feature", eng.SKEWED_FEATURES)
            before_v = [r[sel_s_feat] for r in state["featured_rows"]]
            rows_cmp = []
            for label, ds in [
                ("Original (Before)", state["featured_rows"]),
                ("IQR Winsorization (Selected)", state["iqr_win_rows"]),
                ("5th/95th Percentile Clip", state["pct_win_rows"]),
                ("Log1p Transformation", state["log_tr_rows"])
            ]:
                av = [r[sel_s_feat] for r in ds]
                rows_cmp.append({
                    "Strategy": label,
                    "Min": round(eng.calc_min(av), 2),
                    "Max": round(eng.calc_max(av), 2),
                    "Mean": round(eng.calc_mean(av), 2),
                    "Median": round(eng.calc_median(av), 2),
                    "Std Dev": round(eng.calc_std(av), 2)
                })
            st.dataframe(rows_cmp, use_container_width=True, hide_index=True)

    # =======================================================================
    # DATE 9: 03 NOV 2026
    # =======================================================================
    elif entry["date"] == "03 Nov 2026":
        with tab1:
            render_spatial_card(
                "Final Cleaned Dataset Export & Compact Serialization",
                "Exports IQR-winsorized, one-hot encoded, robust-scaled modeling matrix (303 rows × 22 features + target)."
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("Final Rows", len(state["final_cleaned_rows"]))
            c2.metric("Model Input Features", len(state["model_features"]))
            f_sz = os.path.getsize("data/final_cleaned_heart_03nov.csv") if os.path.exists("data/final_cleaned_heart_03nov.csv") else 0
            c3.metric("Final CSV Size", f"{f_sz:,} bytes")
            st.dataframe(state["final_cleaned_rows"][:10], use_container_width=True, hide_index=True)

        with tab2:
            render_spatial_card(
                "Manual Stratified 80/20 Train-Test Split (LCG Deterministic Shuffle)",
                "Guarantees exact class balance across splits with zero index leakage."
            )
            overlap = len(set(state["tr_idx"]).intersection(set(state["te_idx"])))
            c1, c2, c3 = st.columns(3)
            c1.metric("Train Set (80%)", f"{len(state['train_rows'])} rows", f"{sum(state['y_train'])/len(state['y_train'])*100:.1f}% Positive")
            c2.metric("Test Set (20%)", f"{len(state['test_rows'])} rows", f"{sum(state['y_test'])/len(state['y_test'])*100:.1f}% Positive")
            c3.metric("Train/Test Index Overlap", overlap, "Zero Leakage Verified")

        with tab3:
            render_spatial_card(
                "Logistic Regression from Scratch (Batch Gradient Descent)",
                "Trained for 800 epochs using binary cross-entropy loss and custom sigmoid activation."
            )
            m = state["lr_te_m"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{m['accuracy']*100:.2f}%", f"Train: {state['lr_tr_m']['accuracy']*100:.2f}%")
            c2.metric("Precision", f"{m['precision']*100:.2f}%")
            c3.metric("Recall", f"{m['recall']*100:.2f}%")
            c4.metric("F1-Score", f"{m['f1_score']*100:.2f}%")

            lf, la = plt.subplots(figsize=(8.8, 3.6))
            la.plot(range(1, len(state["lr_loss"]) + 1), state["lr_loss"], color="#0A84FF", linewidth=2)
            la.set_title("Gradient Descent Training Loss Convergence (800 Epochs)")
            la.set_xlabel("Epoch")
            la.set_ylabel("Binary Cross-Entropy Loss")
            la.grid(color="#E2E8F0")
            lf.tight_layout()
            st.pyplot(lf)

    # =======================================================================
    # DATE 10: 26 NOV 2026
    # =======================================================================
    elif entry["date"] == "26 Nov 2026":
        with tab1:
            render_spatial_card(
                "Manual Recursive Decision Tree & Patient Rule-Path Tracer",
                "Compares linear Logistic Regression against recursive Gini tree splits and traces step-by-step clinical thresholds."
            )
            st.dataframe([
                {
                    "Model": "Logistic Regression (Scratch)",
                    "Train Acc": f"{state['lr_tr_m']['accuracy']*100:.2f}%",
                    "Test Acc": f"{state['lr_te_m']['accuracy']*100:.2f}%",
                    "Precision": f"{state['lr_te_m']['precision']*100:.2f}%",
                    "Recall": f"{state['lr_te_m']['recall']*100:.2f}%",
                    "F1-Score": f"{state['lr_te_m']['f1_score']*100:.2f}%"
                },
                {
                    "Model": "Decision Tree (Baseline Depth=4)",
                    "Train Acc": f"{state['dt_tr_m']['accuracy']*100:.2f}%",
                    "Test Acc": f"{state['dt_te_m']['accuracy']*100:.2f}%",
                    "Precision": f"{state['dt_te_m']['precision']*100:.2f}%",
                    "Recall": f"{state['dt_te_m']['recall']*100:.2f}%",
                    "F1-Score": f"{state['dt_te_m']['f1_score']*100:.2f}%"
                }
            ], use_container_width=True, hide_index=True)

            p_idx = st.slider("Inspect Test Patient Decision Path (Index 0 to 60)", 0, len(state["test_rows"]) - 1, 0)
            path_str = eng.trace_decision_path(state["base_dt"], state["test_rows"][p_idx])
            st.markdown(f'<div class="path-box"><b>Patient #{p_idx+1} (Actual Target = {state["y_test"][p_idx]}):</b><br>{path_str}</div>', unsafe_allow_html=True)

        with tab2:
            render_spatial_card(
                "Manual 5-Fold GridSearch CV (24 Hyperparameter Combinations)",
                "Evaluated criterion (gini/entropy) × max_depth (2..5) × min_samples_split (4, 8, 14) without GridSearchCV."
            )
            bp = state["best_params"]
            st.success(
                f"**Optimal Hyperparameters:** Criterion = `{bp['criterion']}` | Max Depth = `{bp['max_depth']}` | "
                f"Min Samples Split = `{bp['min_samples_split']}` → 5-Fold CV Accuracy: **{bp['cv_accuracy']*100:.2f}%** | "
                f"Holdout Test Accuracy: **{state['tuned_dt_te_m']['accuracy']*100:.2f}%**"
            )
            st.dataframe([
                {
                    "Rank": i + 1,
                    "Criterion": r["criterion"],
                    "Max Depth": r["max_depth"],
                    "Min Split": r["min_samples_split"],
                    "5-Fold CV Acc": f"{r['cv_accuracy']*100:.2f}%",
                    "5-Fold CV F1": f"{r['cv_f1']*100:.2f}%"
                }
                for i, r in enumerate(state["grid_results"][:10])
            ], use_container_width=True, hide_index=True)

        with tab3:
            render_spatial_card(
                "Manual Confusion Matrices & Clinical Misclassification Analysis",
                "Plots TP, TN, FP (False Alarms), and FN (Missed Cases) across all three classifiers."
            )
            cm_fig, cm_axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
            for idx, (title, m) in enumerate([
                ("Logistic Regression", state["lr_te_m"]),
                ("Baseline Decision Tree", state["dt_te_m"]),
                ("Tuned Decision Tree", state["tuned_dt_te_m"])
            ]):
                ax = cm_axes[idx]
                mat = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
                lbls = [[f"TN\n{m['tn']}", f"FP\n{m['fp']}"], [f"FN\n{m['fn']}", f"TP\n{m['tp']}"]]
                for r in range(2):
                    for c in range(2):
                        fill = "#1D4ED8" if r == c else "#FEE2E2"
                        tc = "#FFFFFF" if r == c else "#991B1B"
                        ax.add_patch(Rectangle((c, 1 - r), 1, 1, facecolor=fill, edgecolor="#FFFFFF", linewidth=1.5))
                        ax.text(c + 0.5, 1.5 - r, lbls[r][c], ha="center", va="center", color=tc, fontweight="bold", fontsize=11)
                ax.set_xlim(0, 2); ax.set_ylim(0, 2)
                ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["Pred 0", "Pred 1"])
                ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["Act 1", "Act 0"])
                ax.set_title(f"{title}\nAcc: {m['accuracy']*100:.1f}% | FN: {m['fn']}")
            cm_fig.tight_layout()
            st.pyplot(cm_fig)

    # =======================================================================
    # DATE 11: 30 NOV 2026
    # =======================================================================
    elif entry["date"] == "30 Nov 2026":
        with tab1:
            render_spatial_card(
                "From-Scratch Random Forest (25 Bootstrap Trees + Random Feature Subspaces)",
                "Constructs 25 independent Gini trees on LCG bootstrap samples with sqrt(p) feature subsampling and majority voting."
            )
            m = state["rf_te_m"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("RF Test Accuracy", f"{m['accuracy']*100:.2f}%", f"Train: {state['rf_tr_m']['accuracy']*100:.2f}%")
            c2.metric("Precision", f"{m['precision']*100:.2f}%")
            c3.metric("Recall", f"{m['recall']*100:.2f}%")
            c4.metric("F1-Score", f"{m['f1_score']*100:.2f}%")

        with tab2:
            render_spatial_card(
                "From-Scratch XGBoost (2nd-Order Gradient Boosting) vs Random Forest",
                "Fits regularized weak learners sequentially on log-loss gradients & Hessians with L2 lambda=1.5 and gamma=0.05."
            )
            st.dataframe([
                {
                    "Ensemble Model": "Manual Random Forest (25 Trees)",
                    "Train Acc": f"{state['rf_tr_m']['accuracy']*100:.2f}%",
                    "Test Acc": f"{state['rf_te_m']['accuracy']*100:.2f}%",
                    "Precision": f"{state['rf_te_m']['precision']*100:.2f}%",
                    "Recall": f"{state['rf_te_m']['recall']*100:.2f}%",
                    "F1-Score": f"{state['rf_te_m']['f1_score']*100:.2f}%"
                },
                {
                    "Ensemble Model": "Manual XGBoost (35 Boosted Rounds)",
                    "Train Acc": f"{state['xgb_tr_m']['accuracy']*100:.2f}%",
                    "Test Acc": f"{state['xgb_te_m']['accuracy']*100:.2f}%",
                    "Precision": f"{state['xgb_te_m']['precision']*100:.2f}%",
                    "Recall": f"{state['xgb_te_m']['recall']*100:.2f}%",
                    "F1-Score": f"{state['xgb_te_m']['f1_score']*100:.2f}%"
                }
            ], use_container_width=True, hide_index=True)

            top10 = sorted(state["model_features"], key=lambda f: max(state["rf_imp"][f], state["xgb_imp"][f]), reverse=True)[:10]
            ef, ea = plt.subplots(figsize=(9.5, 4.4))
            yp = list(range(len(top10)))
            rev_f = list(reversed(top10))
            ea.barh([y - 0.18 for y in yp], [state["rf_imp"][f] * 100 for f in rev_f], height=0.35, color="#0A84FF", label="Random Forest (Gini)")
            ea.barh([y + 0.18 for y in yp], [state["xgb_imp"][f] * 100 for f in rev_f], height=0.35, color="#F97316", label="XGBoost (2nd-Order Gain)")
            ea.set_yticks(yp)
            ea.set_yticklabels(rev_f)
            ea.set_xlabel("Normalized Importance (%)")
            ea.set_title("Feature Importance Shift: Bagging (RF) vs Sequential Boosting (XGBoost)")
            ea.legend(frameon=False)
            ea.grid(axis="x", color="#E2E8F0")
            ef.tight_layout()
            st.pyplot(ef)

        with tab3:
            render_spatial_card(
                "Manual 5-Fold Stratified Cross-Validation Across All 4 Scratch Models",
                "Evaluates generalization across all 303 patients using custom stratified folds and Mean ± Std aggregation."
            )
            cv_rec = state["cv_records"]
            models = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
            st.dataframe([
                {
                    "Model": m,
                    "CV Accuracy": f"{eng.calc_mean(cv_rec[m]['acc']):.2f}% ± {eng.calc_std(cv_rec[m]['acc']):.2f}%",
                    "CV Precision": f"{eng.calc_mean(cv_rec[m]['prec']):.2f}% ± {eng.calc_std(cv_rec[m]['prec']):.2f}%",
                    "CV Recall": f"{eng.calc_mean(cv_rec[m]['rec']):.2f}% ± {eng.calc_std(cv_rec[m]['rec']):.2f}%",
                    "CV F1-Score": f"{eng.calc_mean(cv_rec[m]['f1']):.2f}% ± {eng.calc_std(cv_rec[m]['f1']):.2f}%"
                }
                for m in models
            ], use_container_width=True, hide_index=True)

            st.markdown("**Fold-by-Fold Accuracy Breakdown:**")
            st.dataframe(state["fold_rows_summary"], use_container_width=True, hide_index=True)

    elif entry["date"] == "01 Dec 2026":
        with tab1:
            render_spatial_card(
                "Manual XGBoost Random Search",
                "Twelve unique LCG-sampled configurations are ranked by five-fold stratified accuracy, then F1-score."
            )
            best_params = state["best_xgb_params"]
            baseline_metrics = state["xgb_te_m"]
            tuned_metrics = state["tuned_xgb_test_m"]
            st.success(
                "Best configuration: {} rounds · learning rate {} · depth {} · lambda {} · gamma {} "
                "| CV accuracy {:.2f}% · CV F1 {:.2f}%".format(
                    best_params["n_rounds"],
                    best_params["learning_rate"],
                    best_params["max_depth"],
                    best_params["reg_lambda"],
                    best_params["gamma_reg"],
                    best_params["cv_accuracy"] * 100,
                    best_params["cv_f1"] * 100
                )
            )
            st.dataframe([
                {
                    "Rank": rank_index + 1,
                    "Rounds": trial["n_rounds"],
                    "Learning rate": trial["learning_rate"],
                    "Depth": trial["max_depth"],
                    "Lambda": trial["reg_lambda"],
                    "Gamma": trial["gamma_reg"],
                    "Mean 5-fold accuracy": "{:.2f}%".format(trial["cv_accuracy"] * 100),
                    "Mean 5-fold F1": "{:.2f}%".format(trial["cv_f1"] * 100)
                }
                for rank_index, trial in enumerate(state["xgb_random_search_results"])
            ], hide_index=True)
            st.dataframe([
                {
                    "Model": "Baseline XGBoost",
                    "Test accuracy": "{:.2f}%".format(baseline_metrics["accuracy"] * 100),
                    "Precision": "{:.2f}%".format(baseline_metrics["precision"] * 100),
                    "Recall": "{:.2f}%".format(baseline_metrics["recall"] * 100),
                    "F1-score": "{:.2f}%".format(baseline_metrics["f1_score"] * 100)
                },
                {
                    "Model": "Tuned XGBoost",
                    "Test accuracy": "{:.2f}%".format(tuned_metrics["accuracy"] * 100),
                    "Precision": "{:.2f}%".format(tuned_metrics["precision"] * 100),
                    "Recall": "{:.2f}%".format(tuned_metrics["recall"] * 100),
                    "F1-score": "{:.2f}%".format(tuned_metrics["f1_score"] * 100)
                }
            ], hide_index=True)

        with tab2:
            render_spatial_card(
                "Interactive Threshold and Multi-Model ROC Analysis",
                "Compare sensitivity against false-alarm rate across the full threshold range; the slider also summarizes one operating point."
            )
            selected_threshold = st.slider(
                "Probability threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.01,
                key="roc_probability_threshold"
            )
            roc_figure, roc_axis = plt.subplots(figsize=(9.5, 6))
            roc_colors = {
                "Logistic Regression": "#2676A5",
                "Decision Tree": "#0F766E",
                "Random Forest": "#E07A3F",
                "Tuned XGBoost": "#7C3AED",
                "Soft-Margin SVM": "#D64545"
            }
            roc_rows = []
            for model_name, roc_result in state["roc_results"].items():
                false_alarm_rates = [point["fpr"] for point in roc_result["points"]]
                sensitivities = [point["tpr"] for point in roc_result["points"]]
                roc_axis.plot(
                    false_alarm_rates,
                    sensitivities,
                    linewidth=2,
                    color=roc_colors[model_name],
                    label="{} (AUC {:.3f})".format(model_name, roc_result["auc"])
                )

                score_values = state["roc_model_scores"][model_name]
                threshold_predictions = [
                    1 if score >= selected_threshold else 0
                    for score in score_values
                ]
                threshold_metrics = eng.compute_classification_metrics(
                    state["y_test"],
                    threshold_predictions
                )
                roc_rows.append({
                    "Model": model_name,
                    "AUC": "{:.3f}".format(roc_result["auc"]),
                    "Youden threshold": "{:.3f}".format(roc_result["optimal_threshold"]),
                    "Sensitivity at slider": "{:.2f}%".format(threshold_metrics["recall"] * 100),
                    "False-alarm rate at slider": "{:.2f}%".format(
                        threshold_metrics["fp"] / (threshold_metrics["fp"] + threshold_metrics["tn"]) * 100
                        if threshold_metrics["fp"] + threshold_metrics["tn"] else 0.0
                    ),
                    "Accuracy at slider": "{:.2f}%".format(threshold_metrics["accuracy"] * 100)
                })

            roc_axis.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.2, label="Random chance")
            roc_axis.set_xlim(0, 1)
            roc_axis.set_ylim(0, 1.02)
            roc_axis.set_xlabel("False-positive rate (false alarms)")
            roc_axis.set_ylabel("True-positive rate (sensitivity)")
            roc_axis.set_title("Holdout ROC Curves with Manual AUC")
            roc_axis.grid(color="#DCE3E8", linewidth=0.7)
            roc_axis.legend(frameon=False, loc="lower right")
            roc_figure.tight_layout()
            st.pyplot(roc_figure)
            st.dataframe(roc_rows, hide_index=True)
            st.info(
                "Lowering the threshold generally increases sensitivity but can also increase false alarms. "
                "The Youden threshold selects the measured point with the largest sensitivity-minus-false-alarm difference; "
                "clinical use should choose an operating point based on the relative cost of missed cases and unnecessary follow-up."
            )

        with tab3:
            render_spatial_card(
                "Soft-Margin SVM Hinge-Loss Convergence and Support Diagnostics",
                "A linear margin classifier trained with decayed sub-gradient updates and a tunable regularization penalty."
            )
            svm_metrics = state["svm_test_m"]
            svm_train_metrics = state["svm_train_m"]
            metric_columns = st.columns(5)
            metric_columns[0].metric("Test accuracy", "{:.2f}%".format(svm_metrics["accuracy"] * 100))
            metric_columns[1].metric("Precision", "{:.2f}%".format(svm_metrics["precision"] * 100))
            metric_columns[2].metric("Recall", "{:.2f}%".format(svm_metrics["recall"] * 100))
            metric_columns[3].metric("F1-score", "{:.2f}%".format(svm_metrics["f1_score"] * 100))
            metric_columns[4].metric("Support vectors", str(state["svm_model"]["support_vector_count"]))
            st.caption(
                "Training accuracy: {:.2f}% · Holdout accuracy: {:.2f}% · Regularization λ: {:.3f}".format(
                    svm_train_metrics["accuracy"] * 100,
                    svm_metrics["accuracy"] * 100,
                    state["svm_model"]["regularization"]
                )
            )
            svm_figure, svm_axes = plt.subplots(1, 2, figsize=(12, 4.5))
            svm_axes[0].plot(
                range(1, len(state["svm_model"]["loss_history"]) + 1),
                state["svm_model"]["loss_history"],
                color="#7C3AED",
                linewidth=2
            )
            svm_axes[0].set_title("Soft-Margin Objective Convergence")
            svm_axes[0].set_xlabel("Epoch")
            svm_axes[0].set_ylabel("Regularized hinge loss")
            svm_axes[0].grid(color="#DCE3E8", linewidth=0.7)

            svm_axes[1].hist(
                state["svm_train_margins"],
                bins=18,
                alpha=0.58,
                color="#2676A5",
                label="Training margins"
            )
            svm_axes[1].hist(
                state["svm_test_margins"],
                bins=18,
                alpha=0.58,
                color="#D64545",
                label="Holdout margins"
            )
            svm_axes[1].axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, label="Decision boundary")
            svm_axes[1].set_title("Signed Decision Scores")
            svm_axes[1].set_xlabel("Raw margin score")
            svm_axes[1].set_ylabel("Patient count")
            svm_axes[1].legend(frameon=False)
            svm_axes[1].grid(axis="y", color="#DCE3E8", linewidth=0.7)
            svm_figure.tight_layout()
            st.pyplot(svm_figure)
            st.caption(
                "Support vectors are training observations with signed margin at or below 1. "
                "Their sigmoid-calibrated margins are also included in the ROC comparison."
            )

    elif entry["date"] == "02 Dec 2026":
        with tab1:
            render_spatial_card(
                "Kernel SVM Comparison & Support Vector Distribution",
                "Compare a linear dual soft-margin model with polynomial and Gaussian RBF kernels using holdout metrics and exact alpha-based support-vector categories."
            )
            st.caption(
                "The linear dual fit is the alpha-based continuation of the 01 Dec primal linear SVM; "
                "the earlier primal model and its holdout metrics remain available in the prior milestone."
            )
            comparison_rows = []
            for result in state["kernel_svm_comparison"]:
                comparison_rows.append({
                    "Model": result["model"],
                    "Holdout accuracy": "{:.2f}%".format(result["accuracy"] * 100),
                    "F1-score": "{:.2f}%".format(result["f1_score"] * 100),
                    "AUC-ROC": "{:.3f}".format(result["auc"]),
                    "Support vectors": result["support_vectors"],
                    "Free (0 < alpha < C)": result["free_support_vectors"],
                    "Bounded (alpha = C)": result["bounded_support_vectors"]
                })
            st.dataframe(comparison_rows, hide_index=True)

            support_figure, support_axis = plt.subplots(figsize=(9.5, 4.8))
            svm_names = [result["model"].replace(" Kernel SVM", "") for result in state["kernel_svm_comparison"]]
            support_categories = [
                ("Free support vectors", "free_support_vectors", "#2676A5"),
                ("Bounded support vectors", "bounded_support_vectors", "#E07A3F")
            ]
            bar_width = 0.34
            for offset_index, (category_label, category_key, category_color) in enumerate(support_categories):
                category_values = [result[category_key] for result in state["kernel_svm_comparison"]]
                support_axis.bar(
                    [index + (offset_index - 0.5) * bar_width for index in range(len(svm_names))],
                    category_values,
                    width=bar_width,
                    color=category_color,
                    edgecolor="#263238",
                    linewidth=0.6,
                    label=category_label
                )
            support_axis.set_xticks(range(len(svm_names)))
            support_axis.set_xticklabels(svm_names)
            support_axis.set_ylabel("Training support-vector count")
            support_axis.set_title("Free and Bounded Support Vectors")
            support_axis.grid(axis="y", color="#DCE3E8", linewidth=0.7)
            support_axis.legend(frameon=False)
            support_figure.tight_layout()
            st.pyplot(support_figure)
            st.caption(
                "Total support vectors are the union of free and bounded vectors; free vectors satisfy "
                "0 < alpha < C, while bounded vectors satisfy alpha = C."
            )

        with tab2:
            render_spatial_card(
                "KD-Tree k-NN Search & Tie-Breaking Inspector",
                "Inspect exact nearest neighbors, axis-aligned pruning, and inverse-distance tie resolution for a selected holdout patient."
            )
            patient_index = st.slider(
                "Holdout patient index",
                min_value=0,
                max_value=len(state["X_test"]) - 1,
                value=0,
                key="kd_tree_patient_index"
            )
            selected_k = st.slider(
                "Neighbor count",
                min_value=1,
                max_value=min(21, len(state["X_train"])),
                value=state["knn_optimal_k"],
                key="kd_tree_neighbor_count"
            )
            selected_neighbors = eng.kd_tree_knn_search(
                state["knn_kd_tree"],
                state["X_test"][patient_index],
                selected_k
            )
            selected_prediction, selected_vote = eng.predict_manual_knn(
                [state["X_test"][patient_index]],
                state["knn_kd_tree"],
                selected_k
            )
            neighbor_rows = [
                {
                    "Neighbor rank": rank,
                    "Training row": neighbor["index"],
                    "Euclidean distance": round(neighbor["distance"], 5),
                    "Diagnosis label": neighbor["label"]
                }
                for rank, neighbor in enumerate(selected_neighbors, start=1)
            ]
            st.dataframe(neighbor_rows, hide_index=True)
            vote_detail = selected_vote[0]
            st.write({
                "Predicted class": selected_prediction[0],
                "Inverse-distance vote weights": {
                    str(label): round(weight, 5)
                    for label, weight in vote_detail["vote_weights"].items()
                },
                "Positive vote probability": round(vote_detail["positive_probability"], 4),
                "Training target": state["y_test"][patient_index]
            })
            parity = state["knn_kd_tree_benchmark"]
            st.success(
                "Exact KD-Tree/brute-force neighbor parity: {}/{} holdout queries at k={}.".format(
                    parity["queries_matched"],
                    parity["queries_checked"],
                    parity["neighbors_per_query"]
                )
            )

        with tab3:
            render_spatial_card(
                "Interactive k-NN Elbow Curve Explorer",
                "Select a candidate k to inspect its five-fold stratified error, variability, and independent holdout error."
            )
            elbow_curve = state["knn_optimization"]["curve"]
            elbow_ks = [point["k"] for point in elbow_curve]
            optimal_k = state["knn_optimization"]["optimal_k"]
            inspected_k = st.select_slider(
                "Inspect candidate k",
                options=elbow_ks,
                value=optimal_k,
                key="knn_elbow_candidate"
            )
            inspected_point = next(point for point in elbow_curve if point["k"] == inspected_k)
            elbow_columns = st.columns(4)
            elbow_columns[0].metric("Optimal k", str(optimal_k))
            elbow_columns[1].metric("Selected CV error", "{:.2f}%".format(inspected_point["cv_error_rate"] * 100))
            elbow_columns[2].metric("CV error std", "{:.2f}%".format(inspected_point["cv_error_std"] * 100))
            elbow_columns[3].metric("Holdout error", "{:.2f}%".format(inspected_point["test_error_rate"] * 100))

            elbow_figure, elbow_axis = plt.subplots(figsize=(9.5, 5.2))
            mean_errors = [point["cv_error_rate"] for point in elbow_curve]
            error_stds = [point["cv_error_std"] for point in elbow_curve]
            elbow_axis.errorbar(
                elbow_ks,
                mean_errors,
                yerr=error_stds,
                fmt="-o",
                color="#2676A5",
                ecolor="#8BB7D6",
                capsize=4,
                linewidth=2,
                markersize=5,
                label="Mean 5-fold CV error ± standard deviation"
            )
            optimal_point = state["knn_optimization"]["optimal_point"]
            elbow_axis.scatter(
                [optimal_k],
                [optimal_point["cv_error_rate"]],
                s=110,
                color="#D64545",
                edgecolor="#FFFFFF",
                linewidth=1.2,
                zorder=4,
                label="Geometric elbow k* = {}".format(optimal_k)
            )
            elbow_axis.annotate(
                "k* = {}".format(optimal_k),
                (optimal_k, optimal_point["cv_error_rate"]),
                xytext=(8, 12),
                textcoords="offset points",
                color="#9F2D2D",
                fontweight="bold"
            )
            elbow_axis.set_xlabel("Neighbor count (k)")
            elbow_axis.set_ylabel("Misclassification error rate")
            elbow_axis.set_title("Stratified Cross-Validation Elbow Curve")
            elbow_axis.set_xticks(elbow_ks)
            elbow_axis.grid(color="#DCE3E8", linewidth=0.7)
            elbow_axis.legend(frameon=False)
            elbow_figure.tight_layout()
            st.pyplot(elbow_figure)
            st.caption(
                "The knee is the candidate with maximum perpendicular distance from the endpoint chord; "
                "equal-distance candidates are resolved by lower fold-to-fold error standard deviation."
            )

    elif entry["date"] == "03 Dec 2026":
        with tab1:
            render_spatial_card(
                "SVM vs. k-NN vs. Decision Tree Trade-Off & 2D Boundary Visualizer",
                "Compare holdout classification metrics and measured inference latency, then inspect each model's learned regions on the two most discriminative clinical features."
            )
            tradeoff_rows = [
                {
                    "Model": result["model"],
                    "Accuracy": "{:.2f}%".format(result["accuracy"] * 100),
                    "Precision": "{:.2f}%".format(result["precision"] * 100),
                    "Recall": "{:.2f}%".format(result["recall"] * 100),
                    "Specificity": "{:.2f}%".format(result["specificity"] * 100),
                    "F1-score": "{:.2f}%".format(result["f1_score"] * 100),
                    "Latency per row": "{:.1f} µs".format(result["inference_microseconds_per_row"]),
                    "Interpretability": result["interpretability"]
                }
                for result in state["model_tradeoff_comparison"]
            ]
            st.dataframe(tradeoff_rows, hide_index=True)
            st.caption(
                "Latency is a single-process wall-clock measurement over the holdout batch; it is descriptive, "
                "not a hardware-independent benchmark."
            )

            boundary = state["boundary_analysis_2d"]
            st.caption(
                "Clinical feature projection: {} × {}. The feature pair is selected by standardized "
                "between-class mean separation from the fitted training split.".format(
                    boundary["features"][0], boundary["features"][1]
                )
            )
            boundary_figure, boundary_axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True, sharey=True)
            boundary_titles = [
                ("RBF Kernel SVM", "RBF Kernel SVM"),
                ("Optimal KD-Tree k-NN", "Optimal KD-Tree k-NN (k={})".format(state["knn_optimal_k"])),
                ("CART Decision Tree", "CART Decision Tree")
            ]
            for axis, (result_key, title) in zip(boundary_axes, boundary_titles):
                axis.contourf(
                    boundary["x_grid"],
                    boundary["y_grid"],
                    boundary["grid_predictions"][result_key],
                    levels=[-0.5, 0.5, 1.5],
                    colors=["#DCEBFA", "#FBE3DF"],
                    alpha=0.78
                )
                if result_key == "RBF Kernel SVM":
                    axis.contour(
                        boundary["x_grid"],
                        boundary["y_grid"],
                        boundary["svm_margin_grid"],
                        levels=[-1.0, 0.0, 1.0],
                        colors=["#64748B", "#172554", "#64748B"],
                        linestyles=["--", "-", "--"],
                        linewidths=[1.0, 1.8, 1.0]
                    )
                axis.scatter(
                    [point[0] for point in boundary["training_points"]],
                    [point[1] for point in boundary["training_points"]],
                    c=["#D64545" if label == 1 else "#2676A5" for label in boundary["training_targets"]],
                    s=18,
                    alpha=0.72,
                    edgecolors="#FFFFFF",
                    linewidths=0.35
                )
                axis.set_title(title)
                axis.set_xlabel(boundary["features"][0])
                axis.grid(color="#FFFFFF", linewidth=0.45, alpha=0.7)
            boundary_axes[0].set_ylabel(boundary["features"][1])
            boundary_figure.suptitle("Two-Dimensional Decision Regions and SVM Margins")
            boundary_figure.tight_layout()
            st.pyplot(boundary_figure)
            st.caption(
                "Blue and coral regions show predicted classes; points are training observations. "
                "The SVM panel also shows the decision contour and ±1 margin contours. Projection is for diagnosis, "
                "while the comparison table evaluates each full-feature model."
            )

        with tab2:
            render_spatial_card(
                "BatchNorm & Dropout MLP Training Diagnostics",
                "Compare a plain MLP with a regularized network using custom mini-batch gradients, running normalization statistics, deterministic inverted dropout, and holdout generalization."
            )
            diagnostics = state["mlp_diagnostics"]
            diagnostic_rows = []
            for model_name, result in diagnostics.items():
                diagnostic_rows.append({
                    "Model": model_name,
                    "Training accuracy": "{:.2f}%".format(result["train_metrics"]["accuracy"] * 100),
                    "Holdout accuracy": "{:.2f}%".format(result["test_metrics"]["accuracy"] * 100),
                    "Holdout F1-score": "{:.2f}%".format(result["test_metrics"]["f1_score"] * 100),
                    "Train − holdout gap": "{:.2f} pp".format(result["generalization_gap"] * 100),
                    "Final training loss": "{:.4f}".format(result["model"]["loss_history"][-1]),
                    "Dropout": "{:.2f}".format(result["model"]["dropout_rate"]),
                    "BatchNorm": "Enabled" if result["model"]["batch_normalization"] else "Disabled"
                })
            st.dataframe(diagnostic_rows, hide_index=True)
            diagnostic_names = ["Plain MLP", "MLP + BatchNorm + Dropout"]
            diagnostic_models = [diagnostics[name]["model"] for name in diagnostic_names]
            diagnostic_figure, diagnostic_axes = plt.subplots(1, 3, figsize=(16, 4.8))
            for name, model in zip(diagnostic_names, diagnostic_models):
                diagnostic_axes[0].plot(
                    range(1, len(model["loss_history"]) + 1),
                    model["loss_history"],
                    linewidth=2,
                    label=name
                )
                diagnostic_axes[1].plot(
                    range(1, len(model["activation_variance_history"]) + 1),
                    model["activation_variance_history"],
                    linewidth=1.8,
                    label=name
                )
            diagnostic_axes[0].set_title("Mini-Batch BCE Loss")
            diagnostic_axes[0].set_xlabel("Epoch")
            diagnostic_axes[0].set_ylabel("Binary cross-entropy")
            diagnostic_axes[0].grid(color="#DCE3E8", linewidth=0.7)
            diagnostic_axes[0].legend(frameon=False)
            diagnostic_axes[1].set_title("Hidden Activation Variance")
            diagnostic_axes[1].set_xlabel("Epoch")
            diagnostic_axes[1].set_ylabel("Mean variance")
            diagnostic_axes[1].grid(color="#DCE3E8", linewidth=0.7)

            regularized_model = diagnostics["MLP + BatchNorm + Dropout"]["model"]
            normalization_variances = [
                value for value in regularized_model["normalization_variance_history"]
                if value is not None
            ]
            diagnostic_axes[2].plot(
                range(1, len(normalization_variances) + 1),
                normalization_variances,
                color="#0F766E",
                linewidth=2
            )
            diagnostic_axes[2].axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0)
            diagnostic_axes[2].set_title("BatchNorm Normalized Variance")
            diagnostic_axes[2].set_xlabel("Epoch")
            diagnostic_axes[2].set_ylabel("Mean batch variance")
            diagnostic_axes[2].grid(color="#DCE3E8", linewidth=0.7)
            diagnostic_figure.tight_layout()
            st.pyplot(diagnostic_figure)
            st.caption(
                "The normalized variance trace is measured before the ReLU activation. "
                "The Bayesian-tuned regularized network is included in the comparison table."
            )

        with tab3:
            render_spatial_card(
                "Bayesian Architecture Search Explorer",
                "Inspect the Gaussian-process surrogate and expected-improvement acquisition path across hidden-layer topologies, dropout, learning rates, and mini-batch sizes."
            )
            search = state["mlp_bayesian_search"]
            trajectory = search["trajectory"]
            selected = search["best_configuration"]
            st.success(
                "Selected topology {} · dropout {:.2f} · learning rate {:.3f} · batch size {} "
                "| 5-fold CV accuracy {:.2f}% · F1 {:.2f}%".format(
                    selected["hidden_layers"],
                    selected["dropout_rate"],
                    selected["learning_rate"],
                    selected["batch_size"],
                    search["best_cv_accuracy"] * 100,
                    search["best_cv_f1_score"] * 100
                )
            )
            trajectory_rows = [
                {
                    "Iteration": result["iteration"],
                    "Search stage": result["phase"],
                    "Hidden layers": str(result["hidden_layers"]),
                    "Dropout": "{:.2f}".format(result["dropout_rate"]),
                    "Learning rate": "{:.3f}".format(result["learning_rate"]),
                    "Batch size": result["batch_size"],
                    "Predicted CV accuracy": "{:.2f}%".format(result["predicted_mean"] * 100),
                    "Predictive std": "{:.2f} pp".format(result["predicted_std"] * 100),
                    "Expected improvement": "{:.5f}".format(result["expected_improvement"]),
                    "Observed CV accuracy": "{:.2f}%".format(result["cv_accuracy"] * 100),
                    "Observed CV F1": "{:.2f}%".format(result["cv_f1_score"] * 100)
                }
                for result in trajectory
            ]
            st.dataframe(trajectory_rows, hide_index=True)
            search_figure, search_axes = plt.subplots(1, 2, figsize=(13, 4.8))
            search_iterations = [result["iteration"] for result in trajectory]
            search_accuracies = [result["cv_accuracy"] * 100 for result in trajectory]
            search_stds = [result["predicted_std"] * 100 for result in trajectory]
            search_axes[0].plot(
                search_iterations,
                search_accuracies,
                color="#2676A5",
                linewidth=1.6,
                alpha=0.75
            )
            search_axes[0].scatter(
                search_iterations,
                search_accuracies,
                c=["#E07A3F" if result["phase"] == "initial" else "#0F766E" for result in trajectory],
                s=58,
                edgecolors="#FFFFFF",
                linewidths=0.8,
                zorder=3
            )
            search_axes[0].set_title("Observed CV Accuracy by Evaluation")
            search_axes[0].set_xlabel("Evaluation")
            search_axes[0].set_ylabel("Five-fold accuracy (%)")
            search_axes[0].grid(color="#DCE3E8", linewidth=0.7)
            search_axes[1].errorbar(
                search_iterations,
                [result["predicted_mean"] * 100 for result in trajectory],
                yerr=search_stds,
                fmt="-o",
                color="#7C3AED",
                ecolor="#B8A0E8",
                capsize=4,
                linewidth=1.8,
                label="GP posterior mean ± std"
            )
            search_axes[1].plot(
                search_iterations,
                search_accuracies,
                linestyle="--",
                marker="s",
                color="#0F766E",
                label="Observed CV accuracy"
            )
            search_axes[1].set_title("Gaussian-Process Search Convergence")
            search_axes[1].set_xlabel("Evaluation")
            search_axes[1].set_ylabel("Five-fold accuracy (%)")
            search_axes[1].grid(color="#DCE3E8", linewidth=0.7)
            search_axes[1].legend(frameon=False)
            search_figure.tight_layout()
            st.pyplot(search_figure)
            st.caption(
                "The first four candidates are deterministic initial evaluations; later candidates maximize "
                "Gaussian-process expected improvement. Each observation uses five stratified folds."
            )

    elif entry["date"] == "04 Dec 2026":
        with tab1:
            render_spatial_card(
                "DL vs. Classical ML Overfitting Benchmark",
                "Compare training fit, untouched holdout performance, generalization gaps, and ranking quality across the regularized neural network, classical learners, and the OOF stack."
            )
            benchmark_rows = state["deep_learning_classical_benchmark"]
            benchmark_table = [
                {
                    "Model": result["model"],
                    "Train accuracy": "{:.2f}%".format(result["train_accuracy"] * 100),
                    "Holdout accuracy": "{:.2f}%".format(result["test_accuracy"] * 100),
                    "Generalization gap": "{:.2f} pp".format(result["generalization_gap"] * 100),
                    "Precision": "{:.2f}%".format(result["precision"] * 100),
                    "Recall": "{:.2f}%".format(result["recall"] * 100),
                    "F1-score": "{:.2f}%".format(result["f1_score"] * 100),
                    "AUC-ROC": "{:.3f}".format(result["auc"])
                }
                for result in benchmark_rows
            ]
            st.dataframe(benchmark_table, hide_index=True)

            benchmark_names = [result["model"] for result in benchmark_rows]
            benchmark_figure, benchmark_axes = plt.subplots(1, 2, figsize=(15, 5))
            benchmark_x = list(range(len(benchmark_rows)))
            benchmark_axes[0].plot(
                benchmark_x,
                [result["train_accuracy"] * 100 for result in benchmark_rows],
                marker="o",
                linewidth=1.8,
                color="#7C3AED",
                label="Training accuracy"
            )
            benchmark_axes[0].plot(
                benchmark_x,
                [result["test_accuracy"] * 100 for result in benchmark_rows],
                marker="s",
                linewidth=1.8,
                color="#0F766E",
                label="Holdout accuracy"
            )
            benchmark_axes[0].set_xticks(benchmark_x)
            benchmark_axes[0].set_xticklabels(benchmark_names, rotation=35, ha="right")
            benchmark_axes[0].set_ylabel("Accuracy (%)")
            benchmark_axes[0].set_title("Training Fit vs. Holdout Performance")
            benchmark_axes[0].grid(axis="y", color="#DCE3E8", linewidth=0.7)
            benchmark_axes[0].legend(frameon=False)
            benchmark_axes[1].bar(
                benchmark_x,
                [result["generalization_gap"] * 100 for result in benchmark_rows],
                color=[
                    "#D64545" if result["generalization_gap"] > 0 else "#0F766E"
                    for result in benchmark_rows
                ],
                edgecolor="#FFFFFF",
                linewidth=0.7
            )
            benchmark_axes[1].axhline(0.0, color="#475569", linewidth=0.9)
            benchmark_axes[1].set_xticks(benchmark_x)
            benchmark_axes[1].set_xticklabels(benchmark_names, rotation=35, ha="right")
            benchmark_axes[1].set_ylabel("Train − holdout accuracy (pp)")
            benchmark_axes[1].set_title("Generalization Gap")
            benchmark_axes[1].grid(axis="y", color="#DCE3E8", linewidth=0.7)
            benchmark_figure.tight_layout()
            st.pyplot(benchmark_figure)
            st.info(state["deep_learning_analysis"]["technical_analysis"])

            with st.container(border=True):
                st.subheader("Overfitting and stability diagnostics")
                overfitting_table = [
                    {
                        "Model": result["model"],
                        "Evaluation split": result["evaluation_split"],
                        "Train accuracy": "{:.2f}%".format(result["training_accuracy"] * 100),
                        "Evaluation accuracy": "{:.2f}%".format(result["evaluation_accuracy"] * 100),
                        "Generalization gap": "{:.2f} pp".format(result["generalization_gap"] * 100),
                        "Fold accuracy std": (
                            "—" if result["fold_accuracy_std"] is None
                            else "{:.2f} pp".format(result["fold_accuracy_std"])
                        )
                    }
                    for result in state["overfitting_diagnostics"]
                ]
                st.dataframe(overfitting_table, hide_index=True)
                st.caption(
                    "The plain MLP is evaluated on an internal stratified validation split; the holdout test set "
                    "is kept separate. Fold standard deviation is reported in percentage points."
                )

        with tab2:
            render_spatial_card(
                "Interactive Epoch Train/Val Loss Curve Explorer",
                "Inspect epoch-level binary cross-entropy, validation-loss stopping points, and the train/validation loss gap for plain and regularized MLP training."
            )
            curve_diagnostics = state["mlp_learning_curve_diagnostics"]
            curve_names = [
                "Plain Unregularized MLP",
                "Regularized MLP (BatchNorm + Dropout)"
            ]
            selected_curve_name = st.selectbox(
                "MLP training configuration",
                curve_names,
                key="mlp_loss_curve_model"
            )
            selected_curve = curve_diagnostics[selected_curve_name]
            epoch_count = len(selected_curve["training_loss"])
            visible_epoch = st.slider(
                "Visible training epochs",
                min_value=1,
                max_value=epoch_count,
                value=epoch_count,
                key="mlp_loss_curve_epoch_limit"
            )
            epoch_numbers = list(range(1, visible_epoch + 1))
            training_losses = selected_curve["training_loss"][:visible_epoch]
            validation_losses = selected_curve["validation_loss"][:visible_epoch]
            best_epoch = selected_curve["best_validation_epoch"]
            best_loss = selected_curve["best_validation_loss"]

            curve_metrics = st.columns(4)
            curve_metrics[0].metric("Best validation epoch", str(best_epoch))
            curve_metrics[1].metric("Minimum validation BCE", "{:.4f}".format(best_loss))
            curve_metrics[2].metric("Visible training BCE", "{:.4f}".format(training_losses[-1]))
            curve_metrics[3].metric("Visible validation BCE", "{:.4f}".format(validation_losses[-1]))

            curve_figure, curve_axes = plt.subplots(1, 2, figsize=(13, 4.8))
            curve_axes[0].plot(
                epoch_numbers,
                training_losses,
                color="#2676A5",
                linewidth=1.9
            )
            curve_axes[0].plot(
                epoch_numbers,
                validation_losses,
                color="#D64545",
                linewidth=1.9
            )
            curve_axes[0].fill_between(
                epoch_numbers,
                training_losses,
                validation_losses,
                color="#8BB7D6",
                alpha=0.2
            )
            if best_epoch <= visible_epoch:
                curve_axes[0].axvline(
                    best_epoch,
                    color="#0F766E",
                    linestyle="--",
                    linewidth=1.4
                )
                curve_axes[0].annotate(
                    "Minimum validation loss",
                    (best_epoch, best_loss),
                    xytext=(8, 12),
                    textcoords="offset points",
                    color="#0F766E",
                    fontsize=8
                )
            curve_axes[0].set_title("Epoch-Level Binary Cross-Entropy")
            curve_axes[0].set_xlabel("Epoch")
            curve_axes[0].set_ylabel("Binary cross-entropy")
            curve_axes[0].grid(color="#DCE3E8", linewidth=0.7)
            curve_axes[0].legend(
                handles=[
                    Line2D([0], [0], color="#2676A5", linewidth=1.9, label="Training BCE"),
                    Line2D([0], [0], color="#D64545", linewidth=1.9, label="Validation BCE"),
                    Line2D([0], [0], color="#0F766E", linestyle="--", label="Best validation epoch")
                ],
                frameon=False
            )

            loss_gaps = [
                validation_loss - training_loss
                for training_loss, validation_loss in zip(training_losses, validation_losses)
            ]
            curve_axes[1].plot(
                epoch_numbers,
                loss_gaps,
                color="#7C3AED",
                linewidth=1.9
            )
            curve_axes[1].fill_between(
                epoch_numbers,
                loss_gaps,
                0.0,
                color="#B8A0E8",
                alpha=0.24
            )
            curve_axes[1].axhline(0.0, color="#475569", linewidth=0.9)
            curve_axes[1].set_title("Validation − Training Loss Gap")
            curve_axes[1].set_xlabel("Epoch")
            curve_axes[1].set_ylabel("BCE difference")
            curve_axes[1].grid(color="#DCE3E8", linewidth=0.7)
            curve_figure.tight_layout()
            st.pyplot(curve_figure)
            st.caption(
                "Curves use an internal stratified split of the training rows. The independent holdout set is "
                "not used for epoch selection or validation-loss calculations."
            )

            comparison_rows = [
                {
                    "Configuration": name,
                    "Best validation epoch": diagnostics["best_validation_epoch"],
                    "Best validation BCE": "{:.4f}".format(diagnostics["best_validation_loss"]),
                    "Final training BCE": "{:.4f}".format(diagnostics["training_loss"][-1]),
                    "Final validation BCE": "{:.4f}".format(diagnostics["validation_loss"][-1])
                }
                for name, diagnostics in curve_diagnostics.items()
                if name in curve_names
            ]
            st.dataframe(comparison_rows, hide_index=True)

        with tab3:
            render_spatial_card(
                "Leakage-Free OOF Stacking Meta-Learner Diagnostics",
                "Inspect six base-model contributions, fold isolation audits, out-of-fold coverage, and holdout comparison without fitting the meta-learner on in-fold predictions."
            )
            stacking = state["stacking_ensemble"]
            fold_rows = [
                {
                    "Fold": audit["fold"],
                    "Base-model training rows": audit["training_rows"],
                    "OOF validation rows": audit["validation_rows"],
                    "Train/validation overlap": audit["train_validation_overlap"]
                }
                for audit in stacking["fold_audit"]
            ]
            st.dataframe(fold_rows, hide_index=True)
            oof_count = len(stacking["oof_fold_index"])
            all_oof_assigned = all(index is not None for index in stacking["oof_fold_index"])
            if stacking["out_of_fold_only"] and all_oof_assigned and all(
                row["Train/validation overlap"] == 0 for row in fold_rows
            ):
                st.success(
                    "Leakage audit passed: all {} training rows have one OOF prediction and every fold has zero overlap.".format(
                        oof_count
                    )
                )
            else:
                st.error("The OOF stacking fold audit found incomplete coverage or training/validation overlap.")
            threshold_columns = st.columns(2)
            threshold_columns[0].metric(
                "OOF-selected decision threshold",
                "{:.3f}".format(stacking["decision_threshold"])
            )
            threshold_columns[1].metric(
                "OOF threshold-tuning F1",
                "{:.2f}%".format(stacking["threshold_training_metrics"]["f1_score"] * 100)
            )

            meta_weights = stacking["meta_weights"]
            meta_names = stacking["model_names"]
            weight_table = [
                {
                    "Base learner": name,
                    "Meta-learner weight": "{:.5f}".format(weight)
                }
                for name, weight in zip(meta_names, meta_weights)
            ]
            st.dataframe(weight_table, hide_index=True)
            weight_figure, weight_axis = plt.subplots(figsize=(9.5, 4.6))
            weight_axis.bar(
                meta_names,
                meta_weights,
                color=["#2676A5" if weight >= 0 else "#D64545" for weight in meta_weights],
                edgecolor="#FFFFFF",
                linewidth=0.7
            )
            weight_axis.axhline(0.0, color="#475569", linewidth=0.9)
            weight_axis.set_ylabel("L2-regularized logistic weight")
            weight_axis.set_title("Learned OOF Meta-Learner Contributions")
            weight_axis.tick_params(axis="x", rotation=30)
            weight_axis.grid(axis="y", color="#DCE3E8", linewidth=0.7)
            weight_figure.tight_layout()
            st.pyplot(weight_figure)
            st.caption(
                "Weights describe contribution conditional on the other base probabilities; they are not causal "
                "importance scores. Final base learners are refit on the complete training partition."
            )

            base_performance_rows = [
                {
                    "Base learner": model_name,
                    "Holdout accuracy": "{:.2f}%".format(metrics["accuracy"] * 100),
                    "Holdout F1-score": "{:.2f}%".format(metrics["f1_score"] * 100),
                    "Holdout AUC-ROC": "{:.3f}".format(metrics["auc"])
                }
                for model_name, metrics in state["stacking_base_test_metrics"].items()
            ]
            st.markdown("**Holdout performance of the six base learners:**")
            st.dataframe(base_performance_rows, hide_index=True)

            stacking_checks = state["stacking_benchmark_comparison"]
            stacking_check_rows = [
                {
                    "Metric": metric.replace("_", " ").title(),
                    "Stacking holdout score": "{:.3f}".format(result["stacking_score"]),
                    "Best base learner": result["best_individual_model"],
                    "Best base score": "{:.3f}".format(result["best_individual_score"]),
                    "Matches or exceeds": "Yes" if result["matches_or_exceeds_best"] else "No"
                }
                for metric, result in stacking_checks.items()
            ]
            st.dataframe(stacking_check_rows, hide_index=True)
            if all(result["matches_or_exceeds_best"] for result in stacking_checks.values()):
                st.success("The stack matches or exceeds the best base learner's holdout score for accuracy, F1, and AUC.")
            else:
                st.warning(
                    "The comparison reports measured holdout outcomes; the held-out test set is not used to tune "
                    "the ensemble, so matching the best individual on every metric is not guaranteed."
                )

# ---------------------------------------------------------------------------
# MODE 2: LIVE CLINICAL RISK SIMULATOR (ALL MODELS IN REAL TIME)
# ---------------------------------------------------------------------------
else:
    render_spatial_card(
        "Spatial Clinical Risk Simulator",
        "Adjust patient biomarkers below. Inputs pass through your manual categorical encoder, domain risk_factor calculator, IQR bounds, one-hot expander, and robust scaler in real time.",
        "LIVE INFERENCE ENGINE"
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        age = st.slider("Age (years)", 29, 77, 54)
        sex = st.selectbox("Sex", [1.0, 0.0], format_func=lambda x: "Male (1)" if x == 1.0 else "Female (0)")
        cp = st.selectbox("Chest Pain Type (cp)", [1.0, 2.0, 3.0, 4.0], index=3, format_func=lambda x: f"{int(x)} · {eng.CLINICAL_LABELS['cp'][x]}")
        trestbps = st.slider("Resting Blood Pressure (mm Hg)", 94, 200, 130)
        chol = st.slider("Serum Cholesterol (mg/dl)", 126, 400, 245)

    with col_b:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0.0, 1.0], format_func=lambda x: "Yes (1)" if x == 1.0 else "No (0)")
        restecg = st.selectbox("Resting ECG (restecg)", [0.0, 1.0, 2.0], format_func=lambda x: f"{int(x)} · {eng.CLINICAL_LABELS['restecg'][x]}")
        thalach = st.slider("Max Heart Rate Achieved (thalach)", 71, 202, 148)
        exang = st.selectbox("Exercise-Induced Angina (exang)", [0.0, 1.0], format_func=lambda x: "Yes (1)" if x == 1.0 else "No (0)")

    with col_c:
        oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.2, 1.2, 0.1)
        slope = st.selectbox("ST Slope (slope)", [1.0, 2.0, 3.0], index=1, format_func=lambda x: f"{int(x)} · {eng.CLINICAL_LABELS['slope'][x]}")
        ca = st.selectbox("Major Vessels Colored (ca)", [0.0, 1.0, 2.0, 3.0], format_func=lambda x: f"{int(x)} vessels")
        thal = st.selectbox("Thalassemia (thal)", [3.0, 6.0, 7.0], index=2, format_func=lambda x: f"{int(x)} · {eng.CLINICAL_LABELS['thal'][x]}")

    patient_payload = {
        "age": float(age), "sex": float(sex), "cp": float(cp),
        "trestbps": float(trestbps), "chol": float(chol), "fbs": float(fbs),
        "restecg": float(restecg), "thalach": float(thalach), "exang": float(exang),
        "oldpeak": float(oldpeak), "slope": float(slope), "ca": float(ca), "thal": float(thal)
    }
    res = eng.predict_single_patient(patient_payload, state)

    with st.container(border=True):
        st.subheader("Flagship · Out-of-Fold Stacking Meta-Ensemble")
        st.metric(
            "Stacking Meta-Ensemble prediction",
            "Heart Disease" if res["stacking_meta_ensemble_pred"] == 1 else "No Disease",
            "Probability: {:.1f}%".format(res["stacking_meta_ensemble_prob"] * 100)
        )
        st.caption(
            "The meta-learner was trained on leakage-free out-of-fold probabilities; its base learners are "
            "refit on the complete training partition for this patient-level prediction."
        )

    st.markdown("### 🧬 Real-Time Multi-Model Consensus")
    m1, m2, m3 = st.columns(3)
    m1.metric("Engineered Risk Factor", f"{res['risk_factor']:.1f} / 100")
    m2.metric("Logistic Regression", "Heart Disease" if res["lr_pred"] == 1 else "No Disease", f"Prob: {res['lr_prob']*100:.1f}%")
    m3.metric("Tuned Decision Tree", "Heart Disease" if res["dt_pred"] == 1 else "No Disease", "Rule Path")
    m4, m5, m6 = st.columns(3)
    m4.metric("Random Forest (25T)", "Heart Disease" if res["rf_pred"] == 1 else "No Disease", f"Votes: {res['rf_prob']*100:.1f}%")
    m5.metric("XGBoost (35R)", "Heart Disease" if res["xgb_pred"] == 1 else "No Disease", f"Prob: {res['xgb_prob']*100:.1f}%")
    m6.metric("Soft-Margin SVM", "Heart Disease" if res["svm_pred"] == 1 else "No Disease", f"Prob: {res['svm_prob']*100:.1f}%")
    m7, m8, m9 = st.columns(3)
    m7.metric("RBF Kernel SVM", "Heart Disease" if res["rbf_svm_pred"] == 1 else "No Disease", f"Prob: {res['rbf_svm_prob']*100:.1f}%")
    m8.metric("Optimal k-NN (k={})".format(res["optimal_knn_k"]), "Heart Disease" if res["optimal_knn_pred"] == 1 else "No Disease", f"Vote: {res['optimal_knn_prob']*100:.1f}%")
    m9.metric("Regularized Neural Network (MLP)", "Heart Disease" if res["mlp_pred"] == 1 else "No Disease", f"Prob: {res['mlp_prob']*100:.1f}%")

    st.markdown(f'<div class="path-box"><b>Tuned Decision Tree Clinical Trace:</b><br>{res["dt_path"]}</div>', unsafe_allow_html=True)
    st.caption("Soft-Margin SVM signed margin: {:.4f}".format(res["svm_margin"]))
