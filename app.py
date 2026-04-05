import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

from simulation import run_simulation, compute_params_from_csv, optimal_order_quantity

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetailSim · Monte Carlo Platform",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #090e1a;
    color: #e2e8f0;
}
.stApp { background-color: #090e1a; }
section[data-testid="stSidebar"] {
    background: #0d1526;
    border-right: 1px solid #1e2d4a;
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

/* ── Hero header ── */
.hero {
    background: linear-gradient(135deg, #0f2044 0%, #0a1628 50%, #060d1c 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 36px 40px 28px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(56,189,248,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 30%;
    width: 160px; height: 160px;
    background: radial-gradient(circle, rgba(99,102,241,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-tag {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 3px;
    color: #38bdf8;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    color: #f0f9ff;
    margin: 0 0 8px;
    line-height: 1.1;
}
.hero h1 span { color: #38bdf8; }
.hero-sub {
    font-size: 1rem;
    color: #94a3b8;
    max-width: 560px;
    line-height: 1.6;
}
.hero-badges {
    display: flex;
    gap: 10px;
    margin-top: 18px;
    flex-wrap: wrap;
}
.badge {
    background: rgba(56,189,248,0.1);
    border: 1px solid rgba(56,189,248,0.25);
    color: #7dd3fc;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    padding: 4px 12px;
    border-radius: 100px;
    letter-spacing: 1px;
}

/* ── Metric cards ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 24px;
}
.metric-card {
    background: #0d1526;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #2d4a6e; }
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}
.metric-card.green::before  { background: linear-gradient(90deg, #22c55e, transparent); }
.metric-card.red::before    { background: linear-gradient(90deg, #ef4444, transparent); }
.metric-card.blue::before   { background: linear-gradient(90deg, #38bdf8, transparent); }
.metric-card.amber::before  { background: linear-gradient(90deg, #f59e0b, transparent); }
.metric-card.purple::before { background: linear-gradient(90deg, #a78bfa, transparent); }
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 8px;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1;
}
.metric-sub {
    font-size: 12px;
    color: #475569;
    margin-top: 6px;
    font-family: 'DM Mono', monospace;
}
.metric-icon {
    position: absolute;
    top: 18px; right: 18px;
    font-size: 1.3rem;
    opacity: 0.35;
}

/* ── Section headers ── */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 28px 0 14px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #1e2d4a, transparent);
}

/* ── Risk gauge ── */
.risk-row {
    display: flex;
    gap: 12px;
    margin-bottom: 22px;
}
.risk-card {
    flex: 1;
    background: #0d1526;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}
.risk-pct {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 6px;
}
.risk-lbl {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #64748b;
}
.risk-bar {
    height: 4px;
    border-radius: 2px;
    margin: 10px 0 4px;
}

/* ── Insight box ── */
.insight-box {
    background: linear-gradient(135deg, #0f2044, #0a1628);
    border: 1px solid #1e3a5f;
    border-left: 3px solid #38bdf8;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 16px 0;
    font-size: 0.9rem;
    line-height: 1.7;
    color: #94a3b8;
}
.insight-box strong { color: #38bdf8; }

/* ── Sidebar inputs ── */
.sidebar-section {
    font-family: 'Syne', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #38bdf8 !important;
    margin: 20px 0 8px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1e2d4a;
}

/* ── Streamlit overrides ── */
.stSlider > div > div > div { background: #1e3a5f !important; }
.stSlider > div > div > div > div { background: #38bdf8 !important; }
div[data-testid="stNumberInput"] input {
    background: #0d1526 !important;
    border: 1px solid #1e2d4a !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}
div[data-testid="stSelectbox"] > div {
    background: #0d1526 !important;
    border: 1px solid #1e2d4a !important;
    border-radius: 8px !important;
}
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #0369a1, #0284c7) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 14px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 1px !important;
    transition: all 0.2s !important;
    margin-top: 8px !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0284c7, #0369a1) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(56,189,248,0.25) !important;
}
.stTabs [data-baseweb="tab-list"] {
    background: #0d1526;
    border-radius: 10px;
    border: 1px solid #1e2d4a;
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #64748b !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 1px !important;
}
.stTabs [aria-selected="true"] {
    background: #1e3a5f !important;
    color: #38bdf8 !important;
}
.stDataFrame { border-radius: 10px; overflow: hidden; }
.uploadedFile { background: #0d1526 !important; border: 1px solid #1e2d4a !important; border-radius: 8px !important; }
div[data-testid="stFileUploader"] {
    background: #0d1526;
    border: 1px dashed #1e3a5f;
    border-radius: 10px;
    padding: 10px;
}
.stAlert { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)


# ── Matplotlib dark style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#090e1a",
    "axes.facecolor":    "#0d1526",
    "axes.edgecolor":    "#1e2d4a",
    "axes.labelcolor":   "#94a3b8",
    "axes.grid":         True,
    "grid.color":        "#1e2d4a",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "xtick.color":       "#64748b",
    "ytick.color":       "#64748b",
    "text.color":        "#e2e8f0",
    "font.family":       "monospace",
    "legend.facecolor":  "#0d1526",
    "legend.edgecolor":  "#1e2d4a",
})


# ── Helper: format currency ────────────────────────────────────────────────────
def fmt(val, prefix="£"):
    if abs(val) >= 1000:
        return f"{prefix}{val:,.0f}"
    return f"{prefix}{val:.2f}"


def color_for_profit(val):
    return "#22c55e" if val >= 0 else "#ef4444"


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="sidebar-section">⚙ Input Mode</div>', unsafe_allow_html=True)
    input_mode = st.radio(
        "Input Mode", ["Manual Inputs", "Upload CSV"],
        label_visibility="collapsed"
    )

    st.markdown('<div class="sidebar-section">📦 Product & Demand</div>', unsafe_allow_html=True)

    if input_mode == "Manual Inputs":
        mean_demand = st.number_input("Average Monthly Demand (units)", min_value=1.0,
                                      max_value=100000.0, value=200.0, step=10.0)
        std_demand  = st.number_input("Demand Std Deviation (units)",   min_value=0.1,
                                      max_value=50000.0,  value=40.0,  step=5.0)
        uploaded_df = None
        sales_col   = None

    else:
        uploaded_file = st.file_uploader("Upload Sales CSV", type=["csv"])
        uploaded_df   = None
        mean_demand   = 200.0
        std_demand    = 40.0

        if uploaded_file:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                st.success(f"✓ {len(uploaded_df)} rows loaded")
                numeric_cols = uploaded_df.select_dtypes(include=np.number).columns.tolist()
                if numeric_cols:
                    sales_col   = st.selectbox("Select Sales Column", numeric_cols)
                    mean_demand, std_demand = compute_params_from_csv(uploaded_df, sales_col)
                    st.info(f"μ = {mean_demand:.1f} · σ = {std_demand:.1f}")
                else:
                    st.warning("No numeric columns found.")
                    sales_col = None
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
                sales_col = None
        else:
            sales_col = None

    st.markdown('<div class="sidebar-section">💰 Financial Inputs</div>', unsafe_allow_html=True)
    order_quantity  = st.number_input("Order Quantity (units)",    min_value=1.0,
                                      max_value=100000.0, value=220.0,  step=10.0)
    selling_price   = st.number_input("Selling Price per Unit (£)", min_value=0.01,
                                      max_value=100000.0, value=25.0,   step=0.5)
    cost_price      = st.number_input("Cost Price per Unit (£)",    min_value=0.01,
                                      max_value=100000.0, value=10.0,   step=0.5)

    st.markdown('<div class="sidebar-section">⚠ Cost Parameters</div>', unsafe_allow_html=True)
    holding_cost    = st.number_input("Holding Cost per Leftover Unit (£)", min_value=0.0,
                                      value=0.5, step=0.1)
    stockout_pen    = st.number_input("Stockout Penalty per Lost Unit (£)",  min_value=0.0,
                                      value=2.0, step=0.1)

    st.markdown('<div class="sidebar-section">🎲 Simulation</div>', unsafe_allow_html=True)
    n_sims = st.select_slider("Number of Simulations",
                              options=[1000, 5000, 10000, 25000, 50000],
                              value=10000)

    run_btn = st.button("▶  RUN SIMULATION")


# ══════════════════════════════════════════════════════════════════════════════
#  HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <div class="hero-tag">BU7081 · Data Analytics Platform · Monte Carlo Engine</div>
  <h1>Retail<span>Sim</span></h1>
  <div class="hero-sub">
    Simulate thousands of demand futures. Quantify your inventory risk.
    Make smarter purchasing decisions — backed by probability, not guesswork.
  </div>
  <div class="hero-badges">
    <span class="badge">MONTE CARLO SIMULATION</span>
    <span class="badge">10,000 SCENARIOS</span>
    <span class="badge">RISK QUANTIFICATION</span>
    <span class="badge">SMALL RETAIL</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LOGIC
# ══════════════════════════════════════════════════════════════════════════════
if run_btn or "results" in st.session_state:

    if run_btn:
        with st.spinner("Running simulation…"):
            results = run_simulation(
                mean_demand, std_demand, order_quantity,
                selling_price, cost_price,
                holding_cost, stockout_pen, n_sims
            )
            opt = optimal_order_quantity(
                mean_demand, std_demand, selling_price,
                cost_price, holding_cost, stockout_pen, n_sims
            )
        st.session_state["results"] = results
        st.session_state["opt"]     = opt
    else:
        results = st.session_state["results"]
        opt     = st.session_state["opt"]

    ep = results["expected_profit"]

    # ── KPI Cards ────────────────────────────────────────────────────────────
    profit_color = "green" if ep >= 0 else "red"
    st.markdown(f"""
    <div class="metric-grid">
      <div class="metric-card {profit_color}">
        <div class="metric-icon">{'💰' if ep >= 0 else '📉'}</div>
        <div class="metric-label">Expected Profit</div>
        <div class="metric-value" style="color:{'#22c55e' if ep>=0 else '#ef4444'}">{fmt(ep)}</div>
        <div class="metric-sub">median {fmt(results['median_profit'])}</div>
      </div>
      <div class="metric-card blue">
        <div class="metric-icon">🎯</div>
        <div class="metric-label">Profit Probability</div>
        <div class="metric-value" style="color:#38bdf8">{results['prob_profit']:.1f}%</div>
        <div class="metric-sub">across {n_sims:,} trials</div>
      </div>
      <div class="metric-card red">
        <div class="metric-icon">⚠️</div>
        <div class="metric-label">Loss Probability</div>
        <div class="metric-value" style="color:#ef4444">{results['prob_loss']:.1f}%</div>
        <div class="metric-sub">scenarios with loss</div>
      </div>
      <div class="metric-card amber">
        <div class="metric-icon">📦</div>
        <div class="metric-label">Stockout Risk</div>
        <div class="metric-value" style="color:#f59e0b">{results['prob_stockout']:.1f}%</div>
        <div class="metric-sub">demand exceeds stock</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Risk Row ─────────────────────────────────────────────────────────────
    inv  = results["total_investment"]
    maxr = results["max_possible_revenue"]

    st.markdown(f"""
    <div class="risk-row">
      <div class="risk-card">
        <div class="risk-pct" style="color:#22c55e">{results['prob_profit']:.0f}%</div>
        <div class="risk-bar" style="background:linear-gradient(90deg,#22c55e {results['prob_profit']:.0f}%,#1e2d4a 0%)"></div>
        <div class="risk-lbl">PROFIT CHANCE</div>
      </div>
      <div class="risk-card">
        <div class="risk-pct" style="color:#ef4444">{results['prob_loss']:.0f}%</div>
        <div class="risk-bar" style="background:linear-gradient(90deg,#ef4444 {results['prob_loss']:.0f}%,#1e2d4a 0%)"></div>
        <div class="risk-lbl">LOSS CHANCE</div>
      </div>
      <div class="risk-card">
        <div class="risk-pct" style="color:#f59e0b">{results['prob_stockout']:.0f}%</div>
        <div class="risk-bar" style="background:linear-gradient(90deg,#f59e0b {results['prob_stockout']:.0f}%,#1e2d4a 0%)"></div>
        <div class="risk-lbl">STOCKOUT RISK</div>
      </div>
      <div class="risk-card">
        <div class="risk-pct" style="color:#a78bfa">{results['prob_excess']:.0f}%</div>
        <div class="risk-bar" style="background:linear-gradient(90deg,#a78bfa {results['prob_excess']:.0f}%,#1e2d4a 0%)"></div>
        <div class="risk-lbl">EXCESS STOCK</div>
      </div>
      <div class="risk-card">
        <div class="risk-pct" style="color:#38bdf8">{fmt(inv)}</div>
        <div class="risk-bar" style="background:linear-gradient(90deg,#38bdf8 60%,#1e2d4a 0%)"></div>
        <div class="risk-lbl">TOTAL INVESTMENT</div>
      </div>
      <div class="risk-card">
        <div class="risk-pct" style="color:#34d399">{fmt(maxr)}</div>
        <div class="risk-bar" style="background:linear-gradient(90deg,#34d399 70%,#1e2d4a 0%)"></div>
        <div class="risk-lbl">MAX REVENUE</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── AI Insight ────────────────────────────────────────────────────────────
    verdict = "PROFITABLE" if ep >= 0 else "LOSS-MAKING"
    risk_level = (
        "LOW RISK"    if results["prob_loss"] < 15 else
        "MEDIUM RISK" if results["prob_loss"] < 35 else
        "HIGH RISK"
    )
    st.markdown(f"""
    <div class="insight-box">
      <strong>📊 Simulation Insight —</strong>
      Ordering <strong>{int(order_quantity)} units</strong> at £{cost_price:.2f}/unit with an average demand
      of <strong>{mean_demand:.0f} ± {std_demand:.0f} units</strong> results in a
      <strong style="color:{'#22c55e' if ep>=0 else '#ef4444'}">{verdict}</strong> outcome on average
      ({fmt(ep)} expected profit). The scenario is classified as
      <strong style="color:#f59e0b">{risk_level}</strong> with a {results['prob_loss']:.1f}% chance of loss.
      The 90% confidence interval for profit is <strong>{fmt(results['profit_5th'])}</strong> to
      <strong>{fmt(results['profit_95th'])}</strong>.
      Optimal order quantity suggested by the engine: <strong>{opt['optimal_qty']} units</strong>
      (expected profit: {fmt(opt['optimal_expected_profit'])}).
    </div>
    """, unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈  Profit Distribution",
        "🎯  Optimal Order Qty",
        "📊  Demand Analysis",
        "🗂  Data Table"
    ])

    # ── TAB 1: Profit Distribution ─────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-header">Profit Distribution Across All Simulations</div>',
                    unsafe_allow_html=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.patch.set_facecolor("#090e1a")

        profits = results["profit_distribution"]

        # Histogram
        ax = axes[0]
        n_bins = 60
        counts, bins, patches = ax.hist(profits, bins=n_bins, edgecolor="none", alpha=0.9)
        for patch, left in zip(patches, bins[:-1]):
            patch.set_facecolor("#22c55e" if left >= 0 else "#ef4444")
        ax.axvline(ep, color="#38bdf8", linewidth=2, linestyle="--", label=f"Expected: {fmt(ep)}")
        ax.axvline(0,  color="#ffffff",  linewidth=1, linestyle=":",  alpha=0.4, label="Break-even")
        ax.axvspan(results["profit_5th"], results["profit_95th"],
                   alpha=0.07, color="#38bdf8", label="90% CI")
        ax.set_xlabel("Profit (£)")
        ax.set_ylabel("Frequency")
        ax.set_title("Profit Distribution", color="#e2e8f0", fontsize=13, pad=12)
        ax.legend(fontsize=9)

        # CDF
        ax2 = axes[1]
        sorted_p = np.sort(profits)
        cdf = np.arange(1, len(sorted_p) + 1) / len(sorted_p)
        ax2.plot(sorted_p, cdf * 100, color="#38bdf8", linewidth=2)
        ax2.fill_between(sorted_p, cdf * 100, alpha=0.08, color="#38bdf8")
        ax2.axvline(0, color="#ef4444", linewidth=1, linestyle="--", alpha=0.7, label="Break-even")
        ax2.axhline(results["prob_loss"], color="#f59e0b", linewidth=1,
                    linestyle=":", alpha=0.7, label=f"Loss prob {results['prob_loss']:.1f}%")
        ax2.set_xlabel("Profit (£)")
        ax2.set_ylabel("Cumulative Probability (%)")
        ax2.set_title("Cumulative Distribution (CDF)", color="#e2e8f0", fontsize=13, pad=12)
        ax2.legend(fontsize=9)

        plt.tight_layout(pad=2)
        st.pyplot(fig)
        plt.close()

    # ── TAB 2: Optimal Order Quantity ──────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">Expected Profit vs Order Quantity</div>',
                    unsafe_allow_html=True)

        fig2, ax3 = plt.subplots(figsize=(14, 5))
        fig2.patch.set_facecolor("#090e1a")

        cands   = np.array(opt["candidates"])
        profits_opt = np.array(opt["profits"])

        ax3.plot(cands, profits_opt, color="#38bdf8", linewidth=2.5, zorder=3)
        ax3.fill_between(cands, profits_opt, alpha=0.1, color="#38bdf8")

        opt_idx = np.argmax(profits_opt)
        ax3.scatter([cands[opt_idx]], [profits_opt[opt_idx]],
                    color="#22c55e", s=120, zorder=5, label=f"Optimal: {opt['optimal_qty']} units")
        ax3.axvline(order_quantity, color="#f59e0b", linewidth=1.5,
                    linestyle="--", label=f"Your order: {int(order_quantity)} units")
        ax3.axhline(0, color="#ffffff", linewidth=1, linestyle=":", alpha=0.3)

        ax3.set_xlabel("Order Quantity (units)")
        ax3.set_ylabel("Expected Profit (£)")
        ax3.set_title("Find Your Sweet Spot — Expected Profit vs Order Quantity",
                      color="#e2e8f0", fontsize=13, pad=12)
        ax3.legend(fontsize=10)

        plt.tight_layout(pad=2)
        st.pyplot(fig2)
        plt.close()

        col1, col2, col3 = st.columns(3)
        col1.metric("Optimal Order Qty",        f"{opt['optimal_qty']} units")
        col2.metric("Optimal Expected Profit",   fmt(opt['optimal_expected_profit']))
        col3.metric("Your Order Expected Profit", fmt(results['expected_profit']))

    # ── TAB 3: Demand Analysis ─────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-header">Demand & Inventory Breakdown</div>',
                    unsafe_allow_html=True)

        fig3, axes3 = plt.subplots(1, 3, figsize=(14, 4.5))
        fig3.patch.set_facecolor("#090e1a")

        # Demand histogram
        ax = axes3[0]
        ax.hist(results["demand_distribution"], bins=50,
                color="#38bdf8", alpha=0.8, edgecolor="none")
        ax.axvline(mean_demand,    color="#22c55e", linewidth=2, linestyle="--", label="Mean demand")
        ax.axvline(order_quantity, color="#f59e0b", linewidth=2, linestyle="--", label="Order qty")
        ax.set_title("Demand Distribution", color="#e2e8f0", fontsize=11)
        ax.set_xlabel("Units")
        ax.legend(fontsize=8)

        # Leftover histogram
        ax2 = axes3[1]
        ax2.hist(results["leftover_distribution"], bins=50,
                 color="#a78bfa", alpha=0.8, edgecolor="none")
        ax2.set_title("Unsold (Leftover) Stock", color="#e2e8f0", fontsize=11)
        ax2.set_xlabel("Units")
        ax2.axvline(results["avg_leftover"], color="#f59e0b",
                    linewidth=2, linestyle="--", label=f"Avg: {results['avg_leftover']:.0f}")
        ax2.legend(fontsize=8)

        # Stockout histogram
        ax3_ = axes3[2]
        ax3_.hist(results["stockout_distribution"], bins=50,
                  color="#ef4444", alpha=0.8, edgecolor="none")
        ax3_.set_title("Stockout Units (Lost Sales)", color="#e2e8f0", fontsize=11)
        ax3_.set_xlabel("Units")
        ax3_.axvline(results["avg_stockout"], color="#f59e0b",
                     linewidth=2, linestyle="--", label=f"Avg: {results['avg_stockout']:.0f}")
        ax3_.legend(fontsize=8)

        plt.tight_layout(pad=2)
        st.pyplot(fig3)
        plt.close()

    # ── TAB 4: Data Table ──────────────────────────────────────────────────
    with tab4:
        st.markdown('<div class="section-header">Summary Statistics</div>',
                    unsafe_allow_html=True)

        summary_data = {
            "Metric": [
                "Expected Profit", "Median Profit", "Profit Std Dev",
                "5th Percentile (Worst 5%)", "95th Percentile (Best 5%)",
                "Probability of Profit", "Probability of Loss",
                "Probability of Stockout", "Probability of Excess Stock",
                "Average Units Sold", "Average Leftover Stock", "Average Stockout Units",
                "Break-even Demand", "Total Investment", "Max Possible Revenue", "Max Possible Profit",
                "Optimal Order Quantity"
            ],
            "Value": [
                fmt(results["expected_profit"]),
                fmt(results["median_profit"]),
                fmt(results["profit_std"]),
                fmt(results["profit_5th"]),
                fmt(results["profit_95th"]),
                f"{results['prob_profit']:.2f}%",
                f"{results['prob_loss']:.2f}%",
                f"{results['prob_stockout']:.2f}%",
                f"{results['prob_excess']:.2f}%",
                f"{results['avg_units_sold']:.1f} units",
                f"{results['avg_leftover']:.1f} units",
                f"{results['avg_stockout']:.1f} units",
                f"{results['break_even_demand']:.1f} units",
                fmt(results["total_investment"]),
                fmt(results["max_possible_revenue"]),
                fmt(results["max_possible_profit"]),
                f"{opt['optimal_qty']} units"
            ]
        }

        df_summary = pd.DataFrame(summary_data)
        st.dataframe(df_summary, width="stretch", hide_index=True)

        csv_out = df_summary.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download Results CSV", csv_out,
                           file_name="montecarlo_results.csv", mime="text/csv")

        if uploaded_df is not None:
            st.markdown('<div class="section-header">Your Uploaded Data (Preview)</div>',
                        unsafe_allow_html=True)
            st.dataframe(uploaded_df.head(50), width="stretch")

else:
    # ── Welcome state ─────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    for col, icon, title, desc in [
        (col1, "🎲", "Monte Carlo Engine",
         "10,000+ randomised demand scenarios simulate your entire risk landscape"),
        (col2, "📊", "Risk Quantification",
         "Get exact probabilities of loss, stockout, and excess inventory"),
        (col3, "🎯", "Optimal Order Finder",
         "Automatically finds the order quantity that maximises expected profit"),
    ]:
        col.markdown(f"""
        <div class="metric-card blue" style="text-align:center;padding:30px 20px;">
          <div style="font-size:2.2rem;margin-bottom:14px">{icon}</div>
          <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:1rem;
                      color:#e2e8f0;margin-bottom:8px">{title}</div>
          <div style="font-size:0.85rem;color:#64748b;line-height:1.6">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box" style="margin-top:24px;text-align:center">
      <strong>👈 Configure your inputs in the sidebar and click RUN SIMULATION to begin.</strong><br>
      Choose Manual Inputs for quick analysis, or upload a CSV of your historical sales for real data-driven simulation.
    </div>
    """, unsafe_allow_html=True)
