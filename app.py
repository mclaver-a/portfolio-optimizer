import streamlit as st
import pandas as pd
from src.engine import PortfolioEngine
from src.visualizer import plot_efficient_frontier_mpl, plot_interactive_frontier, plot_backtest_plotly
import math

st.set_page_config(page_title="QuantEngine v1.0", layout="wide")
st.title("Quantitative Portfolio Engine")

universes = {
    "War Economy": ['ITA', 'DFEN', 'XOM', 'GC=F', 'NOC', 'LMT', 'CL=F'],
    "Tech/AI": ['NVDA', 'MSFT', 'GOOGL', 'AMD', 'ASML', 'TSM', 'QQQ'],
    "Inflation Hedge": ['GC=F', 'TIP', 'VNQ', 'BTC-USD', 'DBA']
}

# --- SIDEBAR ---
st.sidebar.header("Portfolio Configuration")
st.sidebar.subheader("Asset Selection")

# Create a "Mega Universe" by combining all themes
all_themes_assets = list(set([item for sublist in universes.values() for item in sublist]))

selection_mode = st.sidebar.radio("Selection Mode", ["I know my tickers", "Market Themes", "Global Scan"])

if selection_mode == "I know my tickers":
    tickers_str = st.sidebar.text_input("Manual Tickers (e.g. QQQ, TSLA, GC=F)", "AAPL, MSFT, BTC-USD")
    assets = [t.strip().upper() for t in tickers_str.split(",")]

elif selection_mode == "Market Themes":
    theme = st.sidebar.selectbox("Choose a Theme", list(universes.keys()))
    assets = universes[theme]

else: # Global Scan mode
    st.sidebar.info("Will scan 20+ assets across all themes to find the top 5 performers.")
    assets = all_themes_assets

# 2. MOMENTUM SCANNER (Refined logic)
# This will only trigger during the 'Execute' phase to keep the UI fast
apply_scanner = st.sidebar.checkbox("Apply Momentum Scanner (Auto-filter Top 5)")

# 3. OTHER PARAMETERS
years_back = st.sidebar.slider(
    "History for Optimization (Years)", 1, 5, 3,
    help="Longer history is more stable; shorter history is more sensitive to recent market shifts.")
num_sims = st.sidebar.select_slider("Monte Carlo Iterations", options=[10000, 50000, 100000], value=50000)
rf_rate = st.sidebar.number_input("Risk-Free Rate (%)", value=2.0, step=0.1) / 100

st.sidebar.subheader("Risk Management")
max_w_limit = st.sidebar.slider(
    "Maximum Weight per Asset (%)", 10, 100, 35,
    help="Prevents the model from putting too much money into a single asset. 20-40% is recommended for safety.")
do_rebalance = st.sidebar.checkbox("Run Monthly Rebalancing (Adaptive)")

# --- EXECUTION ---
if st.sidebar.button("Execute Analysis"):
    # Create the engine
    engine = PortfolioEngine(assets, risk_free_rate=rf_rate)

    with st.spinner("Processing Market Data..."):
        # If scanner is checked, filter assets first
        if apply_scanner:
            min_required = math.ceil(100 / max_w_limit)
            num_to_pick = max(5, min_required) # Pick 5, or more if constraint requires it

            assets = engine.scan_universe(assets, top_n=num_to_pick)
            st.info(f"🔍 **Scanner Result:** Kept the top {num_to_pick} assets based on Sharpe Ratio.")

        engine.fetch_data(years_back=years_back)
        engine.run_simulation(num_portfolios=num_sims)
        decimal_max_weight = max_w_limit / 100.0
        engine.run_optimization_solver(max_weight=decimal_max_weight)
        engine.run_backtest()

        if do_rebalance:
            engine.run_rebalanced_backtest(max_weight=decimal_max_weight)

    # --- UI LAYOUT ---
    col1, col2 = st.columns([2, 1])
    final_assets = engine.tickers
    with col1:
        tab_inter, tab_static = st.tabs(["✨ Interactive Frontier", "📊 Static Plot"])

        with tab_inter:
            # Pass final_assets here to keep names aligned with dots
            fig_plotly = plot_interactive_frontier(engine.results, engine.optimal_portfolios, engine.weights_record, final_assets)
            st.plotly_chart(fig_plotly, width="stretch")

        with tab_static:
            fig_mpl = plot_efficient_frontier_mpl(engine.results, engine.optimal_portfolios, final_assets)
            st.pyplot(fig_mpl)

        st.subheader("Historical Performance")
        fig_bt = plot_backtest_plotly(engine.ms_wealth, engine.mv_wealth, engine.bench_wealth)

        if do_rebalance and getattr(engine, 'rebalanced_wealth', None) is not None:
            import plotly.graph_objects as go
            fig_bt.add_trace(go.Scatter(x=engine.rebalanced_wealth.index, y=engine.rebalanced_wealth, name="Active (Rebalanced)", line=dict(color='gold', width=3)))

        st.plotly_chart(fig_bt, width="stretch")

    with col2:
        st.subheader("Strategy Report")
        st.table(pd.DataFrame(engine.get_backtest_report()).T)

        st.subheader("Max Sharpe Allocation")

        # THE FIX: Always pull weights directly from the dictionary keys
        # to ensure names and numbers are locked together
        ms_weights = engine.optimal_portfolios['max_sharpe']['weights']

        # Convert dictionary to DataFrame
        w_df = pd.DataFrame.from_dict(ms_weights, orient='index', columns=['Weight'])

        # Plot the bar chart
        st.bar_chart(w_df, width="stretch")

        with st.expander("Numerical Weights"):
            # Format as percentage for the table
            st.write(w_df.style.format("{:.2%}"))

        with st.expander("📝 Today's Paper Trading Signal"):
            st.write(f"Based on data up to: {engine.actual_end}")
            # Show sorted table
            st.table(w_df.sort_values(by="Weight", ascending=False).style.format("{:.2%}"))
