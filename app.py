import streamlit as st
import pandas as pd
from src.engine import PortfolioEngine
from src.visualizer import plot_efficient_frontier_mpl, plot_interactive_frontier, plot_backtest_plotly

st.set_page_config(page_title="QuantEngine v1.0", layout="wide")

st.title("Quantitative Portfolio Engine")

# Sidebar Configuration
st.sidebar.header("Portfolio Configuration")

# Input for assets
tickers_input = st.sidebar.text_input("Assets (comma separated)", "AAPL, NVDA, BTC-USD, GC=F, MSFT")
assets = [t.strip().upper() for t in tickers_input.split(",")]

# Control the lookback period (The one I accidentally removed)
years_back = st.sidebar.slider("History for Optimization (Years)", 1, 5, 3)

# Control the simulation density
num_sims = st.sidebar.select_slider("Monte Carlo Iterations", options=[10000, 50000, 100000], value=50000)

# Control the Risk-Free Rate for Sharpe math
rf_rate = st.sidebar.number_input("Risk-Free Rate (%)", value=2.0, step=0.1) / 100

if st.sidebar.button("Run Engine"):
    # Pass the RF rate to the engine
    engine = PortfolioEngine(assets, risk_free_rate=rf_rate)

    with st.spinner("Crunching data..."):
        # Use the years_back slider value here
        engine.fetch_data(years_back=years_back)
        engine.run_simulation(num_portfolios=num_sims)
        engine.run_optimization_solver()
        engine.run_backtest()

    # --- UI LAYOUT ---
    col1, col2 = st.columns([2, 1])

    with col1:
        # TABS for Frontier Visualization
        tab_inter, tab_static = st.tabs(["✨ Interactive Frontier", "📊 Static Plot"])

        with tab_inter:
            fig_plotly = plot_interactive_frontier(engine.results, engine.optimal_portfolios, engine.weights_record, assets)
            st.plotly_chart(fig_plotly, width='stretch')

        with tab_static:
            fig_mpl = plot_efficient_frontier_mpl(engine.results, engine.optimal_portfolios, assets)
            st.pyplot(fig_mpl)

        # Backtest Chart
        st.subheader("Historical Performance")
        fig_bt = plot_backtest_plotly(engine.ms_wealth, engine.mv_wealth, engine.bench_wealth)
        st.plotly_chart(fig_bt, width='stretch')

    with col2:
        st.subheader("Backtest Metrics")
        st.table(pd.DataFrame(engine.get_backtest_report()).T)

        # Max Sharpe Weights (Cleaner Horizontal Bar Chart)
        st.subheader("Optimal Allocation")
        w_df = pd.DataFrame(engine.optimal_portfolios['max_sharpe']['weights'].values(),
                           index=assets, columns=["Weight"])
        st.bar_chart(w_df)

        with st.expander("View Numerical Weights"):
            st.write(pd.DataFrame(engine.optimal_portfolios['max_sharpe']['weights'], index=["Allocation"]).T)
