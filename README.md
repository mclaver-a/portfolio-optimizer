***

# Quantitative Portfolio Optimizer & Strategy Backtester

This project is a high-performance investment tool that implements Modern Portfolio Theory (MPT) to identify optimal asset allocations. It bridges the gap between economic theory and software engineering, evolving from a basic Monte Carlo simulation into a professional-grade optimization engine.

### Project Context
As an Economics graduate (UPF) and a student at 42 Barcelona (C/C++), I built this tool to provide actionable, regime-aware data. The project moves beyond the textbook "static" Markowitz model by incorporating dynamic market scanning and adaptive rebalancing to handle modern volatile environments.

### Core Features

*   **Dual-Layer Optimization:** 
    *   **Monte Carlo Simulation:** Generates up to 100,000 random portfolios to visualize the Efficient Frontier.
    *   **SLSQP Solver:** Uses the Scipy `minimize` library to solve for the global mathematical optimum (Max Sharpe Ratio), incorporating concentration constraints to ensure realistic diversification.
*   **Regime Discovery (Momentum Scanner):** To combat "asset dogmatism," the tool includes a scanner that analyzes a broad universe of assets and automatically filters for the top performers based on recent risk-adjusted momentum.
*   **Advanced Backtesting Suite:**
    *   **Static vs. Active Comparison:** Compares a "buy and hold" optimized strategy against a "Monthly Rebalanced" strategy.
    *   **Walk-Forward Analysis:** The active rebalancer simulates a real-world bot that re-optimizes every 30 days, adapting to new market data.
    *   **Transaction Cost Modeling:** Includes turnover-based fee calculations and "Churn Penalties" (Regularization) to prevent over-trading in noisy markets.
*   **Interactive Dashboard:** A Streamlit-based interface with WebGL-accelerated Plotly charts, allowing for real-time sensitivity analysis of look-back periods and risk-free rates.

### Technical Implementation

Leveraging my background in low-level systems, I prioritized computational efficiency:

1.  **Vectorized Engine:** I replaced standard Python loops with NumPy matrix operations (e.g., `einsum`) to calculate 100,000 portfolios in a fraction of a second.
2.  **Regime Awareness:** The engine uses **EWMA (Exponentially Weighted Moving Average)** for mean returns and covariance. This ensures the model prioritizes recent market shocks (like the 2025-2026 trade conflicts) without discarding long-term data.
3.  **Encapsulation:** The logic is organized into a modular `PortfolioEngine` class, separating data ingestion, mathematical optimization, and performance reporting.
4.  **UI Performance:** To maintain a "fluid" feel, the interactive frontier samples data from the 100,000-point simulation, balancing visual density with browser rendering speed.

### How to Run

1. Clone the repository: `git clone https://github.com/mclaver-a/portfolio-optimizer.git`
2. Create a virtual environment: `python3 -m venv venv && source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Launch the dashboard: `streamlit run app.py`

### Future Roadmap
*   **Risk Parity Allocation:** Adding a strategy that balances the "Risk Contribution" of each asset rather than just maximizing returns.
*   **Black-Litterman Integration:** Allowing for "Subjective Views" to be blended with historical data.
*   **Portfolio Export:** Generating PDF-ready institutional reports for a given strategy.

***
