# Quantitative Portfolio Optimizer

This project is a Python-based investment tool that implements Modern Portfolio Theory (MPT) to find optimal asset allocations. It was built to bridge the gap between financial theory and software engineering, moving from a simple Monte Carlo simulation to a professional-grade optimization engine.

### Project Context
As an Economics graduate with a background in low-level programming (C/C++), I wanted to build a tool that didn't just "show a graph," but actually provided actionable data. The core of this project is the Markowitz Efficient Frontier—a model that calculates the best possible return for a specific level of risk.

### Core Features

*   **Dual-Layer Optimization:** 
    *   **Monte Carlo Simulation:** Generates up to 100,000 random portfolios to visualize the "Efficient Frontier" cloud.
    *   **SLSQP Solver:** Uses the Scipy `minimize` library to find the mathematically perfect "Global Optimum" for the Sharpe Ratio, bypassing the limitations of random guessing.
*   **Vectorized Calculations:** To avoid the performance bottlenecks typical of Python, I used NumPy for vectorized matrix multiplications. This allowed me to scale the simulation from 5,000 to 100,000 portfolios while maintaining a fast execution time.
*   **Out-of-Sample Backtesting:** The tool splits historical data into an "Optimization Period" and a "Testing Period." This allows for a real-world comparison between the Optimized strategy, a Minimum Volatility strategy, and an Equal-Weighted benchmark.
*   **Interactive Dashboard:** Built with Streamlit and Plotly (WebGL-accelerated), allowing for real-time adjustments of asset lists, look-back periods, and risk-free rates.

### Technical Implementation

Coming from a 42 Barcelona background, I prioritized modularity and performance in the architecture:

1.  **Engine Class:** A centralized Python class handles the data ingestion (via `yfinance`), the mathematical processing, and the backtesting logic. This encapsulates the data and prevents state-management issues.
2.  **Performance Optimization:** The interactive Plotly graphs use WebGL rendering and data sampling. This ensures that even with 100,000 data points, the UI remains responsive and the tooltips provide detailed asset-weight breakdowns instantly.
3.  **Risk Metrics:** Beyond simple returns, the project calculates Annualized Covariance and Maximum Drawdown (MDD) to provide a realistic view of portfolio "pain" during market volatility.

### How to Run

1. Clone the repository and navigate to the directory.
2. Create a virtual environment: `python3 -m venv venv`
3. Activate the environment: `source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Launch the dashboard: `streamlit run app.py`

### Future Roadmap
While the current model is robust, the next steps for this project involve:
*   **Shrinkage Estimators:** Implementing the Ledoit-Wolf shrinkage for the covariance matrix to make the model more stable during periods of high market noise.
*   **Transaction Costs:** Factoring in slippage and broker fees to make the backtest results more grounded in reality.
*   **Black-Litterman Integration:** Allowing the user to input their own market views to tilt the optimizer's results.

***
