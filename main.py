from src.engine import PortfolioEngine
import pandas as pd

def main():
    # Configuration
    assets = ['AAPL', 'MSFT', 'BTC-USD', 'GC=F', 'NVDA']

    # Initialize Engine
    engine = PortfolioEngine(assets, risk_free_rate=0.02)

    print("--- 1. Fetching Data ---")
    engine.fetch_data(years_back=3)

    print("--- 2. Running Simulations & Solver ---")
    engine.run_simulation(num_portfolios=50000)
    engine.run_optimization_solver()

    print("--- 3. Executing Backtest ---")
    engine.run_backtest(test_years=1)

    # Text Report
    report = engine.get_backtest_report()

    print("\n" + "="*50)
    print(f"{'STRATEGY':<15} | {'RETURN':<12} | {'MAX DRAWDOWN'}")
    print("-" * 50)
    for strategy, metrics in report.items():
        print(f"{strategy:<15} | {metrics['Return']:<12} | {metrics['Max Drawdown']}")
    print("="*50)

    print("\n[Optimal Max Sharpe Weights]")
    weights = engine.optimal_portfolios['max_sharpe']['weights']
    for ticker, weight in weights.items():
        print(f" -> {ticker:8}: {weight:.2%}")

if __name__ == "__main__":
    main()
