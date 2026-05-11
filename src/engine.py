import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from datetime import datetime, timedelta

class PortfolioEngine:
    def __init__(self, tickers, risk_free_rate=0.02):
        self.tickers = tickers
        self.risk_free_rate = risk_free_rate
        self.data = None
        self.optimal_portfolios = {}

    def fetch_data(self, years_back=3):
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years_back * 365)
        df = yf.download(self.tickers, start=start_date, end=end_date,
                         auto_adjust=True, threads=False, progress=False)
        self.data = df['Close']
        self.actual_start = self.data.index[0].strftime('%Y-%m-%d')
        self.actual_end = self.data.index[-1].strftime('%Y-%m-%d')
        self.returns = np.log(self.data / self.data.shift(1)).dropna()
        self.mean_returns = self.returns.mean() * 252
        self.cov_matrix = self.returns.cov() * 252

    def run_simulation(self, num_portfolios=50000):
        """Vectorized Monte Carlo for the background cloud"""
        num_assets = len(self.tickers)
        weights = np.random.random((num_portfolios, num_assets))
        self.weights_record = weights / np.sum(weights, axis=1)[:, np.newaxis]
        port_returns = np.dot(self.weights_record, self.mean_returns)
        port_vols = np.sqrt(np.einsum('ij,jk,ik->i', self.weights_record, self.cov_matrix.values, self.weights_record))
        sharpe_ratios = (port_returns - self.risk_free_rate) / port_vols
        self.results = np.array([port_returns, port_vols, sharpe_ratios])

    def run_optimization_solver(self):
        """Scipy SLSQP Solver for the absolute perfect Max Sharpe portfolio"""
        num_assets = len(self.tickers)

        def objective(weights):
            p_ret = np.dot(weights, self.mean_returns)
            p_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
            return -(p_ret - self.risk_free_rate) / p_vol # Negative Sharpe for minimization

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(num_assets))
        initial_guess = num_assets * [1. / num_assets]

        res = minimize(objective, initial_guess, method='SLSQP', bounds=bounds, constraints=constraints)

        # Calculate Min Vol explicitly too
        def min_vol_obj(weights):
            return np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))

        res_vol = minimize(min_vol_obj, initial_guess, method='SLSQP', bounds=bounds, constraints=constraints)

        self.optimal_portfolios = {
            'max_sharpe': {
                'weights': dict(zip(self.tickers, res.x)),
                'ret': np.dot(res.x, self.mean_returns),
                'vol': np.sqrt(np.dot(res.x.T, np.dot(self.cov_matrix, res.x)))
            },
            'min_vol': {
                'weights': dict(zip(self.tickers, res_vol.x)),
                'ret': np.dot(res_vol.x, self.mean_returns),
                'vol': np.sqrt(np.dot(res_vol.x.T, np.dot(self.cov_matrix, res_vol.x)))
            }
        }

    def run_backtest(self, test_years=1):
        split_date = self.data.index[-1] - timedelta(days=test_years * 365)
        test_returns = self.data[self.data.index >= split_date].pct_change().dropna()

        def calc_wealth(weights):
            w_arr = np.array([weights[t] for t in self.tickers])
            wealth = (1 + test_returns.dot(w_arr)).cumprod()
            return pd.concat([pd.Series([1.0], index=[test_returns.index[0]-timedelta(days=1)]), wealth])

        self.ms_wealth = calc_wealth(self.optimal_portfolios['max_sharpe']['weights'])
        self.mv_wealth = calc_wealth(self.optimal_portfolios['min_vol']['weights'])
        self.bench_wealth = calc_wealth({t: 1/len(self.tickers) for t in self.tickers})

    def get_backtest_report(self):
        reports = {}
        for name, wealth in [("Max Sharpe", self.ms_wealth), ("Min Vol", self.mv_wealth), ("Benchmark", self.bench_wealth)]:
            total_ret = wealth.iloc[-1] - 1
            mdd = ((wealth - wealth.cummax()) / wealth.cummax()).min()
            reports[name] = {"Return": f"{total_ret:.2%}", "Max Drawdown": f"{mdd:.2%}"}
        return reports
