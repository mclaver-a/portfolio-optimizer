import yfinance as yf
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from datetime import datetime, timedelta

class PortfolioEngine:
    def __init__(self, tickers, risk_free_rate=0.02):
        # Clean the ticker list to remove any duplicates
        self.tickers = list(dict.fromkeys(tickers))
        self.risk_free_rate = risk_free_rate
        self.data = None
        self.optimal_portfolios = {}

    def fetch_data(self, years_back=3):
        """Pure data ingestion with safety checks"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years_back * 365)

        df = yf.download(self.tickers, start=start_date, end=end_date,
                         auto_adjust=True, threads=False, progress=False)

        if df.empty or 'Close' not in df:
            raise ValueError(f"No data found for tickers: {self.tickers}")

        self.data = df['Close']
        if isinstance(self.data, pd.Series):
            self.data = self.data.to_frame()

        # Update tickers to only include columns we actually have data for
        self.tickers = self.data.columns.tolist()
        self.actual_start = self.data.index[0].strftime('%Y-%m-%d')
        self.actual_end = self.data.index[-1].strftime('%Y-%m-%d')
        self._calculate_metrics()

    def _calculate_metrics(self):
        self.returns = np.log(self.data / self.data.shift(1)).dropna()
        if self.returns.empty:
            raise ValueError("Not enough data points.")

        self.mean_returns = self.returns.ewm(span=60).mean().iloc[-1] * 252
        ewm_cov_full = self.returns.ewm(span=60).cov()
        last_date = ewm_cov_full.index.get_level_values(0)[-1]
        self.cov_matrix = ewm_cov_full.xs(last_date) * 252

    def run_simulation(self, num_portfolios=50000, max_weight=1.0): # Add max_weight param
        num_assets = len(self.tickers)
        weights = np.random.random((num_portfolios, num_assets))
        weights = np.clip(weights, 0, max_weight)
        self.weights_record = weights / np.sum(weights, axis=1)[:, np.newaxis]
        port_returns = np.dot(self.weights_record, self.mean_returns)
        cov_np = self.cov_matrix.values
        port_vols = np.sqrt(np.einsum('ij,jk,ik->i', self.weights_record, cov_np, self.weights_record))
        sharpe_ratios = (port_returns - self.risk_free_rate) / port_vols
        self.results = np.array([port_returns, port_vols, sharpe_ratios])

    def _clean_weights(self, weights, max_weight):
        """Strictly redistributes weights to ensure 100% total and max_weight cap."""
        w = np.copy(weights)
        num_assets = len(w)
        safe_limit = max(max_weight, (1.0 / num_assets))

        for _ in range(25): # Iterative redistribution
            w = np.clip(w, 0, safe_limit)
            total = np.sum(w)
            if abs(total - 1.0) < 1e-6: break
            diff = 1.0 - total
            adjustable = (w < safe_limit) & (w > 0)
            if not adjustable.any(): adjustable = (w < safe_limit)
            w[adjustable] += diff / np.sum(adjustable)
        return w

    def run_optimization_solver(self, max_weight=0.35):
        num_assets = len(self.tickers)
        # If there's only 1 asset, max_weight is irrelevant
        if num_assets <= 1:
            self.optimal_portfolios['max_sharpe'] = {'weights': {self.tickers[0]: 1.0}, 'ret': self.mean_returns[0], 'vol': np.sqrt(self.cov_matrix.iloc[0,0])}
            self.optimal_portfolios['min_vol'] = self.optimal_portfolios['max_sharpe']
            return

        safe_max = max(max_weight, (1.0 / num_assets) + 0.001)

        def objective(w):
            p_ret = np.dot(w, self.mean_returns)
            p_vol = np.sqrt(np.dot(w.T, np.dot(self.cov_matrix, w)))
            return -(p_ret - self.risk_free_rate) / p_vol + 0.1 * np.sum(w**2)

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, safe_max) for _ in range(num_assets))
        res = minimize(objective, [1./num_assets]*num_assets, method='SLSQP', bounds=bounds, constraints=constraints, tol=1e-12)

        final_w = self._clean_weights(res.x, safe_max)
        self.optimal_portfolios['max_sharpe'] = {
            'weights': dict(zip(self.tickers, final_w)),
            'ret': np.dot(final_w, self.mean_returns),
            'vol': np.sqrt(np.dot(final_w.T, np.dot(self.cov_matrix, final_w)))
        }

        # Min Vol
        res_vol = minimize(lambda w: np.sqrt(np.dot(w.T, np.dot(self.cov_matrix, w))), [1./num_assets]*num_assets, method='SLSQP', bounds=bounds, constraints=constraints)
        final_wv = self._clean_weights(res_vol.x, safe_max)
        self.optimal_portfolios['min_vol'] = {
            'weights': dict(zip(self.tickers, final_wv)), 'ret': np.dot(final_wv, self.mean_returns), 'vol': np.sqrt(np.dot(final_wv.T, np.dot(self.cov_matrix, final_wv)))
        }

    def run_backtest(self, test_years=1):
        split_date = self.data.index[-1] - timedelta(days=test_years * 365)
        test_returns = self.data[self.data.index >= split_date].pct_change().dropna()
        def calc_w(weights_dict):
            w_arr = np.array([weights_dict.get(t, 0) for t in self.tickers])
            path = (1 + test_returns.dot(w_arr)).cumprod()
            return pd.concat([pd.Series([1.0], index=[test_returns.index[0]-timedelta(days=1)]), path])

        self.ms_wealth = calc_w(self.optimal_portfolios['max_sharpe']['weights'])
        self.mv_wealth = calc_w(self.optimal_portfolios['min_vol']['weights'])
        self.bench_wealth = calc_w({t: 1/len(self.tickers) for t in self.tickers})

    def scan_universe(self, candidates, top_n=5): # Add top_n parameter
        start = datetime.now() - timedelta(days=90)
        df = yf.download(candidates, start=start, auto_adjust=True, progress=False, threads=False)['Close']
        rets = np.log(df / df.shift(1)).dropna()
        stats = pd.DataFrame({'s': (rets.mean() * 252) / (rets.std() * np.sqrt(252))})
        self.tickers = stats.sort_values(by='s', ascending=False).head(top_n).index.tolist()
        return self.tickers

    def run_rebalanced_backtest(self, test_years=1, max_weight=1.0):
        test_start_date = self.data.index[-1] - timedelta(days=test_years * 365)
        test_data = self.data[self.data.index >= test_start_date]
        rebalance_dates = test_data.resample('MS').first().index

        portfolio_returns = []
        num_assets = len(self.tickers)

        # --- NEW: Initialize weights as equal-weighted to start ---
        previous_weights = np.array([1.0 / num_assets] * num_assets)

        for i in range(len(rebalance_dates) - 1):
            current_date = rebalance_dates[i]
            next_date = rebalance_dates[i+1]

            hist_slice = self.data[self.data.index < current_date].tail(252)
            if len(hist_slice) < 60: continue

            tmp_rets = np.log(hist_slice / hist_slice.shift(1)).dropna()
            m_rets = tmp_rets.mean() * 252
            c_mat = tmp_rets.cov() * 252

            # --- NEW: Improved Objective with Regularization ---
            # We penalize 'churn' (changing weights too much) to avoid noise
            def obj(w):
                p_vol = np.sqrt(np.dot(w.T, np.dot(c_mat, w)))
                p_ret = np.dot(w, m_rets)
                # Penalty: lambda * sum of squared differences from previous weights
                churn_penalty = 0.01 * np.sum((w - previous_weights)**2)
                return -(p_ret - self.risk_free_rate) / p_vol + churn_penalty

            res = minimize(obj, previous_weights, method='SLSQP',
                           bounds=tuple((0, max_weight) for _ in range(num_assets)),
                           constraints=({'type': 'eq', 'fun': lambda x: np.sum(x) - 1}))

            # --- NEW: Calculate Turnover and Transaction Costs ---
            # Difference between what we held and what the model wants now
            turnover = np.sum(np.abs(res.x - previous_weights))
            tx_cost = turnover * 0.001  # 0.1% fee on every dollar traded

            month_prices = test_data[(test_data.index >= current_date) & (test_data.index < next_date)]
            month_rets = month_prices.pct_change().dropna()

            # --- NEW: Apply the returns AND subtract the cost ---
            # We subtract the tx_cost only on the first day of the new month
            monthly_perf = month_rets.dot(res.x)
            if len(monthly_perf) > 0:
                monthly_perf.iloc[0] -= tx_cost

            portfolio_returns.append(monthly_perf)

            # --- NEW: Update previous_weights for the next month's loop ---
            previous_weights = res.x

        # --- COMBINE RESULTS ---
        combined_rets = pd.concat(portfolio_returns)
        self.rebalanced_wealth = (1 + combined_rets).cumprod()
        start_pt = pd.Series([1.0], index=[combined_rets.index[0] - timedelta(days=1)])
        self.rebalanced_wealth = pd.concat([start_pt, self.rebalanced_wealth])

    def get_backtest_report(self):
        """Calculates metrics safely, checking if strategies were run."""
        reports = {}
        strategies = [
            ("Static Max Sharpe", getattr(self, 'ms_wealth', None)),
            ("Min Vol", getattr(self, 'mv_wealth', None)),
            ("Benchmark", getattr(self, 'bench_wealth', None)),
            ("Active Rebalancing", getattr(self, 'rebalanced_wealth', None))
        ]

        for name, wealth in strategies:
            if wealth is not None:
                total_ret = wealth.iloc[-1] - 1
                mdd = ((wealth - wealth.cummax()) / wealth.cummax()).min()
                reports[name] = {"Return": f"{total_ret:.2%}", "Max Drawdown": f"{mdd:.2%}"}
        return reports

    def run_risk_parity_backtest(self, test_years=1):
        """
        A 'Sound' Strategy: Every asset contributes the same amount of risk.
        No guessing returns, just balancing volatility.
        """
        test_start_date = self.data.index[-1] - timedelta(days=test_years * 365)
        test_data = self.data[self.data.index >= test_start_date]
        test_returns = test_data.pct_change().dropna()

        # Risk Parity Logic: Weights are inversely proportional to volatility
        vols = self.returns.std() * np.sqrt(252)
        inv_vols = 1.0 / vols
        rp_weights = inv_vols / np.sum(inv_vols)

        self.rp_wealth = (1 + test_returns.dot(rp_weights)).cumprod()
        # Prepend 1.0
        start_pt = pd.Series([1.0], index=[test_returns.index[0] - timedelta(days=1)])
        self.rp_wealth = pd.concat([start_pt, self.rp_wealth])
