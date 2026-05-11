import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import pandas as pd

def plot_efficient_frontier_mpl(results, optimal_results, tickers):
    """
    Static Matplotlib plot for the Streamlit 'Static' tab.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    # Note: We use the engine's keys 'vol' and 'ret' here
    scatter = ax.scatter(results[1], results[0], c=results[2], cmap='viridis', s=10, alpha=0.3)
    ax.scatter(optimal_results['max_sharpe']['vol'], optimal_results['max_sharpe']['ret'],
               color='red', marker='*', s=200, label='Max Sharpe')
    ax.scatter(optimal_results['min_vol']['vol'], optimal_results['min_vol']['ret'],
               color='cyan', marker='*', s=200, label='Min Vol')

    ax.set_xlabel("Annualized Volatility (Risk)")
    ax.set_ylabel("Annualized Return")
    ax.set_title("Efficient Frontier (Static View)")
    ax.legend()
    return fig

def plot_interactive_frontier(results, optimal_results, weights_record, tickers):
    """
    High-performance Plotly Frontier with GPU rendering and detailed tooltips.
    """
    if results.shape[1] > 10000:
        step = results.shape[1] // 10000
        results, weights_record = results[:, ::step], weights_record[::step]

    hover_texts = ["<br>".join([f"<b>{t}</b>: {w:.1%}" for t, wr_val in zip(tickers, wr) for w in [wr_val]]) for wr in weights_record]

    fig = go.Figure()

    fig.add_trace(go.Scattergl(
        x=results[1], y=results[0], mode='markers',
        marker=dict(color=results[2], colorscale='Viridis', showscale=True, colorbar=dict(title="Sharpe", x=1.05)),
        text=hover_texts,
        name="Simulated Portfolios",
        hovertemplate="<b>Return: %{y:.2%}</b><br><b>Risk: %{x:.2%}</b><br>%{text}<extra></extra>"
    ))

    for key, color, name in [('max_sharpe', 'red', 'Max Sharpe'), ('min_vol', 'cyan', 'Min Volatility')]:
        p = optimal_results[key]
        star_weights = "<br>".join([f"<b>{t}</b>: {w:.2%}" for t, w in p['weights'].items()])

        fig.add_trace(go.Scatter(
            x=[p['vol']], y=[p['ret']], mode='markers',
            marker=dict(color=color, size=18, symbol='star', line=dict(width=2, color='black')),
            name=name,
            text=[star_weights],
            hovertemplate=f"<b>{name.upper()}</b><br>Ret: {p['ret']:.2%}<br>Risk: {p['vol']:.2%}<br>%{{text}}<extra></extra>"
        ))

    stats_text = (
        f"<b>Max Sharpe Portfolio</b><br>Return: {optimal_results['max_sharpe']['ret']:.2%}<br>Risk: {optimal_results['max_sharpe']['vol']:.2%}<br><br>"
        f"<b>Min Volatility Portfolio</b><br>Return: {optimal_results['min_vol']['ret']:.2%}<br>Risk: {optimal_results['min_vol']['vol']:.2%}"
    )

    fig.add_annotation(
        xref="paper", yref="paper", x=0.98, y=0.02,
        text=stats_text, showarrow=False, align="right",
        bgcolor="rgba(255, 255, 255, 0.8)", bordercolor="black", borderwidth=1, borderpad=10
    )

    fig.update_layout(
        template="plotly_white",
        xaxis_title="Annualized Volatility (Risk)",
        yaxis_title="Annualized Return",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=50, b=50, l=50, r=120)
    )
    return fig

def plot_backtest_plotly(ms_wealth, mv_wealth, bench_wealth):
    """
    Interactive Backtest chart with unified hover and axis labels.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ms_wealth.index, y=ms_wealth, name="Max Sharpe", line=dict(color='green', width=2)))
    fig.add_trace(go.Scatter(x=mv_wealth.index, y=mv_wealth, name="Min Volatility", line=dict(color='blue', width=2)))
    fig.add_trace(go.Scatter(x=bench_wealth.index, y=bench_wealth, name="Benchmark", line=dict(color='gray', dash='dash')))

    fig.update_layout(
        title="Battle of the Best: Cumulative Wealth ($1 investment)",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified"
    )
    return fig
