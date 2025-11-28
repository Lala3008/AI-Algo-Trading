"""
Chart components for AI Algo Trading Dashboard
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import plotly.subplots as sp
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any


class ChartComponents:
    """Reusable chart components for the dashboard"""

    @staticmethod
    def create_price_chart(data: pd.DataFrame, symbol: str = "",
                         show_ma: bool = True, ma_periods: List[int] = [20, 50],
                         volume: bool = True) -> go.Figure:
        """
        Create candlestick price chart with moving averages and volume

        Args:
            data: OHLCV data
            symbol: Trading symbol
            show_ma: Whether to show moving averages
            ma_periods: List of MA periods to calculate
            volume: Whether to show volume bars
        """
        if data.empty:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        # Calculate moving averages if requested
        ma_data = {}
        if show_ma:
            for period in ma_periods:
                if len(data) >= period:
                    ma_data[f'ma_{period}'] = data['close'].rolling(window=period).mean()

        # Create subplots
        if volume:
            fig = sp.make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.02,
                row_heights=[0.7, 0.3],
                subplot_titles=(f'{symbol} Price Chart', 'Volume')
            )
        else:
            fig = go.Figure()

        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['open'],
                high=data['high'],
                low=data['low'],
                close=data['close'],
                name='Price',
                increasing_line_color='#00ff00',
                decreasing_line_color='#ff0000'
            ),
            row=1, col=1 if volume else None
        )

        # Add moving averages
        if show_ma:
            colors = ['blue', 'red', 'orange', 'purple']
            for i, period in enumerate(ma_periods):
                if f'ma_{period}' in ma_data:
                    fig.add_trace(
                        go.Scatter(
                            x=data.index,
                            y=ma_data[f'ma_{period}'],
                            mode='lines',
                            name=f'MA {period}',
                            line=dict(color=colors[i % len(colors)], width=1)
                        ),
                        row=1, col=1 if volume else None
                    )

        # Volume bars
        if volume:
            fig.add_trace(
                go.Bar(
                    x=data.index,
                    y=data['volume'],
                    name='Volume',
                    marker=dict(color='rgba(0,0,255,0.3)'),
                    yaxis='y2'
                ),
                row=2, col=1
            )

        # Update layout
        layout = go.Layout(
            title=dict(
                text=f'{symbol} Live Price Chart' if symbol else 'Price Chart',
                font=dict(size=16)
            ),
            xaxis_rangeslider=dict(
                visible=False,
                yaxis=dict(range=[data['low'].min(), data['high'].max()])
            ),
            showlegend=volume,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.02,
                xanchor="right",
                x=1
            ),
            height=600 if volume else 400
        )

        if volume:
            fig.update_layout(
                yaxis2=dict(
                    title="Volume",
                    overlaying='y',
                    side='right'
                )
            )

        fig.update_layout(layout)
        return fig

    @staticmethod
    def create_pnl_chart(data: pd.DataFrame, timeframe: str = "1D") -> go.Figure:
        """
        Create P&L chart over time

        Args:
            data: P&L data with timestamp and cumulative_pnl columns
            timeframe: Time period for chart
        """
        if data.empty:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No P&L data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        fig = go.Figure()

        # P&L line chart
        fig.add_trace(
            go.Scatter(
                x=data['timestamp'],
                y=data['cumulative_pnl'],
                mode='lines',
                name='Cumulative P&L',
                line=dict(color='green', width=2)
            )
        )

        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)

        # P&L distribution histogram
        if 'pnl' in data.columns:
            fig.add_trace(
                go.Histogram(
                    x=data['pnl'],
                    name='P&L Distribution',
                    opacity=0.7,
                    marker_color='blue',
                    yaxis='y2'
                )
            )

        fig.update_layout(
            title=f'Portfolio P&L - {timeframe}',
            xaxis_title='Time',
            yaxis_title='Cumulative P&L (%)',
            height=400,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.02,
                xanchor="right",
                x=1
            )
        )

        if 'pnl' in data.columns:
            fig.update_layout(
                yaxis2=dict(
                    title='P&L Distribution',
                    overlaying='y',
                    side='right'
                )
            )

        return fig

    @staticmethod
    def create_technical_chart(data: pd.DataFrame, indicators: Dict[str, pd.Series]) -> go.Figure:
        """
        Create technical analysis chart with multiple indicators

        Args:
            data: Price data
            indicators: Dictionary of technical indicators
        """
        if data.empty:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No technical data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        fig = sp.make_subplots(
            rows=len(indicators) + 1,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            subplot_titles=list(indicators.keys()) + ['Price']
        )

        # Price chart
        fig.add_trace(
            go.Candlestick(
                x=data.index,
                open=data['open'],
                high=data['high'],
                low=data['low'],
                close=data['close'],
                name='Price',
                increasing_line_color='#00ff00',
                decreasing_line_color='#ff0000'
            ),
            row=len(indicators) + 1, col=1
        )

        # Add each indicator
        colors = ['blue', 'red', 'orange', 'purple', 'green', 'brown']
        for i, (name, indicator_data) in enumerate(indicators.items()):
            if not indicator_data.empty:
                fig.add_trace(
                    go.Scatter(
                        x=indicator_data.index,
                        y=indicator_data.values,
                        mode='lines',
                        name=name,
                        line=dict(color=colors[i % len(colors)], width=2)
                    ),
                    row=i + 1, col=1
                )

        fig.update_layout(
            title='Technical Analysis',
            height=200 * (len(indicators) + 1),
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.02,
                xanchor="right",
                x=1
            )
        )

        return fig

    @staticmethod
    def create_risk_gauge(risk_score: float, max_score: float = 100.0,
                      title: str = "Risk Score") -> go.Figure:
        """
        Create a risk gauge chart

        Args:
            risk_score: Current risk score (0-100)
            max_score: Maximum possible score
            title: Chart title
        """
        # Determine color based on risk level
        if risk_score >= 70:
            color = "#ff0000"  # Red - High risk
            level = "HIGH"
        elif risk_score >= 40:
            color = "#ff9800"  # Orange - Medium risk
            level = "MEDIUM"
        else:
            color = "#00ff00"  # Green - Low risk
            level = "LOW"

        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': title, 'font': {'size': 20}},
            gauge={
                'axis': {'range': [None, max_score]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, max_score * 0.3], 'color': "lightgreen"},
                    {'range': [max_score * 0.3, max_score * 0.6], 'color': "yellow"},
                    {'range': [max_score * 0.6, max_score * 0.9], 'color': "orange"},
                    {'range': [max_score * 0.9, max_score], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': max_score * 0.8
                }
            }
        ))

        # Add risk level text
        fig.add_annotation(
            x=0.5, y=0.85,
            text=f"Risk Level: {level}",
            showarrow=False,
            font=dict(size=24, color=color),
            xanchor="center",
            yanchor="middle"
        )

        fig.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=20, b=20)
        )

        return fig

    @staticmethod
    def create_correlation_heatmap(correlation_data: pd.DataFrame) -> go.Figure:
        """
        Create correlation heatmap

        Args:
            correlation_data: Correlation matrix as DataFrame
        """
        if correlation_data.empty:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No correlation data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        fig = go.Figure(data=go.Heatmap(
            z=correlation_data.values,
            x=correlation_data.columns,
            y=correlation_data.index,
            colorscale='RdYlBu',
            zmid=0,
            zmin=-1,
            zmax=1
        ))

        fig.update_layout(
            title='Asset Correlation Matrix',
            xaxis_title='Assets',
            yaxis_title='Assets',
            height=400,
            margin=dict(l=100, r=100, t=100, b=100)
        )

        return fig

    @staticmethod
    def create_sector_allocation(data: Dict[str, float]) -> go.Figure:
        """
        Create sector allocation pie chart

        Args:
            data: Dictionary of sectors to allocation percentages
        """
        if not data:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No sector data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        # Sort data for better visualization
        sorted_data = dict(sorted(data.items(), key=lambda x: x[1], reverse=True))

        fig = go.Figure(data=[go.Pie(
            labels=list(sorted_data.keys()),
            values=list(sorted_data.values()),
            hole=0.3,
            marker=dict(colors=px.colors.qualitative.Set3)
        )])

        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(
            title='Portfolio Sector Allocation',
            height=400,
            margin=dict(l=100, r=100, t=100, b=100)
        )

        return fig

    @staticmethod
    def create_strategy_performance(data: pd.DataFrame) -> go.Figure:
        """
        Create strategy performance comparison chart

        Args:
            data: Strategy performance metrics
        """
        if data.empty:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No strategy data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        fig = sp.make_subplots(
            rows=2, cols=2,
            subplot_titles=('Win Rate (%)', 'Total Return (%)',
                          'Sharpe Ratio', 'Max Drawdown (%)')
        )

        # Win Rate
        if 'win_rate' in data.columns:
            fig.add_trace(
                go.Bar(
                    x=data.index,
                    y=data['win_rate'] * 100,
                    name='Win Rate',
                    marker_color='green'
                ),
                row=1, col=1
            )

        # Total Return
        if 'total_return' in data.columns:
            fig.add_trace(
                go.Bar(
                    x=data.index,
                    y=data['total_return'] * 100,
                    name='Total Return',
                    marker_color='blue'
                ),
                row=1, col=2
            )

        # Sharpe Ratio
        if 'sharpe_ratio' in data.columns:
            fig.add_trace(
                go.Bar(
                    x=data.index,
                    y=data['sharpe_ratio'],
                    name='Sharpe Ratio',
                    marker_color='orange'
                ),
                row=2, col=1
            )

        # Max Drawdown
        if 'max_drawdown' in data.columns:
            fig.add_trace(
                go.Bar(
                    x=data.index,
                    y=abs(data['max_drawdown']) * 100,
                    name='Max Drawdown',
                    marker_color='red'
                ),
                row=2, col=2
            )

        fig.update_layout(
            title='Strategy Performance Comparison',
            height=600,
            showlegend=False,
            margin=dict(l=50, r=50, t=50, b=50)
        )

        return fig

    @staticmethod
    def create_volume_profile(market_data: pd.DataFrame, bins: int = 50) -> go.Figure:
        """
        Create volume profile chart

        Args:
            market_data: Market data with OHLCV
            bins: Number of price bins
        """
        if market_data.empty:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No volume profile data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        # Calculate volume profile
        price_min = market_data['low'].min()
        price_max = market_data['high'].max()
        price_bins = np.linspace(price_min, price_max, bins + 1)

        volume_by_bin = np.zeros(bins)
        for i in range(len(market_data)):
            price = market_data['close'].iloc[i]
            volume = market_data['volume'].iloc[i]

            # Find which bin this price belongs to
            bin_idx = np.digitize(price, price_bins) - 1
            if 0 <= bin_idx < bins:
                volume_by_bin[bin_idx] += volume

        # Find Point of Control (POC)
        poc_idx = np.argmax(volume_by_bin)
        poc_price = (price_bins[poc_idx] + price_bins[poc_idx + 1]) / 2
        poc_volume = volume_by_bin[poc_idx]

        # Create volume profile bars
        fig = go.Figure(data=[
            go.Bar(
                x=price_bins[:-1],
                y=volume_by_bin,
                name='Volume',
                marker_color='blue',
                opacity=0.7
            ),
            # Add POC line
            go.Scatter(
                x=[poc_price],
                y=[max(volume_by_bin)],
                mode='lines+markers',
                name='Point of Control',
                line=dict(color='red', width=3),
                marker=dict(color='red', size=8)
            )
        ])

        # Add Value Area (VA) regions
        total_volume = volume_by_bin.sum()
        cumulative_volume = np.cumsum(volume_by_bin)
        va_threshold = total_volume * 0.68  # 1 standard deviation
        va_bin_idx = np.where(cumulative_volume >= va_threshold)[0][0] if np.any(cumulative_volume >= va_threshold) else len(volume_by_bin) - 1
        va_price = (price_bins[va_bin_idx] + price_bins[va_bin_idx + 1]) / 2

        fig.add_shape(
            type="rect",
            x0=price_bins[0],
            x1=va_price,
            y0=0,
            y1=max(volume_by_bin),
            fillcolor="rgba(0,255,0,0.2)",
            line=dict(color="green", width=2),
            layer="below"
        )

        fig.update_layout(
            title=f'Volume Profile - Point of Control: ₹{poc_price:.2f}',
            xaxis_title='Price',
            yaxis_title='Volume',
            height=400,
            margin=dict(l=50, r=50, t=50, b=50)
        )

        return fig

    @staticmethod
    def create_order_flow_diagram(orders: List[Dict[str, Any]]) -> go.Figure:
        """
        Create order flow diagram showing order lifecycle

        Args:
            orders: List of order dictionaries
        """
        if not orders:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No order flow data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        # Create order flow data
        order_flow = {
            'Initiated': 0,
            'Submitted': 0,
            'Partial Filled': 0,
            'Filled': 0,
            'Cancelled': 0,
            'Rejected': 0
        }

        for order in orders:
            status = order.get('status', 'Initiated')
            if status in order_flow:
                order_flow[status] += 1

        fig = go.Figure(data=[
            go.Bar(
                x=list(order_flow.keys()),
                y=list(order_flow.values()),
                name='Order Status',
                marker=dict(
                    colors=['red', 'orange', 'yellow', 'green', 'gray', 'darkred']
                )
            )
        ])

        fig.update_layout(
            title='Order Flow Status',
            xaxis_title='Status',
            yaxis_title='Count',
            height=300,
            margin=dict(l=50, r=50, t=50, b=50)
        )

        return fig

    @staticmethod
    def create_real_time_chart(updates: List[Dict[str, Any]], metric: str = 'value') -> go.Figure:
        """
        Create real-time updating chart

        Args:
            updates: List of data updates with timestamps
            metric: Metric name to plot
        """
        if not updates:
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text="No real-time data available",
                showarrow=False,
                font=dict(size=20)
            )
            return fig

        timestamps = [pd.to_datetime(u['timestamp']) for u in updates]
        values = [u.get(metric, 0) for u in updates]

        fig = go.Figure(data=go.Scatter(
            x=timestamps,
            y=values,
            mode='lines+markers',
            name=metric,
            line=dict(color='blue', width=2),
            marker=dict(color='red', size=6)
        ))

        fig.update_layout(
            title=f'Real-time {metric}',
            xaxis_title='Time',
            yaxis_title=metric.capitalize(),
            height=300,
            margin=dict(l=50, r=50, t=50, b=50)
        )

        return fig