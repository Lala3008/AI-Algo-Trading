"""
AI Algo Trading System Dashboard - Streamlit Web UI

This provides a real-time trading dashboard with:
- Portfolio overview and P&L tracking
- Live market data with charts
- Active positions and orders
- Strategy performance
- Risk management monitoring
- Trading controls (pause, resume, emergency stop)
- System health and performance metrics
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.subplots as sp
import time
import asyncio
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging

# Import system components
try:
    from core.engine.trading_engine import TradingEngine, TradingState
    from core.strategies.base_strategy import StrategySignal
    from core.risk.risk_manager import RiskManager, RiskLevel
    from data.market_data import MarketDataManager
except ImportError:
    # Handle missing components gracefully
    TradingEngine = None
    StrategySignal = None
    RiskManager = None
    RiskLevel = None
    MarketDataManager = None

# Configure page
st.set_page_config(
    page_title="AI Algo Trading System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Session state for persistence
if 'trading_engine' not in st.session_state:
    st.session_state.trading_engine = None
if 'dashboard_data' not in st.session_state:
    st.session_state.dashboard_data = {
        'last_update': datetime.now(),
        'auto_refresh': True,
        'refresh_interval': 5  # seconds
        'selected_symbols': ['RELIANCE', 'TCS', 'INFY'],
        'chart_timeframe': '1D',
        'risk_alerts': []
    }

# Initialize logger
logger = logging.getLogger(__name__)


class DashboardComponents:
    """Dashboard UI components and utilities"""

    @staticmethod
    def create_metric_card(title: str, value: Any, delta: Optional[float] = None,
                           help_text: Optional[str] = None, color: str = "blue"):
        """Create a metric card for displaying"""
        st.markdown(f"""
        <div style="
            background-color: rgba(255, 255, 255, 0.1);
            border-left: 4px solid {color};
            padding: 1rem;
            border-radius: 0.5rem;
            margin: 0.5rem 0;
        ">
            <div style="font-size: 0.9rem; color: #666;">{title}</div>
            <div style="font-size: 1.8rem; font-weight: 600; color: #333;">
                {value}
                {' <span style="color: green; font-size: 0.9rem;">↑{delta:+.2%}</span>' if delta and delta > 0 else ''}
                {' <span style="color: red; font-size: 0.9rem;">↓{delta:+.2%}</span>' if delta and delta < 0 else ''}
            </div>
            {'<div style="font-size: 0.8rem; color: #888; margin-top: 0.5rem;">{help_text}</div>' if help_text else ''}
        </div>
        """, unsafe_allow_html=True)

    @staticmethod
    def create_trading_controls(engine_status: Dict[str, Any]) -> Dict[str, bool]:
        """Create trading control buttons"""
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            is_running = engine_status.get('state') == TradingState.RUNNING.value
            if st.button("▶️ Resume Trading", disabled=is_running, type="primary"):
                return {'action': 'resume', 'success': True}

        with col2:
            is_paused = engine_status.get('is_paused', False)
            if st.button("⏸️ Pause Trading", disabled=is_paused, type="secondary"):
                return {'action': 'pause', 'success': True}

        with col3:
            if st.button("🔄 Refresh Data", type="secondary"):
                return {'action': 'refresh', 'success': True}

        with col4:
            if st.button("🚨 Emergency Stop", type="secondary"):
                if st.session_state.get('confirm_emergency_stop', False):
                    st.session_state.confirm_emergency_stop = False
                    return {'action': 'emergency_stop', 'success': True}
            else:
                st.warning("⚠️ Click again to confirm emergency stop")
                st.session_state.confirm_emergency_stop = True

        return {'action': None, 'success': False}

    @staticmethod
    def create_portfolio_chart(positions_data: pd.DataFrame) -> go.Figure:
        """Create portfolio composition chart"""
        if positions_data.empty:
            return go.Figure()

        # Create pie chart for sector distribution
        fig = px.pie(
            positions_data,
            values='exposure',
            names='sector',
            title='Portfolio Sector Distribution',
            color_discrete_map=px.colors.qualitative.Set3
        )

        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(
            height=400,
            showlegend=True,
            font=dict(size=10)
        )

        return fig

    @staticmethod
    def create_pnl_chart(pnl_data: pd.DataFrame) -> go.Figure:
        """Create P&L chart over time"""
        if pnl_data.empty:
            return go.Figure()

        # Create line chart for P&L
        fig = px.line(
            pnl_data,
            x='timestamp',
            y='cumulative_pnl',
            title='Portfolio P&L',
            labels={'timestamp': 'Time', 'cumulative_pnl': 'P&L (%)'}
        )

        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)

        fig.update_layout(
            height=400,
            xaxis_title="Time",
            yaxis_title="P&L (%)",
            showlegend=True
        )

        return fig

    @staticmethod
    def create_price_chart(market_data: pd.DataFrame, symbol: str) -> go.Figure:
        """Create price chart with technical indicators"""
        if market_data.empty:
            return go.Figure()

        # Create subplot with price and volume
        fig = sp.make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            subplot_titles=(f'{symbol} Price', 'Volume'),
            row_width=[0.7, 0.3]
        )

        # Price chart
        fig.add_trace(
            go.Scatter(
                x=market_data['timestamp'],
                y=market_data['close'],
                mode='lines',
                name='Close Price',
                line=dict(color='#1f77b4', width=2)
            ),
            row=1, col=1
        )

        # Add moving averages if available
        if 'sma_20' in market_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=market_data['timestamp'],
                    y=market_data['sma_20'],
                    mode='lines',
                    name='20 SMA',
                    line=dict(color='#ff7f0e', width=1, dash='dash')
                ),
                row=1, col=1
            )

        # Volume chart
        fig.add_trace(
            go.Bar(
                x=market_data['timestamp'],
                y=market_data['volume'],
                name='Volume',
                marker=dict(color='#2ca02c')
            ),
            row=2, col=1
        )

        fig.update_layout(
            height=600,
            title_text=f'{symbol} Live Price Chart',
            showlegend=True
        )

        return fig

    @staticmethod
    def create_risk_gauge(risk_score: float, max_score: float = 100.0) -> go.Figure:
        """Create risk gauge chart"""
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Risk Score"},
            gauge={'axis': {'range': [None, max_score]}}
        ))

        # Color based on risk level
        if risk_score >= 70:
            color = "red"
        elif risk_score >= 40:
            color = "orange"
        else:
            color = "green"

        fig.update_traces(marker=dict(color=color))
        fig.update_layout(height=300)

        return fig


def main():
    """Main dashboard application"""
    st.title("🚀 AI Algo Trading System Dashboard")

    # Initialize or get trading engine
    trading_engine = st.session_state.trading_engine

    if trading_engine is None:
        st.warning("⚠️ Trading Engine not connected. Please start the trading system first.")
        return

    # Sidebar for controls and configuration
    with st.sidebar:
        st.header("🎛️ Trading Controls")

        # Get engine status
        engine_status = trading_engine.get_status() if trading_engine else {}

        # Trading controls
        control_result = DashboardComponents.create_trading_controls(engine_status)

        # Trading status display
        st.subheader("📊 System Status")
        if engine_status:
            status_color = "🟢" if engine_status.get('is_running') else "🔴"
            st.markdown(f"**Status:** {status_color} {engine_status.get('state', 'Unknown')}")

            if engine_status.get('is_paused'):
                st.warning("⏸️ Trading is currently PAUSED")

            if engine_status.get('emergency_stop'):
                st.error("🚨 EMERGENCY STOP ACTIVE")

        # Auto-refresh settings
        st.subheader("⏱️ Refresh Settings")
        auto_refresh = st.checkbox(
            "Auto Refresh",
            value=st.session_state.dashboard_data['auto_refresh']
        )

        if auto_refresh:
            refresh_interval = st.slider(
                "Refresh Interval (seconds)",
                min_value=1,
                max_value=30,
                value=st.session_state.dashboard_data['refresh_interval']
            )
            st.session_state.dashboard_data['refresh_interval'] = refresh_interval
            st.session_state.dashboard_data['auto_refresh'] = True
        else:
            st.session_state.dashboard_data['auto_refresh'] = False

        # Symbol selection
        st.subheader("📈 Symbol Selection")
        available_symbols = ['RELIANCE', 'TCS', 'HDFC', 'INFY', 'HINDUNILVR', 'SBIN', 'BAJFINANCE']
        selected_symbols = st.multiselect(
            "Select Symbols",
            options=available_symbols,
            default=st.session_state.dashboard_data['selected_symbols']
        )
        st.session_state.dashboard_data['selected_symbols'] = selected_symbols

        # Chart timeframe
        st.subheader("⏰ Chart Settings")
        timeframes = ['1M', '5M', '15M', '1H', '1D', '1W']
        chart_timeframe = st.selectbox(
            "Chart Timeframe",
            options=timeframes,
            index=timeframes.index('1D') if '1D' in timeframes else 0,
            key='chart_timeframe'
        )
        st.session_state.dashboard_data['chart_timeframe'] = chart_timeframe

    # Main content area
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Portfolio", "📈 Market Data", "📋 Positions & Orders",
        "⚡ Strategies", "⚠️ Risk Management", "🔧 System"
    ])

    with tab1:  # Portfolio Overview
        st.header("📊 Portfolio Overview")

        # Placeholder data - in real implementation, this would come from the trading engine
        portfolio_data = {
            'total_pnl': 2.45,  # %
            'total_balance': 1050000,  # INR
            'daily_pnl': 0.8,  # %
            'win_rate': 0.65,  # 65%
            'total_trades': 45,
            'open_positions': 8,
            'active_strategies': 4
        }

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            DashboardComponents.create_metric_card(
                "Total P&L", f"{portfolio_data['total_pnl']:+.2f}%",
                delta=portfolio_data['total_pnl'],
                help_text="Since system start",
                color="green" if portfolio_data['total_pnl'] > 0 else "red"
            )

        with col2:
            DashboardComponents.create_metric_card(
                "Portfolio Value", f"₹{portfolio_data['total_balance']:,.0f}",
                delta=portfolio_data['total_pnl'],
                help_text="Current portfolio value",
                color="blue"
            )

        with col3:
            DashboardComponents.create_metric_card(
                "Daily P&L", f"{portfolio_data['daily_pnl']:+.2f}%",
                delta=portfolio_data['daily_pnl'],
                help_text="Today's performance",
                color="green" if portfolio_data['daily_pnl'] > 0 else "red"
            )

        with col4:
            DashboardComponents.create_metric_card(
                "Win Rate", f"{portfolio_data['win_rate']*100:.1f}%",
                help_text="Percentage of profitable trades",
                color="purple"
            )

        st.divider()

        # Additional metrics
        col1, col2 = st.columns(2)
        with col1:
            DashboardComponents.create_metric_card(
                "Total Trades", portfolio_data['total_trades'],
                help_text="All completed trades",
                color="orange"
            )

        with col2:
            DashboardComponents.create_metric_card(
                "Active Positions", portfolio_data['open_positions'],
                help_text="Currently open positions",
                color="green"
            )

        # Portfolio composition (placeholder)
        st.subheader("📈 Portfolio Composition")
        positions_data = pd.DataFrame({
            'symbol': ['RELIANCE', 'TCS', 'HDFC', 'INFY'],
            'sector': ['Energy', 'IT', 'Financial', 'IT'],
            'exposure': [250000, 300000, 200000, 300000]
        })

        fig_portfolio = DashboardComponents.create_portfolio_chart(positions_data)
        st.plotly_chart(fig_portfolio, use_container_width=True)

        # P&L Chart (placeholder)
        st.subheader("📊 Performance Chart")
        # Generate sample P&L data
        dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
        pnl_series = [0] * 30
        for i in range(1, 30):
            pnl_series[i] = pnl_series[i-1] + portfolio_data['daily_pnl']/30 * (1 if i % 3 == 0 else -0.5)

        pnl_data = pd.DataFrame({
            'timestamp': dates,
            'cumulative_pnl': pnl_series
        })

        fig_pnl = DashboardComponents.create_pnl_chart(pnl_data)
        st.plotly_chart(fig_pnl, use_container_width=True)

    with tab2:  # Market Data
        st.header("📈 Live Market Data")

        selected_symbols = st.session_state.dashboard_data['selected_symbols']
        if not selected_symbols:
            st.info("Select symbols from the sidebar to view market data.")
            return

        # Symbol tabs for each selected symbol
        symbol_tabs = st.tabs(selected_symbols)

        for i, symbol in enumerate(selected_symbols):
            with symbol_tabs[i]:
                st.subheader(f"📊 {symbol} - Live Data")

                # Generate sample market data
                # In real implementation, this would come from the market data manager
                times = pd.date_range(end=datetime.now(), periods=100, freq='1min')
                base_price = 2500 + (i * 500)  # Different base prices for each symbol

                price_data = []
                for j, time in enumerate(times):
                    # Simulate price movement
                    change = np.sin(j * 0.1) * 10 + np.random.normal(0, 2)
                    price = base_price + change

                    price_data.append({
                        'timestamp': time,
                        'open': price - np.random.uniform(0, 5),
                        'high': price + np.random.uniform(0, 10),
                        'low': price - np.random.uniform(0, 8),
                        'close': price,
                        'volume': np.random.randint(1000, 50000),
                        'sma_20': base_price + np.sin(j * 0.05) * 5
                    })

                market_df = pd.DataFrame(price_data)

                # Market data summary
                col1, col2, col3, col4 = st.columns(4)
                latest_data = market_df.iloc[-1]

                with col1:
                    st.metric("Last Price", f"₹{latest_data['close']:.2f}")

                with col2:
                    change = latest_data['close'] - market_df.iloc[-2]['close'] if len(market_df) > 1 else 0
                    st.metric("Change", f"₹{change:+.2f}",
                             delta=f"{change/latest_data['close']*100:+.2f}%")

                with col3:
                    st.metric("Volume", f"{latest_data['volume']:,}")

                with col4:
                    high_52 = latest_data['close'] * 1.15  # Sample 52-week high
                    st.metric("52W High", f"₹{high_52:.2f}")

                # Price chart
                fig_price = DashboardComponents.create_price_chart(market_df, symbol)
                st.plotly_chart(fig_price, use_container_width=True)

                # Technical indicators summary
                st.subheader("🔍 Technical Indicators")
                col1, col2 = st.columns(2)

                with col1:
                    st.write("**Moving Averages**")
                    st.write(f"- SMA(20): ₹{latest_data['sma_20']:.2f}")
                    st.write(f"- RSI(14): {np.random.randint(30, 70)}")
                    st.write(f"- MACD: {np.random.choice(['Bullish', 'Bearish', 'Neutral'])}")

                with col2:
                    st.write("**Support/Resistance**")
                    st.write(f"- Support: ₹{latest_data['close'] * 0.98:.2f}")
                    st.write(f"- Resistance: ₹{latest_data['close'] * 1.02:.2f}")
                    st.write(f"- Pivot: ₹{latest_data['close']:.2f}")

    with tab3:  # Positions & Orders
        st.header("📋 Active Positions")

        # Sample positions data
        positions_sample = [
            {
                'symbol': 'RELIANCE',
                'quantity': 50,
                'avg_price': 2520.50,
                'current_price': 2550.00,
                'pnl': 1480.00,
                'pnl_pct': 1.18,
                'product': 'INTRADAY',
                'strategy': 'EMA Cross'
            },
            {
                'symbol': 'TCS',
                'quantity': -25,
                'avg_price': 3400.00,
                'current_price': 3385.00,
                'pnl': 375.00,
                'pnl_pct': 0.44,
                'product': 'INTRADAY',
                'strategy': 'RSI Mean Reversion'
            }
        ]

        if positions_sample:
            positions_df = pd.DataFrame(positions_sample)

            # Add color coding for P&L
            def color_pnl(val):
                if val > 0:
                    return 'background-color: #d4edda'
                elif val < 0:
                    return 'background-color: #f8d7da'
                return ''

            styled_df = positions_df.style.applymap(color_pnl, subset=['pnl'])

            st.dataframe(styled_df, use_container_width=True)

            # Position summary
            st.subheader("📊 Position Summary")
            total_pnl = positions_df['pnl'].sum()
            total_exposure = sum(abs(p['quantity'] * p['current_price']) for p in positions_sample)

            col1, col2 = st.columns(2)
            with col1:
                DashboardComponents.create_metric_card(
                    "Total P&L", f"₹{total_pnl:,.2f}",
                    delta=total_pnl,
                    color="green" if total_pnl > 0 else "red"
                )

            with col2:
                DashboardComponents.create_metric_card(
                    "Total Exposure", f"₹{total_exposure:,.2f}",
                    color="blue"
                )

        else:
            st.info("No active positions")

        st.divider()
        st.header("📋 Pending Orders")

        # Sample orders data
        orders_sample = [
            {
                'symbol': 'HDFC',
                'type': 'BUY',
                'quantity': 100,
                'price': 1650.50,
                'status': 'PENDING',
                'strategy': 'Bollinger Bands',
                'time': datetime.now() - timedelta(minutes=5)
            }
        ]

        if orders_sample:
            orders_df = pd.DataFrame(orders_sample)
            orders_df['time'] = orders_df['time'].dt.strftime('%H:%M:%S')

            st.dataframe(orders_df, use_container_width=True)
        else:
            st.info("No pending orders")

    with tab4:  # Strategies
        st.header("⚡ Strategy Performance")

        # Sample strategy performance data
        strategies_data = [
            {
                'name': 'EMA Cross',
                'signals': 25,
                'trades': 18,
                'wins': 12,
                'losses': 6,
                'win_rate': 66.7,
                'pnl': 2.8,
                'status': 'ACTIVE'
            },
            {
                'name': 'RSI Mean Reversion',
                'signals': 18,
                'trades': 15,
                'wins': 9,
                'losses': 6,
                'win_rate': 60.0,
                'pnl': 1.2,
                'status': 'ACTIVE'
            },
            {
                'name': 'Bollinger Bands',
                'signals': 32,
                'trades': 28,
                'wins': 16,
                'losses': 12,
                'win_rate': 57.1,
                'pnl': 0.8,
                'status': 'PAUSED'
            },
            {
                'name': 'AI Model (XGBoost)',
                'signals': 15,
                'trades': 12,
                'wins': 8,
                'losses': 4,
                'win_rate': 66.7,
                'pnl': 3.5,
                'status': 'ACTIVE'
            }
        ]

        strategies_df = pd.DataFrame(strategies_data)

        # Strategy status badges
        def status_badge(status):
            if status == 'ACTIVE':
                return '<span style="background-color: #4CAF50; color: white; padding: 2px 8px; border-radius: 4px;">ACTIVE</span>'
            elif status == 'PAUSED':
                return '<span style="background-color: #FF9800; color: white; padding: 2px 8px; border-radius: 4px;">PAUSED</span>'
            else:
                return '<span style="background-color: #9E9E9E; color: white; padding: 2px 8px; border-radius: 4px;">STOPPED</span>'

        strategies_df['status'] = strategies_df['status'].apply(status_badge)

        st.dataframe(strategies_df, use_container_width=True)

        # Strategy controls
        st.subheader("🎛️ Strategy Controls")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Refresh Performance", type="secondary"):
                st.success("Strategy performance refreshed!")

        with col2:
            if st.button("⚙️ Configure Strategies", type="secondary"):
                st.info("Strategy configuration panel would open here")

    with tab5:  # Risk Management
        st.header("⚠️ Risk Management")

        # Risk metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            DashboardComponents.create_metric_card(
                "Risk Level", "MODERATE",
                help_text="Based on current market conditions",
                color="orange"
            )

        with col2:
            DashboardComponents.create_metric_card(
                "Daily Loss", "-0.8%",
                delta=-0.8,
                color="red"
            )

        with col3:
            DashboardComponents.create_metric_card(
                "Margin Used", "68.5%",
                help_text="68.5% of available margin",
                color="blue"
            )

        # Risk gauge
        st.subheader("📊 Risk Assessment")
        risk_score = 45  # Sample risk score
        fig_risk = DashboardComponents.create_risk_gauge(risk_score)
        st.plotly_chart(fig_risk, use_container_width=True)

        # Risk alerts
        st.subheader("🚨 Risk Alerts")
        alerts = [
            {"time": datetime.now() - timedelta(minutes=15), "type": "HIGH_VOLATILITY", "message": "High volatility detected in RELIANCE"},
            {"time": datetime.now() - timedelta(hours=1), "type": "MARGIN_WARNING", "message": "Margin utilization at 85%"}
        ]

        for alert in alerts:
            alert_color = "🔴" if alert["type"] == "HIGH_VOLATILITY" else "🟡"
            st.write(f"{alert_color} **{alert['time'].strftime('%H:%M')}** - {alert['message']}")

    with tab6:  # System & Health
        st.header("🔧 System Health")

        # System metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            DashboardComponents.create_metric_card(
                "Uptime", "3d 14h 25m",
                help_text="System running since",
                color="green"
            )

        with col2:
            DashboardComponents.create_metric_card(
                "Data Feed", "✅ Connected",
                help_text="Real-time data feeds",
                color="green"
            )

        with col3:
            DashboardComponents.create_metric_card(
                "API Calls", "1,245",
                help_text="API calls today",
                color="blue"
            )

        # Performance metrics
        st.subheader("⚡ Performance Metrics")

        perf_metrics = [
            {"metric": "Order Latency", "value": "125ms", "status": "Good"},
            {"metric": "Fill Rate", "value": "94.2%", "status": "Good"},
            {"metric": "Data Quality", "value": "99.8%", "status": "Excellent"},
            {"metric": "Slippage", "value": "0.12%", "status": "Good"}
        ]

        perf_df = pd.DataFrame(perf_metrics)
        st.dataframe(perf_df, use_container_width=True)

        # Error logs (sample)
        st.subheader("📝 Recent Logs")
        logs = [
            {"time": datetime.now() - timedelta(minutes=5), "level": "INFO", "message": "Order placed: RELIANCE BUY 50 @ 2520.50"},
            {"time": datetime.now() - timedelta(minutes=15), "level": "WARNING", "message": "High latency detected: 450ms"},
            {"time": datetime.now() - timedelta(hours=2), "level": "ERROR", "message": "API timeout: Angel One connection"},
        ]

        for log in logs:
            level_emoji = "ℹ️" if log["level"] == "INFO" else "⚠️" if log["level"] == "WARNING" else "❌"
            st.write(f"{level_emoji} **{log['time'].strftime('%H:%M')}** [{log['level']}] {log['message']}")

        # Auto-refresh
        if st.session_state.dashboard_data.get('auto_refresh', False):
            st.markdown("---")
            st.info(f"🔄 Auto-refreshing every {st.session_state.dashboard_data['refresh_interval']} seconds")
            time.sleep(st.session_state.dashboard_data['refresh_interval'])
            st.experimental_rerun()


def create_mock_trading_engine():
    """Create a mock trading engine for demonstration"""
    class MockTradingEngine:
        def get_status(self):
            return {
                'state': TradingState.RUNNING.value,
                'is_running': True,
                'is_paused': False,
                'emergency_stop': False,
                'active_strategies': 4,
                'total_signals': 150,
                'performance_metrics': {}
            }

        def __repr__(self):
            return "MockTradingEngine()"

    return MockTradingEngine()


if __name__ == "__main__":
    # For demonstration, create a mock engine if not available
    if TradingEngine is None:
        st.session_state.trading_engine = create_mock_trading_engine()
        logger.warning("Using mock trading engine - components not available")

    main()