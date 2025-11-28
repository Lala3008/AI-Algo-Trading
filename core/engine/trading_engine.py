"""
Main trading engine orchestrator for AI Algo Trading System
"""

import asyncio
import logging
import time
import signal
import sys
from datetime import datetime, time as dt_time, timezone, timedelta
from typing import Dict, List, Optional, Any, Callable, Set
from dataclasses import dataclass, field
from enum import Enum
import threading
import json
import pandas as pd
import numpy as np

from ..brokers import BaseBroker, OrderDetails, OrderResponse, OrderStatus, TransactionType
from ..strategies import BaseStrategy, StrategySignal
from ..risk import RiskManager
from ..hedging import HedgingEngine
from .order_manager import OrderManager
from .position_manager import PositionManager
from .market_data import MarketDataManager
from ...config import get_config


class TradingState(Enum):
    """Trading engine states"""
    INITIALIZING = "INITIALIZING"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class MarketPhase(Enum):
    """Market session phases"""
    PRE_MARKET = "PRE_MARKET"
    MARKET_OPEN = "MARKET_OPEN"
    MIDDAY = "MIDDAY"
    POST_MIDDAY = "POST_MIDDAY"
    MARKET_CLOSE = "MARKET_CLOSE"
    AFTER_HOURS = "AFTER_HOURS"
    CLOSED = "CLOSED"


@dataclass
class EngineConfig:
    """Trading engine configuration"""
    broker: BaseBroker
    strategies: List[BaseStrategy]
    risk_manager: RiskManager
    hedging_engine: Optional[HedgingEngine] = None

    # Trading parameters
    max_concurrent_strategies: int = 10
    order_execution_delay: float = 0.1  # seconds
    heartbeat_interval: int = 30  # seconds
    position_update_interval: int = 5  # seconds

    # Market data
    market_data_symbols: List[str] = field(default_factory=list)
    data_stream_enabled: bool = True
    historical_data_days: int = 30

    # Risk limits
    max_daily_loss: float = 0.05  # 5%
    max_open_positions: int = 10
    emergency_stop_enabled: bool = True

    # Performance monitoring
    performance_metrics_enabled: bool = True
    log_level: str = "INFO"
    persistence_enabled: bool = True


@dataclass
class TradingSession:
    """Trading session information"""
    session_id: str
    start_time: datetime
    end_time: datetime
    trading_date: datetime
    initial_balance: float
    current_balance: float
    realized_pnl: float
    unrealized_pnl: float
    trades_executed: int
    orders_placed: int
    errors_occurred: int

    # Session statistics
    winning_trades: int = 0
    losing_trades: int = 0
    best_trade: float = 0.0
    worst_trade: float = 0.0

    def update_pnl(self, realized: float, unrealized: float) -> None:
        """Update session P&L"""
        self.realized_pnl = realized
        self.unrealized_pnl = unrealized
        self.current_balance = self.initial_balance + realized

    def add_trade(self, pnl: float) -> None:
        """Add completed trade to statistics"""
        self.trades_executed += 1
        if pnl > 0:
            self.winning_trades += 1
            self.best_trade = max(self.best_trade, pnl)
        else:
            self.losing_trades += 1
            self.worst_trade = min(self.worst_trade, pnl)


class TradingEngine:
    """
    Main trading engine orchestrator

    Coordinates all trading activities including:
    - Broker connections
    - Strategy execution
    - Risk management
    - Order execution
    - Position management
    - Market data handling
    - Performance monitoring
    """

    def __init__(self, config: EngineConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Engine state
        self.state = TradingState.INITIALIZING
        self.market_phase = MarketPhase.CLOSED
        self.is_running = False
        self.is_paused = False
        self.emergency_stop_triggered = False

        # Trading session
        self.current_session: Optional[TradingSession] = None
        self.session_id_prefix = "TS"

        # Core components
        self.broker = config.broker
        self.strategies = config.strategies
        self.risk_manager = config.risk_manager
        self.hedging_engine = config.hedging_engine

        # Managers
        self.order_manager: Optional[OrderManager] = None
        self.position_manager: Optional[PositionManager] = None
        self.market_data_manager: Optional[MarketDataManager] = None

        # Async tasks
        self.main_loop_task: Optional[asyncio.Task] = None
        self.heartbeat_task: Optional[asyncio.Task] = None
        self.position_update_task: Optional[asyncio.Task] = None

        # Event loops and locks
        self.event_loop = asyncio.new_event_loop()
        self.engine_lock = asyncio.Lock()

        # Performance metrics
        self.performance_metrics: Dict[str, Any] = {}
        self.start_time: Optional[datetime] = None

        # Signal handlers
        self.setup_signal_handlers()

    async def initialize(self) -> bool:
        """
        Initialize the trading engine and all components
        """
        try:
            self.logger.info("Initializing trading engine...")
            self.state = TradingState.INITIALIZING

            # Initialize broker connection
            if not await self.broker.connect():
                raise RuntimeError("Failed to connect to broker")

            # Initialize managers
            self.order_manager = OrderManager(
                broker=self.broker,
                execution_delay=self.config.order_execution_delay
            )

            self.position_manager = PositionManager(
                broker=self.broker,
                update_interval=self.config.position_update_interval
            )

            self.market_data_manager = MarketDataManager(
                broker=self.broker,
                symbols=self.config.market_data_symbols,
                enable_streaming=self.config.data_stream_enabled
            )

            # Initialize strategies
            for strategy in self.strategies:
                if hasattr(strategy, 'initialize'):
                    await strategy.initialize(self.broker)

            # Initialize risk manager
            if hasattr(self.risk_manager, 'initialize'):
                await self.risk_manager.initialize(self.broker)

            # Initialize hedging engine
            if self.hedging_engine and hasattr(self.hedging_engine, 'initialize'):
                await self.hedging_engine.initialize(self.broker)

            # Load initial positions and orders
            await self.position_manager.load_positions()
            await self.order_manager.load_pending_orders()

            # Start market data stream
            if self.config.data_stream_enabled:
                await self.market_data_manager.start_streaming()

            self.state = TradingState.READY
            self.logger.info("Trading engine initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize trading engine: {str(e)}")
            self.state = TradingState.ERROR
            return False

    async def start(self) -> bool:
        """
        Start the trading engine main loop
        """
        if self.state != TradingState.READY:
            self.logger.error(f"Cannot start engine in state: {self.state}")
            return False

        try:
            self.logger.info("Starting trading engine...")
            self.state = TradingState.RUNNING
            self.is_running = True
            self.start_time = datetime.now()

            # Create new trading session
            await self.create_trading_session()

            # Start background tasks
            self.main_loop_task = asyncio.create_task(self.main_loop())
            self.heartbeat_task = asyncio.create_task(self.heartbeat_loop())
            self.position_update_task = asyncio.create_task(self.position_update_loop())

            self.logger.info("Trading engine started successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start trading engine: {str(e)}")
            self.state = TradingState.ERROR
            return False

    async def stop(self, graceful: bool = True) -> bool:
        """
        Stop the trading engine
        """
        try:
            self.logger.info(f"Stopping trading engine (graceful: {graceful})...")
            self.state = TradingState.STOPPING
            self.is_running = False

            # Cancel background tasks
            if self.main_loop_task and not self.main_loop_task.done():
                self.main_loop_task.cancel()

            if self.heartbeat_task and not self.heartbeat_task.done():
                self.heartbeat_task.cancel()

            if self.position_update_task and not self.position_update_task.done():
                self.position_update_task.cancel()

            # Cancel all pending orders if graceful shutdown
            if graceful:
                await self.cancel_all_pending_orders()

            # Close positions if emergency stop
            if not graceful and self.emergency_stop_triggered:
                await self.close_all_positions()

            # Stop market data streaming
            if self.market_data_manager:
                await self.market_data_manager.stop_streaming()

            # Disconnect from broker
            await self.broker.disconnect()

            self.state = TradingState.STOPPED
            self.logger.info("Trading engine stopped successfully")
            return True

        except Exception as e:
            self.logger.error(f"Error stopping trading engine: {str(e)}")
            return False

    async def pause(self) -> bool:
        """
        Pause trading (stop new order generation but keep monitoring)
        """
        if self.state != TradingState.RUNNING:
            return False

        async with self.engine_lock:
            self.is_paused = True
            self.logger.info("Trading paused - no new orders will be generated")
            return True

    async def resume(self) -> bool:
        """
        Resume trading after pause
        """
        if self.state != TradingState.PAUSED and self.state != TradingState.RUNNING:
            return False

        async with self.engine_lock:
            self.is_paused = False
            self.logger.info("Trading resumed - new order generation enabled")
            return True

    async def emergency_stop(self) -> bool:
        """
        Emergency stop - cancel all orders and close positions
        """
        self.logger.critical("EMERGENCY STOP triggered!")
        self.emergency_stop_triggered = True
        self.state = TradingState.EMERGENCY_STOP

        try:
            # Cancel all pending orders
            await self.cancel_all_pending_orders()

            # Close all positions
            await self.close_all_positions()

            # Stop the engine
            await self.stop(graceful=False)

            return True

        except Exception as e:
            self.logger.error(f"Error during emergency stop: {str(e)}")
            return False

    async def main_loop(self) -> None:
        """
        Main trading engine loop
        """
        self.logger.info("Starting main trading loop")

        while self.is_running:
            try:
                # Check market timing
                current_phase = self.get_market_phase()
                self.market_phase = current_phase

                # Only trade during market hours
                if current_phase not in [MarketPhase.MARKET_OPEN, MarketPhase.MIDDAY, MarketPhase.POST_MIDDAY]:
                    await asyncio.sleep(60)  # Wait 1 minute and check again
                    continue

                # Check if trading is paused
                if self.is_paused:
                    await asyncio.sleep(10)  # Wait 10 seconds and check again
                    continue

                # Get current market data
                market_data = await self.market_data_manager.get_latest_data()

                # Execute strategies
                strategy_signals = await self.execute_strategies(market_data)

                # Apply risk management
                filtered_signals = await self.apply_risk_management(strategy_signals)

                # Execute orders for approved signals
                await self.execute_signals(filtered_signals)

                # Check for hedging requirements
                if self.hedging_engine:
                    await self.check_hedging_requirements()

                # Small delay to prevent excessive CPU usage
                await asyncio.sleep(1)

            except asyncio.CancelledError:
                self.logger.info("Main loop cancelled")
                break
            except Exception as e:
                self.logger.error(f"Error in main loop: {str(e)}")
                await asyncio.sleep(5)  # Wait before retrying

        self.logger.info("Main trading loop ended")

    async def heartbeat_loop(self) -> None:
        """
        Heartbeat loop for system monitoring
        """
        while self.is_running:
            try:
                # Update performance metrics
                await self.update_performance_metrics()

                # Check system health
                await self.check_system_health()

                # Send heartbeat to monitoring systems
                await self.send_heartbeat()

                await asyncio.sleep(self.config.heartbeat_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in heartbeat loop: {str(e)}")

    async def position_update_loop(self) -> None:
        """
        Periodic position updates
        """
        while self.is_running:
            try:
                # Update positions from broker
                await self.position_manager.update_positions()

                # Update session P&L
                if self.current_session:
                    positions = await self.position_manager.get_all_positions()
                    unrealized_pnl = sum(pos.unrealized_pnl for pos in positions)
                    self.current_session.update_pnl(
                        self.current_session.realized_pnl,
                        unrealized_pnl
                    )

                await asyncio.sleep(self.config.position_update_interval)

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in position update loop: {str(e)}")

    async def execute_strategies(self, market_data: Dict[str, Any]) -> List[StrategySignal]:
        """
        Execute all active strategies and collect signals
        """
        signals = []

        for strategy in self.strategies:
            try:
                # Check if strategy is enabled
                if hasattr(strategy, 'enabled') and not strategy.enabled:
                    continue

                # Execute strategy
                strategy_signals = await strategy.generate_signals(market_data)

                if strategy_signals:
                    signals.extend(strategy_signals)
                    self.logger.debug(f"Strategy {strategy.name} generated {len(strategy_signals)} signals")

            except Exception as e:
                self.logger.error(f"Error executing strategy {strategy.name}: {str(e)}")

        return signals

    async def apply_risk_management(self, signals: List[StrategySignal]) -> List[StrategySignal]:
        """
        Apply risk management filters to strategy signals
        """
        filtered_signals = []

        for signal in signals:
            try:
                # Check risk limits
                if await self.risk_manager.validate_signal(signal):
                    filtered_signals.append(signal)
                else:
                    self.logger.warning(f"Signal rejected by risk manager: {signal}")

            except Exception as e:
                self.logger.error(f"Error applying risk management: {str(e)}")

        return filtered_signals

    async def execute_signals(self, signals: List[StrategySignal]) -> None:
        """
        Execute orders for approved signals
        """
        for signal in signals:
            try:
                # Convert signal to order
                order_details = self.signal_to_order(signal)

                # Place order through order manager
                order_response = await self.order_manager.place_order(order_details)

                if order_response:
                    self.logger.info(f"Order placed: {order_response.order_id}")
                    self.current_session.orders_placed += 1
                else:
                    self.logger.error(f"Failed to place order for signal: {signal}")

            except Exception as e:
                self.logger.error(f"Error executing signal: {str(e)}")
                self.current_session.errors_occurred += 1

    async def check_hedging_requirements(self) -> None:
        """
        Check if hedging is required and execute hedges
        """
        if not self.hedging_engine:
            return

        try:
            # Get current positions
            positions = await self.position_manager.get_all_positions()

            # Check hedging requirements
            hedge_actions = await self.hedging_engine.analyze_positions(positions)

            # Execute hedges if needed
            for action in hedge_actions:
                await self.execute_hedge_action(action)

        except Exception as e:
            self.logger.error(f"Error checking hedging requirements: {str(e)}")

    async def execute_hedge_action(self, hedge_action: Dict[str, Any]) -> None:
        """
        Execute a hedging action
        """
        try:
            # This would implement specific hedging logic
            # based on the hedge action type
            self.logger.info(f"Executing hedge action: {hedge_action}")

        except Exception as e:
            self.logger.error(f"Error executing hedge action: {str(e)}")

    def signal_to_order(self, signal: StrategySignal) -> OrderDetails:
        """
        Convert strategy signal to order details
        """
        return OrderDetails(
            symbol=signal.symbol,
            quantity=signal.quantity,
            order_type=signal.order_type,
            transaction_type=signal.transaction_type,
            price=signal.price,
            trigger_price=signal.stop_loss,
            product=signal.product_type
        )

    def get_market_phase(self) -> MarketPhase:
        """
        Determine current market phase based on Indian market hours
        """
        now = datetime.now().time()
        weekday = datetime.now().weekday()

        # Weekend - markets closed
        if weekday >= 5:  # Saturday, Sunday
            return MarketPhase.CLOSED

        # Pre-market (9:00 AM - 9:15 AM)
        if dt_time(9, 0) <= now < dt_time(9, 15):
            return MarketPhase.PRE_MARKET

        # Market open (9:15 AM - 11:30 AM)
        elif dt_time(9, 15) <= now < dt_time(11, 30):
            return MarketPhase.MARKET_OPEN

        # Midday break (11:30 AM - 1:00 PM)
        elif dt_time(11, 30) <= now < dt_time(13, 0):
            return MarketPhase.MIDDAY

        # Post-midday (1:00 PM - 3:15 PM)
        elif dt_time(13, 0) <= now < dt_time(15, 15):
            return MarketPhase.POST_MIDDAY

        # Market close (3:15 PM - 3:30 PM)
        elif dt_time(15, 15) <= now < dt_time(15, 30):
            return MarketPhase.MARKET_CLOSE

        # After hours (3:30 PM - 9:00 PM)
        elif dt_time(15, 30) <= now < dt_time(21, 0):
            return MarketPhase.AFTER_HOURS

        # Outside trading hours
        else:
            return MarketPhase.CLOSED

    async def create_trading_session(self) -> None:
        """
        Create a new trading session
        """
        session_id = f"{self.session_id_prefix}_{int(time.time())}"

        # Get initial balance
        try:
            balance = await self.broker.get_balance()
            initial_balance = balance.net_balance
        except:
            initial_balance = 0.0

        self.current_session = TradingSession(
            session_id=session_id,
            start_time=datetime.now(),
            end_time=datetime.now(),  # Will be updated when session ends
            trading_date=datetime.now(),
            initial_balance=initial_balance,
            current_balance=initial_balance,
            realized_pnl=0.0,
            unrealized_pnl=0.0,
            trades_executed=0,
            orders_placed=0,
            errors_occurred=0
        )

        self.logger.info(f"Created trading session: {session_id}")

    async def cancel_all_pending_orders(self) -> None:
        """
        Cancel all pending orders
        """
        try:
            order_book = await self.broker.get_order_book()

            for order in order_book:
                if order.status in [OrderStatus.PENDING, OrderStatus.SUBMITTED]:
                    success = await self.broker.cancel_order(order.order_id)
                    if success:
                        self.logger.info(f"Cancelled order: {order.order_id}")
                    else:
                        self.logger.error(f"Failed to cancel order: {order.order_id}")

        except Exception as e:
            self.logger.error(f"Error cancelling orders: {str(e)}")

    async def close_all_positions(self) -> None:
        """
        Close all open positions (emergency liquidation)
        """
        try:
            positions = await self.broker.get_positions()

            for position in positions:
                # Create opposite order to close position
                close_order = OrderDetails(
                    symbol=position.symbol,
                    quantity=abs(position.quantity),
                    order_type=self.config.liquidity_order_type,
                    transaction_type=TransactionType.SELL if position.quantity > 0 else TransactionType.BUY,
                    product=position.product,
                    exchange=position.exchange
                )

                await self.broker.place_order(close_order)

        except Exception as e:
            self.logger.error(f"Error closing positions: {str(e)}")

    async def update_performance_metrics(self) -> None:
        """
        Update performance metrics
        """
        if not self.config.performance_metrics_enabled:
            return

        try:
            # Calculate uptime
            if self.start_time:
                uptime = (datetime.now() - self.start_time).total_seconds()
                self.performance_metrics['uptime_seconds'] = uptime

            # Update session metrics
            if self.current_session:
                self.performance_metrics['session_id'] = self.current_session.session_id
                self.performance_metrics['realized_pnl'] = self.current_session.realized_pnl
                self.performance_metrics['unrealized_pnl'] = self.current_session.unrealized_pnl
                self.performance_metrics['total_pnl'] = (
                    self.current_session.realized_pnl + self.current_session.unrealized_pnl
                )
                self.performance_metrics['trades_executed'] = self.current_session.trades_executed
                self.performance_metrics['orders_placed'] = self.current_session.orders_placed
                self.performance_metrics['win_rate'] = (
                    self.current_session.winning_trades / max(self.current_session.trades_executed, 1)
                )

        except Exception as e:
            self.logger.error(f"Error updating performance metrics: {str(e)}")

    async def check_system_health(self) -> None:
        """
        Check system health and perform health checks
        """
        try:
            # Check broker connection
            if not self.broker.is_connected:
                self.logger.warning("Broker connection lost - attempting reconnection")
                await self.broker.connect()

            # Check daily loss limits
            if self.current_session:
                daily_pnl_pct = (
                    self.current_session.total_pnl / self.current_session.initial_balance
                )

                if daily_pnl_pct < -self.config.max_daily_loss:
                    self.logger.critical("Daily loss limit exceeded - triggering emergency stop")
                    await self.emergency_stop()

            # Check position limits
            positions = await self.position_manager.get_all_positions()
            if len(positions) > self.config.max_open_positions:
                self.logger.warning("Position limit exceeded")

        except Exception as e:
            self.logger.error(f"Error in health check: {str(e)}")

    async def send_heartbeat(self) -> None:
        """
        Send heartbeat to monitoring systems
        """
        try:
            heartbeat_data = {
                'timestamp': datetime.now().isoformat(),
                'state': self.state.value,
                'market_phase': self.market_phase.value,
                'is_paused': self.is_paused,
                'performance_metrics': self.performance_metrics
            }

            # This would send to monitoring systems (e.g., Telegram, database, etc.)
            # For now, just log it
            self.logger.debug(f"Heartbeat: {json.dumps(heartbeat_data, indent=2)}")

        except Exception as e:
            self.logger.error(f"Error sending heartbeat: {str(e)}")

    def setup_signal_handlers(self) -> None:
        """
        Setup signal handlers for graceful shutdown
        """
        def signal_handler(signum, frame):
            self.logger.info(f"Received signal {signum} - initiating shutdown")
            asyncio.create_task(self.stop())

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def get_status(self) -> Dict[str, Any]:
        """
        Get current engine status
        """
        return {
            'state': self.state.value,
            'market_phase': self.market_phase.value,
            'is_running': self.is_running,
            'is_paused': self.is_paused,
            'emergency_stop': self.emergency_stop_triggered,
            'session': self.current_session.__dict__ if self.current_session else None,
            'performance_metrics': self.performance_metrics,
            'broker_connected': self.broker.is_connected if self.broker else False,
            'active_strategies': len([s for s in self.strategies if getattr(s, 'enabled', True)])
        }

    def __repr__(self) -> str:
        return f"TradingEngine(state={self.state.value}, broker={self.broker.__class__.__name__})"