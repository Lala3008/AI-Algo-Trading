"""
Base strategy interface for AI Algo Trading System
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from ...brokers import TransactionType, OrderType, ProductType, Exchange, MarketData
from ...config import get_config


class SignalType(Enum):
    """Signal types for trading strategies"""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    CLOSE = "CLOSE"
    REDUCE = "REDUCE"
    INCREASE = "INCREASE"


class SignalStrength(Enum):
    """Signal strength levels"""
    VERY_WEAK = 1
    WEAK = 2
    MODERATE = 3
    STRONG = 4
    VERY_STRONG = 5


class SignalTimeframe(Enum):
    """Signal timeframes"""
    TICK = "TICK"
    ONE_MINUTE = "1m"
    FIVE_MINUTE = "5m"
    FIFTEEN_MINUTE = "15m"
    THIRTY_MINUTE = "30m"
    ONE_HOUR = "1h"
    FOUR_HOUR = "4h"
    ONE_DAY = "1d"


@dataclass
class StrategySignal:
    """Strategy trading signal"""
    symbol: str
    signal_type: SignalType
    strength: SignalStrength
    confidence: float  # 0.0 to 1.0
    timeframe: SignalTimeframe
    timestamp: datetime = field(default_factory=datetime.now)

    # Trading parameters
    quantity: int
    price: Optional[float] = None
    order_type: OrderType = OrderType.MARKET
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    product_type: ProductType = ProductType.INTRADAY
    exchange: Exchange = Exchange.NSE

    # Strategy identification
    strategy_id: str
    signal_id: Optional[str] = None
    strategy_version: str = "1.0"

    # Additional data
    reasoning: Optional[str] = None
    indicators_used: List[str] = field(default_factory=list)
    risk_score: float = 0.0  # 0.0 to 1.0 (higher = riskier)
    expected_return: Optional[float] = None
    holding_period: Optional[int] = None  # Expected holding period in minutes

    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    tags: List[str] = field(default_factory=list)

    def is_expired(self) -> bool:
        """Check if signal has expired"""
        if not self.expires_at:
            return False
        return datetime.now() > self.expires_at

    def get_risk_adjusted_quantity(self, risk_per_trade: float, account_balance: float) -> int:
        """Calculate position size based on risk management"""
        if self.stop_loss and self.price:
            risk_per_unit = abs(self.price - self.stop_loss)
            if risk_per_unit > 0:
                max_quantity = int((account_balance * risk_per_trade) / risk_per_unit)
                return min(max_quantity, self.quantity)
        return self.quantity

    def to_dict(self) -> Dict[str, Any]:
        """Convert signal to dictionary"""
        return {
            'symbol': self.symbol,
            'signal_type': self.signal_type.value,
            'strength': self.strength.value,
            'confidence': self.confidence,
            'timeframe': self.timeframe.value,
            'timestamp': self.timestamp.isoformat(),
            'quantity': self.quantity,
            'price': self.price,
            'order_type': self.order_type.value,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'product_type': self.product_type.value,
            'exchange': self.exchange.value,
            'strategy_id': self.strategy_id,
            'signal_id': self.signal_id,
            'reasoning': self.reasoning,
            'indicators_used': self.indicators_used,
            'risk_score': self.risk_score,
            'expected_return': self.expected_return,
            'holding_period': self.holding_period,
            'created_at': self.created_at.isoformat(),
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'tags': self.tags
        }


@dataclass
class StrategyPerformance:
    """Strategy performance metrics"""
    strategy_id: str
    total_signals: int = 0
    successful_signals: int = 0
    failed_signals: int = 0

    # Performance metrics
    win_rate: float = 0.0
    avg_return: float = 0.0
    total_return: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0

    # Trading statistics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0

    # Time-based metrics
    avg_holding_time: float = 0.0  # minutes
    max_holding_time: float = 0.0
    min_holding_time: float = 0.0

    # Risk metrics
    var_95: float = 0.0
    max_position_size: float = 0.0
    avg_position_size: float = 0.0

    def update_performance(self, signal: StrategySignal, actual_return: float,
                        holding_time: float) -> None:
        """Update strategy performance with new signal result"""
        self.total_signals += 1
        self.total_trades += 1

        if actual_return > 0:
            self.successful_signals += 1
            self.winning_trades += 1
            self.total_return += actual_return
        else:
            self.failed_signals += 1
            self.losing_trades += 1
            self.total_return += actual_return

        # Update averages
        if self.total_trades > 0:
            self.avg_return = self.total_return / self.total_trades

        if self.winning_trades > 0:
            self.avg_win = sum([r for r in []]) / self.winning_trades  # Would track returns

        if self.losing_trades > 0:
            self.avg_loss = sum([r for r in []]) / self.losing_trades  # Would track returns

        # Update win rate
        self.win_rate = self.successful_signals / self.total_signals

        # Update holding times
        self.avg_holding_time = (
            (self.avg_holding_time * (self.total_trades - 1) + holding_time) /
            self.total_trades
        )

        self.max_holding_time = max(self.max_holding_time, holding_time)
        self.min_holding_time = min(self.min_holding_time, holding_time) if self.min_holding_time > 0 else holding_time

    def calculate_advanced_metrics(self, returns: List[float]) -> None:
        """Calculate advanced performance metrics"""
        if not returns:
            return

        # Calculate Sharpe ratio (assuming 0% risk-free rate)
        if len(returns) > 1:
            excess_returns = returns  # No risk-free rate adjustment for simplicity
            if len(excess_returns) > 1 and np.std(excess_returns) > 0:
                self.sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns)

        # Calculate Sortino ratio
        negative_returns = [r for r in returns if r < 0]
        if negative_returns:
            downside_deviation = np.std(negative_returns)
            if downside_deviation > 0:
                self.sortino_ratio = np.mean(returns) / downside_deviation

        # Calculate max drawdown
        cumulative_returns = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = running_max - cumulative_returns
        self.max_drawdown = np.max(drawdowns)

        # Calculate VaR (95%)
        if len(returns) > 0:
            self.var_95 = np.percentile(returns, 5)


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies

    Provides common functionality for:
    - Signal generation and validation
    - Performance tracking
    - Configuration management
    - Risk management integration
    - Market data processing
    """

    def __init__(self, strategy_id: str, config: Optional[Dict[str, Any]] = None):
        self.strategy_id = strategy_id
        self.config = config or {}
        self.logger = logging.getLogger(f"{__name__}.{strategy_id}")

        # Strategy state
        self.enabled = True
        self.initialized = False
        self.last_execution_time: Optional[datetime] = None
        self.execution_count = 0
        self.error_count = 0

        # Performance tracking
        self.performance = StrategyPerformance(strategy_id=strategy_id)
        self.signal_history: List[StrategySignal] = []
        self.active_signals: Dict[str, StrategySignal] = {}  # symbol -> signal

        # Market data cache
        self.market_data_cache: Dict[str, MarketData] = {}
        self.last_data_update: Dict[str, datetime] = {}

        # Configuration
        self.global_config = get_config()
        self.risk_per_trade = self.config.get('risk_per_trade', 0.02)
        self.max_signals_per_symbol = self.config.get('max_signals_per_symbol', 1)
        self.signal_expiry_minutes = self.config.get('signal_expiry_minutes', 60)
        self.min_confidence_threshold = self.config.get('min_confidence_threshold', 0.6)

        # Event callbacks
        self.on_signal_generated: List[Callable[[StrategySignal], None]] = []
        self.on_signal_expired: List[Callable[[StrategySignal], None]] = []
        self.on_performance_updated: List[Callable[[StrategyPerformance], None]] = []

        # Strategy metadata
        self.name = self.__class__.__name__
        self.version = "1.0"
        self.description = "Base trading strategy"
        self.author = "AI Trading System"
        self.required_timeframes: List[str] = []
        self.required_indicators: List[str] = []

        # Locks
        self.strategy_lock = asyncio.Lock()

    @abstractmethod
    async def initialize(self, broker) -> bool:
        """
        Initialize strategy with broker connection

        Args:
            broker: Broker instance for trading

        Returns:
            bool: True if initialization successful
        """
        pass

    @abstractmethod
    async def generate_signals(self, market_data: Dict[str, MarketData]) -> List[StrategySignal]:
        """
        Generate trading signals from market data

        Args:
            market_data: Dictionary of market data by symbol

        Returns:
            List of trading signals
        """
        pass

    @abstractmethod
    async def validate_signal(self, signal: StrategySignal) -> bool:
        """
        Validate trading signal before execution

        Args:
            signal: Trading signal to validate

        Returns:
            bool: True if signal is valid
        """
        pass

    async def process_market_data(self, market_data: Dict[str, MarketData]) -> None:
        """
        Process incoming market data

        Args:
            market_data: Dictionary of market data by symbol
        """
        try:
            # Update market data cache
            for symbol, data in market_data.items():
                self.market_data_cache[symbol] = data
                self.last_data_update[symbol] = datetime.now()

            # Clean up old signals
            await self._cleanup_expired_signals()

        except Exception as e:
            self.logger.error(f"Error processing market data: {str(e)}")

    async def execute_strategy(self, market_data: Dict[str, MarketData]) -> List[StrategySignal]:
        """
        Execute strategy and generate signals

        Args:
            market_data: Dictionary of market data by symbol

        Returns:
            List of filtered trading signals
        """
        if not self.enabled:
            return []

        if not self.initialized:
            self.logger.warning(f"Strategy {self.strategy_id} not initialized")
            return []

        try:
            async with self.strategy_lock:
                # Process market data
                await self.process_market_data(market_data)

                # Generate signals
                raw_signals = await self.generate_signals(market_data)

                # Validate signals
                validated_signals = []
                for signal in raw_signals:
                    if await self.validate_signal(signal):
                        validated_signals.append(signal)
                    else:
                        self.logger.warning(f"Signal validation failed: {signal}")

                # Filter signals
                filtered_signals = await self._filter_signals(validated_signals)

                # Store signals
                for signal in filtered_signals:
                    await self._store_signal(signal)

                # Update execution time
                self.last_execution_time = datetime.now()
                self.execution_count += 1

                return filtered_signals

        except Exception as e:
            self.logger.error(f"Error executing strategy {self.strategy_id}: {str(e)}")
            self.error_count += 1
            return []

    async def _store_signal(self, signal: StrategySignal) -> None:
        """Store signal and trigger callbacks"""
        try:
            # Add to history
            self.signal_history.append(signal)
            self.active_signals[signal.symbol] = signal

            # Trigger signal generated callbacks
            for callback in self.on_signal_generated:
                try:
                    await callback(signal)
                except Exception as e:
                    self.logger.error(f"Error in signal generated callback: {str(e)}")

        except Exception as e:
            self.logger.error(f"Error storing signal: {str(e)}")

    async def _filter_signals(self, signals: List[StrategySignal]) -> List[StrategySignal]:
        """Filter signals based on various criteria"""
        filtered_signals = []

        for signal in signals:
            # Check confidence threshold
            if signal.confidence < self.min_confidence_threshold:
                self.logger.debug(f"Signal confidence too low: {signal.confidence} < {self.min_confidence_threshold}")
                continue

            # Check maximum signals per symbol
            if signal.symbol in self.active_signals:
                if len([s for s in self.active_signals.values() if s.symbol == signal.symbol]) >= self.max_signals_per_symbol:
                    self.logger.debug(f"Too many signals for {signal.symbol}")
                    continue

            # Check risk score
            if signal.risk_score > 0.8:  # High risk threshold
                self.logger.debug(f"Signal risk too high: {signal.risk_score}")
                continue

            # Check for conflicting signals
            if await self._has_conflicting_signal(signal):
                self.logger.debug(f"Conflicting signal found for {signal.symbol}")
                continue

            filtered_signals.append(signal)

        return filtered_signals

    async def _has_conflicting_signal(self, new_signal: StrategySignal) -> bool:
        """Check if new signal conflicts with existing signals"""
        if new_signal.symbol not in self.active_signals:
            return False

        existing_signal = self.active_signals[new_signal.symbol]

        # Check for opposite direction signals
        if (new_signal.signal_type == SignalType.BUY and existing_signal.signal_type == SignalType.SELL) or \
           (new_signal.signal_type == SignalType.SELL and existing_signal.signal_type == SignalType.BUY):
            return True

        return False

    async def _cleanup_expired_signals(self) -> None:
        """Clean up expired signals"""
        try:
            expired_signals = []
            current_time = datetime.now()

            for symbol, signal in self.active_signals.items():
                if signal.is_expired():
                    expired_signals.append((symbol, signal))

            for symbol, signal in expired_signals:
                del self.active_signals[symbol]
                self.logger.info(f"Expired signal for {symbol}")

                # Trigger signal expired callbacks
                for callback in self.on_signal_expired:
                    try:
                        await callback(signal)
                    except Exception as e:
                        self.logger.error(f"Error in signal expired callback: {str(e)}")

        except Exception as e:
            self.logger.error(f"Error cleaning up expired signals: {str(e)}")

    async def update_performance(self, signal: StrategySignal, actual_return: float,
                              holding_time: float) -> None:
        """Update strategy performance"""
        try:
            self.performance.update_performance(signal, actual_return, holding_time)

            # Trigger performance update callbacks
            for callback in self.on_performance_updated:
                try:
                    await callback(self.performance)
                except Exception as e:
                    self.logger.error(f"Error in performance update callback: {str(e)}")

        except Exception as e:
            self.logger.error(f"Error updating performance: {str(e)}")

    def get_status(self) -> Dict[str, Any]:
        """Get current strategy status"""
        return {
            'strategy_id': self.strategy_id,
            'name': self.name,
            'enabled': self.enabled,
            'initialized': self.initialized,
            'last_execution': self.last_execution_time.isoformat() if self.last_execution_time else None,
            'execution_count': self.execution_count,
            'error_count': self.error_count,
            'active_signals': len(self.active_signals),
            'total_signals': len(self.signal_history),
            'performance': {
                'total_signals': self.performance.total_signals,
                'successful_signals': self.performance.successful_signals,
                'failed_signals': self.performance.failed_signals,
                'win_rate': self.performance.win_rate,
                'total_return': self.performance.total_return,
                'avg_return': self.performance.avg_return,
                'max_drawdown': self.performance.max_drawdown,
                'sharpe_ratio': self.performance.sharpe_ratio
            }
        }

    async def enable(self) -> None:
        """Enable the strategy"""
        self.enabled = True
        self.logger.info(f"Strategy {self.strategy_id} enabled")

    async def disable(self) -> None:
        """Disable the strategy"""
        self.enabled = False
        self.logger.info(f"Strategy {self.strategy_id} disabled")

    async def reset(self) -> None:
        """Reset strategy state"""
        try:
            async with self.strategy_lock:
                self.signal_history.clear()
                self.active_signals.clear()
                self.market_data_cache.clear()
                self.last_data_update.clear()

                self.last_execution_time = None
                self.execution_count = 0
                self.error_count = 0

                # Reset performance (keep history)
                self.performance = StrategyPerformance(strategy_id=self.strategy_id)

            self.logger.info(f"Strategy {self.strategy_id} reset")

        except Exception as e:
            self.logger.error(f"Error resetting strategy: {str(e)}")

    def get_latest_signal(self, symbol: str) -> Optional[StrategySignal]:
        """Get latest signal for a symbol"""
        return self.active_signals.get(symbol)

    def get_signal_history(self, symbol: Optional[str] = None,
                           limit: Optional[int] = None) -> List[StrategySignal]:
        """Get signal history"""
        history = self.signal_history

        if symbol:
            history = [s for s in history if s.symbol == symbol]

        if limit:
            history = history[-limit:]

        return history

    def add_signal_callback(self, callback: Callable[[StrategySignal], None]) -> None:
        """Add callback for signal generation"""
        self.on_signal_generated.append(callback)

    def add_performance_callback(self, callback: Callable[[StrategyPerformance], None]) -> None:
        """Add callback for performance updates"""
        self.on_performance_updated.append(callback)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.strategy_id}, enabled={self.enabled})"