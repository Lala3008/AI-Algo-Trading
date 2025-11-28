"""
Position manager for portfolio tracking
"""

import asyncio
import logging
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
import pandas as pd
import numpy as np

from ..brokers import (
    BaseBroker, Position, ProductType, Exchange,
    Balance, MarketData, BrokerError
)


class PositionStatus(Enum):
    """Position status"""
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    PARTIAL_CLOSE = "PARTIAL_CLOSE"
    ADJUSTED = "ADJUSTED"
    CORRECTION = "CORRECTION"


@dataclass
class PositionMetrics:
    """Position-level metrics"""
    total_positions: int = 0
    long_positions: int = 0
    short_positions: int = 0

    # P&L metrics
    total_unrealized_pnl: float = 0.0
    total_realized_pnl: float = 0.0
    total_pnl: float = 0.0

    # Risk metrics
    total_exposure: float = 0.0
    max_exposure: float = 0.0
    exposure_ratio: float = 0.0  # exposure / available margin

    # Sector distribution
    sector_exposure: Dict[str, float] = field(default_factory=dict)
    max_sector_exposure: float = 0.0

    # Performance metrics
    winning_positions: int = 0
    losing_positions: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0

    # Time metrics
    avg_hold_time: float = 0.0  # minutes
    max_hold_time: float = 0.0
    min_hold_time: float = 0.0

    # Concentration metrics
    top_10_exposure: float = 0.0
    concentration_ratio: float = 0.0  # exposure of top position

    def calculate_exposure_ratio(self, available_margin: float) -> None:
        """Calculate exposure ratio"""
        if available_margin > 0:
            self.exposure_ratio = self.total_exposure / available_margin

    def calculate_win_rate(self) -> None:
        """Calculate win rate"""
        total_closed = self.winning_positions + self.losing_positions
        if total_closed > 0:
            self.win_rate = self.winning_positions / total_closed

    def calculate_profit_factor(self) -> None:
        """Calculate profit factor (gross profit / gross loss)"""
        if self.avg_loss != 0:
            self.profit_factor = abs(self.avg_win / self.avg_loss)

    def update_sector_exposure(self, symbol: str, exposure: float, sector_map: Dict[str, str]) -> None:
        """Update sector exposure"""
        sector = sector_map.get(symbol, "OTHER")
        self.sector_exposure[sector] = self.sector_exposure.get(sector, 0.0) + abs(exposure)


@dataclass
class PositionHistory:
    """Position history record"""
    position_id: str
    symbol: str
    quantity: int
    entry_price: float
    exit_price: Optional[float]
    entry_time: datetime
    exit_time: Optional[datetime]
    product_type: ProductType
    exchange: Exchange

    # P&L information
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    total_pnl: float = 0.0

    # Trade breakdown
    trades: List[Dict[str, Any]] = field(default_factory=list)

    # Strategy information
    strategy_id: Optional[str] = None
    signal_id: Optional[str] = None

    # Performance metrics
    max_profit: float = 0.0
    max_loss: float = 0.0
    max_drawdown: float = 0.0
    hold_time_minutes: float = 0.0

    # Risk metrics
    max_exposure: float = 0.0
    exposure_at_entry: float = 0.0

    def calculate_hold_time(self) -> None:
        """Calculate position hold time"""
        if self.exit_time and self.entry_time:
            self.hold_time_minutes = (self.exit_time - self.entry_time).total_seconds() / 60

    def add_trade(self, trade: Dict[str, Any]) -> None:
        """Add trade to position history"""
        self.trades.append(trade)

        # Update realized P&L
        if 'pnl' in trade:
            self.realized_pnl += trade['pnl']

        # Update max profit/loss
        if self.realized_pnl > self.max_profit:
            self.max_profit = self.realized_pnl
        if self.realized_pnl < self.max_loss:
            self.max_loss = self.realized_pnl

    def close_position(self, exit_price: float, exit_time: datetime) -> None:
        """Close position and calculate final metrics"""
        self.exit_price = exit_price
        self.exit_time = exit_time

        # Calculate total P&L
        if self.quantity and self.entry_price and exit_price:
            pnl_per_unit = (exit_price - self.entry_price) * (1 if self.quantity > 0 else -1)
            self.total_pnl = self.realized_pnl + (abs(self.quantity) * pnl_per_unit)

        # Calculate hold time
        self.calculate_hold_time()


@dataclass
class PositionAlert:
    """Position alert configuration"""
    alert_type: str  # PNL_THRESHOLD, EXPOSURE_LIMIT, TIME_LIMIT, etc.
    threshold: float
    action: str  # ALERT, REDUCE, CLOSE
    cooldown_minutes: int = 15  # Minimum time between same alerts
    enabled: bool = True
    last_triggered: Optional[datetime] = None
    callback: Optional[Callable] = None

    def should_trigger(self, current_value: float, position: 'PositionTracking') -> bool:
        """Check if alert should trigger"""
        if not self.enabled:
            return False

        # Check cooldown
        if self.last_triggered:
            time_since_last = (datetime.now() - self.last_triggered).total_seconds() / 60
            if time_since_last < self.cooldown_minutes:
                return False

        # Check threshold
        triggered = False
        if self.alert_type == "PNL_THRESHOLD":
            triggered = abs(current_value) >= self.threshold
        elif self.alert_type == "EXPOSURE_LIMIT":
            triggered = current_value >= self.threshold
        elif self.alert_type == "TIME_LIMIT":
            hold_time = (datetime.now() - position.entry_time).total_seconds() / 60
            triggered = hold_time >= self.threshold
        elif self.alert_type == "LOSS_THRESHOLD":
            triggered = current_value <= -self.threshold

        if triggered:
            self.last_triggered = datetime.now()

        return triggered


@dataclass
class PositionTracking:
    """Active position tracking"""
    position_id: str
    symbol: str
    quantity: int
    current_quantity: int
    average_price: float
    current_price: float

    # Position details
    product_type: ProductType
    exchange: Exchange
    entry_time: datetime
    last_update: datetime = field(default_factory=datetime.now)

    # P&L tracking
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    total_pnl: float = 0.0

    # Price tracking
    entry_price_high: float = 0.0
    entry_price_low: float = 0.0
    max_profit: float = 0.0
    max_loss: float = 0.0
    max_drawdown: float = 0.0

    # Risk management
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    initial_stop: Optional[float] = None
    trail_stop: Optional[float] = None

    # Position management
    lot_size: Optional[int] = None
    instrument_type: Optional[str] = None
    sector: Optional[str] = None

    # Strategy information
    strategy_id: Optional[str] = None
    signal_id: Optional[str] = None

    # Alerts
    alerts: List[PositionAlert] = field(default_factory=list)
    alert_history: List[Dict[str, Any]] = field(default_factory=list)

    # Trading history
    trades: List[Dict[str, Any]] = field(default_factory=list)

    # Position status
    status: PositionStatus = PositionStatus.OPEN
    partial_closes: int = 0

    def update_price(self, new_price: float, timestamp: Optional[datetime] = None) -> None:
        """Update position price and P&L"""
        if timestamp:
            self.last_update = timestamp
        else:
            self.last_update = datetime.now()

        old_price = self.current_price
        self.current_price = new_price

        # Update P&L
        self.calculate_pnl()

        # Update price tracking
        if self.quantity > 0:
            # Long position
            self.max_profit = max(self.max_profit, self.unrealized_pnl)
            self.max_loss = min(self.max_loss, self.unrealized_pnl)
            self.entry_price_high = max(self.entry_price_high, new_price)
            self.entry_price_low = min(self.entry_price_low, new_price)
        else:
            # Short position
            self.max_profit = max(self.max_profit, self.unrealized_pnl)
            self.max_loss = min(self.max_loss, self.unrealized_pnl)
            self.entry_price_low = max(self.entry_price_low, new_price)
            self.entry_price_high = min(self.entry_price_high, new_price)

        # Calculate drawdown
        if self.max_profit > 0:
            self.max_drawdown = max(self.max_drawdown, self.max_profit - self.unrealized_pnl)

        # Update trailing stop if needed
        self.update_trailing_stop()

    def calculate_pnl(self) -> None:
        """Calculate current P&L"""
        if self.current_quantity and self.current_price and self.average_price:
            if self.current_quantity > 0:
                # Long position
                pnl_per_unit = self.current_price - self.average_price
            else:
                # Short position
                pnl_per_unit = self.average_price - self.current_price

            self.unrealized_pnl = abs(self.current_quantity) * pnl_per_unit
            self.total_pnl = self.realized_pnl + self.unrealized_pnl
        else:
            self.unrealized_pnl = 0.0
            self.total_pnl = self.realized_pnl

    def get_exposure(self) -> float:
        """Get position exposure (margin required)"""
        if self.current_quantity and self.current_price:
            return abs(self.current_quantity) * self.current_price
        return 0.0

    def update_trailing_stop(self) -> None:
        """Update trailing stop if configured"""
        if not self.trail_stop or not self.stop_loss:
            return

        if self.unrealized_pnl > 0:
            # Move stop loss up by trail amount
            new_stop = self.stop_loss + self.trail_stop
            if new_stop > self.stop_loss:
                self.stop_loss = new_stop

    def check_alerts(self) -> List[PositionAlert]:
        """Check and return triggered alerts"""
        triggered_alerts = []

        for alert in self.alerts:
            try:
                should_trigger = False
                current_value = 0.0

                if alert.alert_type == "PNL_THRESHOLD":
                    current_value = self.total_pnl
                    should_trigger = abs(current_value) >= alert.threshold
                elif alert.alert_type == "EXPOSURE_LIMIT":
                    current_value = self.get_exposure()
                    should_trigger = current_value >= alert.threshold
                elif alert.alert_type == "TIME_LIMIT":
                    hold_time = (datetime.now() - self.entry_time).total_seconds() / 60
                    current_value = hold_time
                    should_trigger = hold_time >= alert.threshold
                elif alert.alert_type == "LOSS_THRESHOLD":
                    current_value = self.total_pnl
                    should_trigger = current_value <= -alert.threshold
                elif alert.alert_type == "STOP_LOSS_HIT":
                    if self.stop_loss and self.current_price:
                        if self.current_quantity > 0:
                            should_trigger = self.current_price <= self.stop_loss
                        else:
                            should_trigger = self.current_price >= self.stop_loss
                elif alert.alert_type == "TAKE_PROFIT_HIT":
                    if self.take_profit and self.current_price:
                        if self.current_quantity > 0:
                            should_trigger = self.current_price >= self.take_profit
                        else:
                            should_trigger = self.current_price <= self.take_profit

                if should_trigger and alert.should_trigger(current_value, self):
                    triggered_alerts.append(alert)
                    self.alert_history.append({
                        'alert_type': alert.alert_type,
                        'threshold': alert.threshold,
                        'current_value': current_value,
                        'timestamp': datetime.now(),
                        'action': alert.action
                    })

                    # Execute callback if provided
                    if alert.callback:
                        try:
                            alert.callback(self, alert, current_value)
                        except Exception as e:
                            logging.getLogger(__name__).error(f"Position alert callback error: {str(e)}")

            except Exception as e:
                logging.getLogger(__name__).error(f"Error checking position alert: {str(e)}")

        return triggered_alerts

    def add_trade(self, trade: Dict[str, Any]) -> None:
        """Add trade to position history"""
        self.trades.append(trade)

        # Update realized P&L
        if 'pnl' in trade:
            self.realized_pnl += trade['pnl']
            self.calculate_pnl()

        # Update quantity for partial closes
        if 'quantity' in trade:
            self.current_quantity += trade['quantity']

        # Update status
        if self.current_quantity == 0:
            self.status = PositionStatus.CLOSED
        elif abs(self.current_quantity) < abs(self.quantity):
            self.status = PositionStatus.PARTIAL_CLOSE

    def close_position(self, exit_price: float, timestamp: Optional[datetime] = None) -> float:
        """Close position and return realized P&L"""
        if not timestamp:
            timestamp = datetime.now()

        # Calculate final P&L
        if self.current_quantity and self.average_price:
            if self.current_quantity > 0:
                pnl_per_unit = exit_price - self.average_price
            else:
                pnl_per_unit = self.average_price - exit_price

            realized_amount = abs(self.current_quantity) * pnl_per_unit
        else:
            realized_amount = 0.0

        # Add final trade
        final_trade = {
            'timestamp': timestamp,
            'price': exit_price,
            'quantity': -self.current_quantity,
            'pnl': realized_amount,
            'trade_type': 'CLOSE'
        }
        self.add_trade(final_trade)

        # Update status
        self.status = PositionStatus.CLOSED
        self.last_update = timestamp

        return realized_amount


class PositionManager:
    """
    Manages portfolio position tracking and management

    Handles:
    - Real-time position monitoring
    - P&L calculation and tracking
    - Risk exposure monitoring
    - Position alerts and notifications
    - Position history and metrics
    - Sector concentration analysis
    - Position sizing and risk management
    """

    def __init__(self, broker: BaseBroker, update_interval: int = 5):
        self.broker = broker
        self.update_interval = update_interval
        self.logger = logging.getLogger(__name__)

        # Position tracking
        self.positions: Dict[str, PositionTracking] = {}  # position_id -> tracking
        self.position_history: List[PositionHistory] = []
        self.symbol_positions: Dict[str, str] = {}  # symbol -> position_id

        # Position metrics
        self.metrics = PositionMetrics()
        self.last_metrics_update: Optional[datetime] = None

        # Sector mapping (would be loaded from external source)
        self.sector_map: Dict[str, str] = {
            'RELIANCE': 'ENERGY',
            'TCS': 'IT',
            'HDFC': 'FINANCIAL',
            'INFY': 'IT',
            'HINDUNILVR': 'CONSUMER_GOODS',
            'SBIN': 'FINANCIAL',
            'BAJFINANCE': 'FINANCIAL',
            'NIFTY 50': 'INDEX',
            'BANKNIFTY': 'INDEX'
        }

        # Background tasks
        self.update_task: Optional[asyncio.Task] = None
        self.alert_task: Optional[asyncio.Task] = None
        self.metrics_task: Optional[asyncio.Task] = None

        # Configuration
        self.is_monitoring = False
        self.alerts_enabled = True
        self.history_retention_days = 365

        # Locks
        self.position_lock = asyncio.Lock()

        # Event callbacks
        self.on_position_opened: List[Callable] = []
        self.on_position_closed: List[Callable] = []
        self.on_position_alert: List[Callable] = []
        self.on_pnl_update: List[Callable] = []

    async def initialize(self) -> bool:
        """Initialize position manager"""
        try:
            # Load existing positions from broker
            await self.load_positions()

            # Start monitoring tasks
            await self.start_monitoring()

            self.logger.info("Position manager initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize position manager: {str(e)}")
            return False

    async def add_position(self, symbol: str, quantity: int, price: float,
                          product_type: ProductType = ProductType.INTRADAY,
                          exchange: Exchange = Exchange.NSE,
                          strategy_id: Optional[str] = None,
                          signal_id: Optional[str] = None) -> PositionTracking:
        """
        Add new position

        Args:
            symbol: Trading symbol
            quantity: Position quantity
            price: Average entry price
            product_type: Product type
            exchange: Exchange
            strategy_id: Strategy ID
            signal_id: Signal ID

        Returns:
            PositionTracking: Created position tracking object
        """
        position_id = f"{symbol}_{int(datetime.now().timestamp())}"

        # Create position tracking
        position = PositionTracking(
            position_id=position_id,
            symbol=symbol,
            quantity=quantity,
            current_quantity=quantity,
            average_price=price,
            current_price=price,
            product_type=product_type,
            exchange=exchange,
            entry_time=datetime.now(),
            sector=self.sector_map.get(symbol, "OTHER"),
            strategy_id=strategy_id,
            signal_id=signal_id
        )

        # Add initial alerts
        await self.setup_position_alerts(position)

        # Add to tracking
        async with self.position_lock:
            self.positions[position_id] = position
            self.symbol_positions[symbol] = position_id

        # Update metrics
        await self.update_metrics()

        # Trigger callbacks
        for callback in self.on_position_opened:
            try:
                callback(position)
            except Exception as e:
                self.logger.error(f"Error in position opened callback: {str(e)}")

        self.logger.info(f"Added position: {position_id} ({symbol}, {quantity} @ {price})")
        return position

    async def update_position(self, position_id: str, **updates) -> bool:
        """
        Update existing position

        Args:
            position_id: Position ID to update
            **updates: Fields to update

        Returns:
            bool: True if update successful
        """
        async with self.position_lock:
            if position_id not in self.positions:
                self.logger.warning(f"Position {position_id} not found")
                return False

            position = self.positions[position_id]

        # Apply updates
        for field, value in updates.items():
            if hasattr(position, field):
                setattr(position, field, value)

        # Recalculate P&L if price updated
        if 'current_price' in updates:
            position.calculate_pnl()

        position.last_update = datetime.now()

        # Update metrics
        await self.update_metrics()

        return True

    async def close_position(self, position_id: str, exit_price: float,
                           reason: Optional[str] = None) -> float:
        """
        Close position and move to history

        Args:
            position_id: Position ID to close
            exit_price: Exit price
            reason: Reason for closing

        Returns:
            float: Realized P&L from position
        """
        async with self.position_lock:
            if position_id not in self.positions:
                self.logger.warning(f"Position {position_id} not found for closing")
                return 0.0

            position = self.positions[position_id]

        # Close position
        realized_pnl = position.close_position(exit_price)

        # Create history record
        history = PositionHistory(
            position_id=position.position_id,
            symbol=position.symbol,
            quantity=position.quantity,
            entry_price=position.average_price,
            exit_price=exit_price,
            entry_time=position.entry_time,
            exit_time=position.last_update,
            product_type=position.product_type,
            exchange=position.exchange,
            realized_pnl=position.realized_pnl,
            unrealized_pnl=position.unrealized_pnl,
            total_pnl=position.total_pnl,
            trades=position.trades,
            strategy_id=position.strategy_id,
            signal_id=position.signal_id,
            max_profit=position.max_profit,
            max_loss=position.max_loss,
            max_drawdown=position.max_drawdown,
            hold_time_minutes=(position.last_update - position.entry_time).total_seconds() / 60,
            max_exposure=position.get_exposure()
        )

        # Move to history
        async with self.position_lock:
            self.position_history.append(history)
            del self.positions[position_id]
            if position.symbol in self.symbol_positions:
                del self.symbol_positions[position.symbol]

        # Update metrics
        await self.update_metrics()

        # Log closing
        self.logger.info(f"Closed position {position_id}: P&L={realized_pnl:.2f}, Reason={reason}")

        # Trigger callbacks
        for callback in self.on_position_closed:
            try:
                callback(position, realized_pnl, reason)
            except Exception as e:
                self.logger.error(f"Error in position closed callback: {str(e)}")

        return realized_pnl

    async def partial_close(self, position_id: str, quantity: int,
                           exit_price: float) -> float:
        """
        Partial close of position

        Args:
            position_id: Position ID to partially close
            quantity: Quantity to close (positive number)
            exit_price: Exit price

        Returns:
            float: Realized P&L from partial close
        """
        async with self.position_lock:
            if position_id not in self.positions:
                self.logger.warning(f"Position {position_id} not found for partial close")
                return 0.0

            position = self.positions[position_id]

        # Check if quantity is valid
        if quantity > abs(position.current_quantity):
            self.logger.warning(f"Cannot close {quantity}, position has {abs(position.current_quantity)}")
            return 0.0

        # Calculate P&L for partial close
        if position.current_quantity > 0:
            pnl_per_unit = exit_price - position.average_price
        else:
            pnl_per_unit = position.average_price - exit_price

        realized_pnl = quantity * pnl_per_unit

        # Add trade to position
        trade = {
            'timestamp': datetime.now(),
            'price': exit_price,
            'quantity': -quantity if position.current_quantity > 0 else quantity,
            'pnl': realized_pnl,
            'trade_type': 'PARTIAL_CLOSE'
        }
        position.add_trade(trade)

        # Update position
        position.status = PositionStatus.PARTIAL_CLOSE
        position.partial_closes += 1

        # Update metrics
        await self.update_metrics()

        self.logger.info(f"Partial close {position_id}: {quantity} @ {exit_price}, P&L={realized_pnl:.2f}")

        return realized_pnl

    async def update_positions(self) -> None:
        """Update all positions from broker"""
        try:
            # Get current positions from broker
            broker_positions = await self.broker.get_positions()

            async with self.position_lock:
                # Track current positions
                current_positions = set()

                for broker_pos in broker_positions:
                    symbol = broker_pos.symbol
                    quantity = broker_pos.quantity
                    current_price = broker_pos.current_price

                    # Check if we have this position
                    if symbol in self.symbol_positions:
                        position_id = self.symbol_positions[symbol]
                        if position_id in self.positions:
                            # Update existing position
                            position = self.positions[position_id]
                            position.update_price(current_price)
                            position.current_quantity = quantity
                            current_positions.add(position_id)

                    else:
                        # New position - add to tracking
                        position = await self.add_position(
                            symbol=symbol,
                            quantity=quantity,
                            price=broker_pos.average_price,
                            current_price=current_price,
                            product_type=broker_pos.product,
                            exchange=broker_pos.exchange
                        )
                        current_positions.add(position.position_id)

                # Remove closed positions
                positions_to_remove = []
                for position_id, position in self.positions.items():
                    if position_id not in current_positions:
                        # Check if position actually closed (quantity = 0)
                        if position.current_quantity == 0:
                            positions_to_remove.append(position_id)

                # Move closed positions to history
                for position_id in positions_to_remove:
                    position = self.positions[position_id]
                    await self.close_position(position_id, position.current_price, "Broker sync")

            # Update market data for all positions
            await self.update_position_prices()

        except Exception as e:
            self.logger.error(f"Error updating positions: {str(e)}")

    async def update_position_prices(self) -> None:
        """Update current prices for all positions"""
        if not self.positions:
            return

        try:
            # Get symbols for active positions
            symbols = list(set(pos.symbol for pos in self.positions.values()))

            # Get market data
            market_data = await self.broker.get_market_data(symbols)

            # Update position prices
            async with self.position_lock:
                for data in market_data:
                    symbol = data.symbol
                    if symbol in self.symbol_positions:
                        position_id = self.symbol_positions[symbol]
                        if position_id in self.positions:
                            position = self.positions[position_id]
                            old_pnl = position.total_pnl
                            position.update_price(data.last_price, data.timestamp)

                            # Trigger P&L update callbacks if P&L changed significantly
                            if abs(position.total_pnl - old_pnl) > 0.01:  # 0.01 threshold
                                for callback in self.on_pnl_update:
                                    try:
                                        callback(position, old_pnl, position.total_pnl)
                                    except Exception as e:
                                        self.logger.error(f"Error in P&L update callback: {str(e)}")

        except Exception as e:
            self.logger.error(f"Error updating position prices: {str(e)}")

    async def get_position(self, position_id: str) -> Optional[PositionTracking]:
        """Get position by ID"""
        async with self.position_lock:
            return self.positions.get(position_id)

    async def get_position_by_symbol(self, symbol: str) -> Optional[PositionTracking]:
        """Get position by symbol"""
        async with self.position_lock:
            position_id = self.symbol_positions.get(symbol)
            if position_id:
                return self.positions.get(position_id)
            return None

    async def get_all_positions(self) -> List[PositionTracking]:
        """Get all active positions"""
        async with self.position_lock:
            return list(self.positions.values())

    async def get_positions_by_strategy(self, strategy_id: str) -> List[PositionTracking]:
        """Get positions by strategy"""
        async with self.position_lock:
            return [pos for pos in self.positions.values() if pos.strategy_id == strategy_id]

    async def get_positions_by_sector(self, sector: str) -> List[PositionTracking]:
        """Get positions by sector"""
        async with self.position_lock:
            return [pos for pos in self.positions.values() if pos.sector == sector]

    async def calculate_metrics(self) -> PositionMetrics:
        """Calculate current position metrics"""
        async with self.position_lock:
            positions = list(self.positions.values())

        metrics = PositionMetrics()

        if not positions:
            return metrics

        # Basic counts
        metrics.total_positions = len(positions)
        metrics.long_positions = len([p for p in positions if p.current_quantity > 0])
        metrics.short_positions = len([p for p in positions if p.current_quantity < 0])

        # P&L metrics
        metrics.total_unrealized_pnl = sum(pos.unrealized_pnl for pos in positions)
        metrics.total_realized_pnl = sum(pos.realized_pnl for pos in positions)
        metrics.total_pnl = metrics.total_unrealized_pnl + metrics.total_realized_pnl

        # Exposure metrics
        metrics.total_exposure = sum(pos.get_exposure() for pos in positions)
        metrics.max_exposure = max([pos.get_exposure() for pos in positions], default=0.0)

        # Sector exposure
        for pos in positions:
            exposure = pos.get_exposure()
            if pos.sector:
                metrics.update_sector_exposure(pos.symbol, exposure, self.sector_map)

        if metrics.sector_exposure:
            metrics.max_sector_exposure = max(metrics.sector_exposure.values())

        # Win/loss analysis (from history)
        closed_positions = [h for h in self.position_history if h.exit_time]
        metrics.winning_positions = len([h for h in closed_positions if h.total_pnl > 0])
        metrics.losing_positions = len([h for h in closed_positions if h.total_pnl < 0])

        winning_trades = [h.total_pnl for h in closed_positions if h.total_pnl > 0]
        losing_trades = [h.total_pnl for h in closed_positions if h.total_pnl < 0]

        if winning_trades:
            metrics.avg_win = sum(winning_trades) / len(winning_trades)
        if losing_trades:
            metrics.avg_loss = sum(losing_trades) / len(losing_trades)

        # Calculate derived metrics
        metrics.calculate_win_rate()
        metrics.calculate_profit_factor()

        # Get available margin from broker
        try:
            balance = await self.broker.get_balance()
            metrics.calculate_exposure_ratio(balance.available_balance)
        except:
            pass

        # Concentration metrics
        if metrics.total_exposure > 0:
            position_exposures = [(pos.symbol, pos.get_exposure()) for pos in positions]
            position_exposures.sort(key=lambda x: x[1], reverse=True)

            # Top 10 positions exposure
            top_10 = position_exposures[:10]
            metrics.top_10_exposure = sum(exp for _, exp in top_10)

            # Concentration ratio (largest position)
            if position_exposures:
                metrics.concentration_ratio = position_exposures[0][1] / metrics.total_exposure

        return metrics

    async def update_metrics(self) -> None:
        """Update position metrics"""
        try:
            self.metrics = await self.calculate_metrics()
            self.last_metrics_update = datetime.now()
        except Exception as e:
            self.logger.error(f"Error updating metrics: {str(e)}")

    async def setup_position_alerts(self, position: PositionTracking) -> None:
        """Setup default alerts for position"""
        if not self.alerts_enabled:
            return

        # P&L threshold alerts
        position.alerts.append(PositionAlert(
            alert_type="PNL_THRESHOLD",
            threshold=0.05,  # 5% of position value
            action="ALERT"
        ))

        position.alerts.append(PositionAlert(
            alert_type="LOSS_THRESHOLD",
            threshold=0.02,  # 2% loss
            action="ALERT"
        ))

        # Time limit alerts
        position.alerts.append(PositionAlert(
            alert_type="TIME_LIMIT",
            threshold=240,  # 4 hours
            action="ALERT"
        ))

        # Stop loss alerts
        if position.stop_loss:
            position.alerts.append(PositionAlert(
                alert_type="STOP_LOSS_HIT",
                threshold=0.0,
                action="CLOSE"
            ))

        # Take profit alerts
        if position.take_profit:
            position.alerts.append(PositionAlert(
                alert_type="TAKE_PROFIT_HIT",
                threshold=0.0,
                action="CLOSE"
            ))

    async def check_position_alerts(self) -> List[Dict[str, Any]]:
        """Check all position alerts"""
        triggered_alerts = []

        async with self.position_lock:
            for position in self.positions.values():
                position_alerts = position.check_alerts()
                for alert in position_alerts:
                    triggered_alerts.append({
                        'position_id': position.position_id,
                        'symbol': position.symbol,
                        'alert_type': alert.alert_type,
                        'threshold': alert.threshold,
                        'action': alert.action,
                        'current_pnl': position.total_pnl,
                        'current_exposure': position.get_exposure(),
                        'timestamp': datetime.now()
                    })

                    # Execute action if needed
                    if alert.action == "CLOSE":
                        await self.close_position(position.position_id, position.current_price, "Alert triggered")
                    elif alert.action == "REDUCE":
                        # Implement position reduction logic
                        pass

        return triggered_alerts

    async def load_positions(self) -> None:
        """Load existing positions from broker"""
        try:
            broker_positions = await self.broker.get_positions()

            async with self.position_lock:
                for broker_pos in broker_positions:
                    if broker_pos.quantity != 0:  # Only active positions
                        position = await self.add_position(
                            symbol=broker_pos.symbol,
                            quantity=broker_pos.quantity,
                            price=broker_pos.average_price,
                            product_type=broker_pos.product,
                            exchange=broker_pos.exchange
                        )

                        position.current_price = broker_pos.current_price
                        position.realized_pnl = broker_pos.realized_pnl
                        position.calculate_pnl()

            self.logger.info(f"Loaded {len(self.positions)} positions from broker")

        except Exception as e:
            self.logger.error(f"Error loading positions: {str(e)}")

    async def start_monitoring(self) -> None:
        """Start position monitoring tasks"""
        if self.is_monitoring:
            return

        self.is_monitoring = True

        # Position update task
        self.update_task = asyncio.create_task(self.position_update_loop())

        # Alert monitoring task
        if self.alerts_enabled:
            self.alert_task = asyncio.create_task(self.alert_monitoring_loop())

        # Metrics update task
        self.metrics_task = asyncio.create_task(self.metrics_update_loop())

        self.logger.info("Position monitoring started")

    async def stop_monitoring(self) -> None:
        """Stop position monitoring tasks"""
        self.is_monitoring = False

        if self.update_task and not self.update_task.done():
            self.update_task.cancel()

        if self.alert_task and not self.alert_task.done():
            self.alert_task.cancel()

        if self.metrics_task and not self.metrics_task.done():
            self.metrics_task.cancel()

        self.logger.info("Position monitoring stopped")

    async def position_update_loop(self) -> None:
        """Position update monitoring loop"""
        while self.is_monitoring:
            try:
                await self.update_positions()
                await asyncio.sleep(self.update_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in position update loop: {str(e)}")
                await asyncio.sleep(5)

    async def alert_monitoring_loop(self) -> None:
        """Position alert monitoring loop"""
        while self.is_monitoring:
            try:
                triggered_alerts = await self.check_position_alerts()

                # Trigger global callbacks for alerts
                for alert_data in triggered_alerts:
                    for callback in self.on_position_alert:
                        try:
                            callback(alert_data)
                        except Exception as e:
                            self.logger.error(f"Error in position alert callback: {str(e)}")

                await asyncio.sleep(30)  # Check alerts every 30 seconds
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in alert monitoring loop: {str(e)}")
                await asyncio.sleep(10)

    async def metrics_update_loop(self) -> None:
        """Metrics update monitoring loop"""
        while self.is_monitoring:
            try:
                await self.update_metrics()
                await asyncio.sleep(60)  # Update metrics every minute
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in metrics update loop: {str(e)}")
                await asyncio.sleep(15)

    async def cleanup_history(self) -> None:
        """Clean up old position history"""
        try:
            cutoff_date = datetime.now() - timedelta(days=self.history_retention_days)

            async with self.position_lock:
                old_count = len(self.position_history)
                self.position_history = [
                    history for history in self.position_history
                    if history.exit_time and history.exit_time > cutoff_date
                ]
                new_count = len(self.position_history)

            if old_count != new_count:
                self.logger.info(f"Cleaned up {old_count - new_count} old position history records")

        except Exception as e:
            self.logger.error(f"Error cleaning up history: {str(e)}")

    def get_position_summary(self) -> Dict[str, Any]:
        """Get position summary"""
        return {
            'total_positions': len(self.positions),
            'total_unrealized_pnl': self.metrics.total_unrealized_pnl,
            'total_realized_pnl': self.metrics.total_realized_pnl,
            'total_pnl': self.metrics.total_pnl,
            'total_exposure': self.metrics.total_exposure,
            'win_rate': self.metrics.win_rate,
            'long_positions': self.metrics.long_positions,
            'short_positions': self.metrics.short_positions,
            'sector_exposure': self.metrics.sector_exposure,
            'max_sector_exposure': self.metrics.max_sector_exposure,
            'concentration_ratio': self.metrics.concentration_ratio,
            'last_update': self.last_metrics_update
        }

    def __repr__(self) -> str:
        return f"PositionManager(positions={len(self.positions)}, broker={self.broker.__class__.__name__})"