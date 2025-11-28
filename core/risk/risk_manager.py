"""
Comprehensive risk management system
"""

import asyncio
import numpy as np
import pandas as pd
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum

from ...brokers import (
    BaseBroker, Position, OrderDetails, OrderType, TransactionType, ProductType
)
from ...strategies.base_strategy import StrategySignal, SignalType


class RiskLevel(Enum):
    """Risk assessment levels"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"


class RiskCheckType(Enum):
    """Types of risk checks"""
    POSITION_SIZE = "POSITION_SIZE"
    DAILY_LOSS = "DAILY_LOSS"
    SECTOR_EXPOSURE = "SECTOR_EXPOSURE"
    CORRELATION_RISK = "CORRELATION_RISK"
    VOLATILITY_RISK = "VOLATILITY_RISK"
    LIQUIDITY_RISK = "LIQUIDITY_RISK"
    MARGIN_RISK = "MARGIN_RISK"
    CONCENTRATION_RISK = "CONCENTRATION_RISK"
    CIRCUIT_BREAKER = "CIRCUIT_BREAKER"


@dataclass
class RiskMetrics:
    """Risk metrics and portfolio statistics"""
    total_risk: float = 0.0  # Current portfolio risk (0.0 to 1.0)
    daily_pnl: float = 0.0     # Today's profit/loss
    max_drawdown: float = 0.0  # Current maximum drawdown
    var_95: float = 0.0        # Value at Risk (95% confidence)
    beta_portfolio: float = 1.0  # Portfolio beta
    correlation_matrix: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Position metrics
    total_exposure: float = 0.0
    net_exposure: float = 0.0
    used_margin: float = 0.0
    available_margin: float = 0.0

    # Risk limits
    max_risk_per_trade: float = 0.02
    max_daily_loss: float = 0.05
    max_open_positions: int = 10
    sector_exposure_limit: float = 0.30
    max_overnight_exposure: float = 0.20

    # Sector breakdown
    sector_exposure: Dict[str, float] = field(default_factory=dict)
    max_sector_exposure: float = 0.0

    # Time-based metrics
    risk_level: RiskLevel = RiskLevel.LOW
    last_update: datetime = field(default_factory=datetime.now)

    # Historical risk data
    daily_returns: List[float] = field(default_factory=list)
    rolling_volatility: float = 0.0
    rolling_var: float = 0.0

    def calculate_portfolio_beta(self, benchmark_returns: List[float]) -> None:
        """Calculate portfolio beta relative to benchmark"""
        if len(self.daily_returns) < 2 or len(benchmark_returns) < 2:
            return

        # Convert to numpy arrays
        portfolio_returns = np.array(self.daily_returns[-min(len(self.daily_returns), len(benchmark_returns)):])
        benchmark_returns_array = np.array(benchmark_returns[-len(portfolio_returns):])

        if len(portfolio_returns) != len(benchmark_returns_array):
            return

        # Calculate covariance and variance
        if len(portfolio_returns) > 1:
            covariance_matrix = np.cov(portfolio_returns, benchmark_returns_array)
            portfolio_variance = np.var(portfolio_returns)
            benchmark_variance = np.var(benchmark_returns_array)

            if benchmark_variance != 0:
                self.beta_portfolio = covariance_matrix[0, 1] / benchmark_variance

    def calculate_var_95(self) -> None:
        """Calculate 95% Value at Risk"""
        if len(self.daily_returns) < 30:
            return

        # Sort returns in ascending order
        sorted_returns = np.sort(self.daily_returns[-252:])  # Last year of data

        # 5% VaR (95% confidence)
        var_index = int(len(sorted_returns) * 0.05)
        self.var_95 = abs(sorted_returns[var_index])

    def update_correlation_matrix(self, positions: List[Position], market_data: Dict[str, Any]) -> None:
        """Update correlation matrix between positions"""
        try:
            if len(positions) < 2:
                return

            # Get daily returns for each position symbol
            returns_data = {}
            for position in positions:
                symbol = position.symbol
                if symbol in market_data and hasattr(market_data[symbol], 'returns'):
                    returns_data[symbol] = market_data[symbol]['returns'][-60:]  # Last 60 days

            # Build correlation matrix
            symbols = list(returns_data.keys())
            correlation_matrix = {}

            for i, symbol1 in enumerate(symbols):
                correlation_matrix[symbol1] = {}
                returns1 = np.array(returns_data[symbol1])

                for j, symbol2 in enumerate(symbols):
                    if i == j:
                        correlation_matrix[symbol1][symbol2] = 1.0
                    else:
                        returns2 = np.array(returns_data[symbol2])
                        if len(returns1) == len(returns2) and len(returns1) > 1:
                            correlation = np.corrcoef(returns1, returns2)[0, 1]
                            correlation_matrix[symbol1][symbol2] = float(correlation) if not np.isnan(correlation) else 0.0
                        else:
                            correlation_matrix[symbol1][symbol2] = 0.0

            self.correlation_matrix = correlation_matrix

        except Exception as e:
            logging.getLogger(__name__).error(f"Error updating correlation matrix: {str(e)}")

    def assess_risk_level(self) -> RiskLevel:
        """Assess overall risk level"""
        risk_score = 0.0

        # Daily loss risk
        daily_loss_pct = abs(self.daily_pnl) / self.max_daily_loss if self.max_daily_loss > 0 else 0
        risk_score += min(daily_loss_pct * 2, 1.0)

        # Position size risk
        position_risk = self.total_exposure / self.available_margin if self.available_margin > 0 else 0
        risk_score += min(position_risk, 0.5)

        # Sector concentration risk
        if self.max_sector_exposure > 0:
            sector_risk = self.max_sector_exposure / self.sector_exposure_limit
            risk_score += min(sector_risk * 0.3, 0.3)

        # Volatility risk
        if self.rolling_volatility > 0:
            vol_risk = min(self.rolling_volatility / 0.03, 1.0)  # 3% as high volatility threshold
            risk_score += vol_risk * 0.2

        # Determine risk level
        if risk_score >= 0.8:
            return RiskLevel.EMERGENCY
        elif risk_score >= 0.6:
            return RiskLevel.CRITICAL
        elif risk_score >= 0.4:
            return RiskLevel.HIGH
        elif risk_score >= 0.2:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW

    def get_risk_summary(self) -> Dict[str, Any]:
        """Get comprehensive risk summary"""
        return {
            'risk_level': self.risk_level.value,
            'total_risk_score': self.total_risk,
            'daily_pnl': self.daily_pnl,
            'daily_loss_pct': abs(self.daily_pnl) / self.max_daily_loss if self.max_daily_loss > 0 else 0,
            'max_drawdown': self.max_drawdown,
            'var_95': self.var_95,
            'beta_portfolio': self.beta_portfolio,
            'total_exposure': self.total_exposure,
            'net_exposure': self.net_exposure,
            'used_margin': self.used_margin,
            'available_margin': self.available_margin,
            'margin_utilization': (self.used_margin / (self.used_margin + self.available_margin)) if (self.used_margin + self.available_margin) > 0 else 0,
            'sector_exposure': self.sector_exposure,
            'max_sector_exposure': self.max_sector_exposure,
            'sector_limit_utilization': (self.max_sector_exposure / self.sector_exposure_limit) if self.sector_exposure_limit > 0 else 0,
            'correlation_risk': self._calculate_correlation_risk(),
            'position_count': len([s for s in self.sector_exposure.keys()]),
            'rolling_volatility': self.rolling_volatility,
            'last_update': self.last_update.isoformat()
        }

    def _calculate_correlation_risk(self) -> float:
        """Calculate average correlation risk"""
        if not self.correlation_matrix:
            return 0.0

        correlations = []
        for symbol1, correlations_dict in self.correlation_matrix.items():
            for symbol2, correlation in correlations_dict.items():
                if symbol1 != symbol2 and not np.isnan(correlation):
                    correlations.append(abs(correlation))

        return np.mean(correlations) if correlations else 0.0


@dataclass
class RiskRule:
    """Individual risk rule"""
    rule_id: str
    name: str
    description: str
    check_type: RiskCheckType
    enabled: bool = True

    # Risk parameters
    threshold: float = 0.0
    max_value: float = 0.0
    lookback_period: int = 1

    # Risk control
    action: str = "REJECT"  # REJECT, REDUCE, WARN, HALT
    reduction_factor: float = 0.5

    # Rule performance
    triggered_count: int = 0
    last_triggered: Optional[datetime] = None

    def should_trigger(self, metrics: RiskMetrics, context: Dict[str, Any]) -> bool:
        """Check if rule should be triggered"""
        if not self.enabled:
            return False

        try:
            if self.check_type == RiskCheckType.DAILY_LOSS:
                current_loss = abs(metrics.daily_pnl)
                max_loss = metrics.max_daily_loss
                triggered = current_loss >= (max_loss * self.threshold)

            elif self.check_type == RiskCheckType.POSITION_SIZE:
                position_size = context.get('position_size', 0)
                max_position = context.get('max_position', 1)
                triggered = position_size >= (max_position * self.threshold)

            elif self.check_type == RiskCheckType.SECTOR_EXPOSURE:
                sector = context.get('sector', '')
                exposure = metrics.sector_exposure.get(sector, 0)
                limit = metrics.sector_exposure_limit
                triggered = exposure >= (limit * self.threshold)

            elif self.check_type == RiskCheckType.CORRELATION_RISK:
                avg_correlation = metrics._calculate_correlation_risk()
                triggered = avg_correlation >= self.threshold

            elif self.check_type == RiskCheckType.VOLATILITY_RISK:
                volatility = metrics.rolling_volatility
                triggered = volatility >= self.threshold

            elif self.check_type == RiskCheckType.MARGIN_RISK:
                margin_usage = (metrics.used_margin / (metrics.used_margin + metrics.available_margin)) if (metrics.used_margin + metrics.available_margin) > 0 else 0
                triggered = margin_usage >= self.threshold

            elif self.check_type == RiskCheckType.CONCENTRATION_RISK:
                largest_position = max(metrics.sector_exposure.values()) if metrics.sector_exposure else 0
                total_exposure = metrics.total_exposure
                concentration = (largest_position / total_exposure) if total_exposure > 0 else 0
                triggered = concentration >= self.threshold

            else:
                return False

            if triggered:
                self.triggered_count += 1
                self.last_triggered = datetime.now()

            return triggered

        except Exception as e:
            logging.getLogger(__name__).error(f"Error in risk rule {self.rule_id}: {str(e)}")
            return False


class RiskManager:
    """
    Comprehensive risk management system

    Features:
    - Real-time risk monitoring and assessment
    - Position size and concentration limits
    - Daily loss and drawdown controls
    - Sector exposure management
    - Correlation risk analysis
    - Volatility-based risk adjustment
    - Margin and liquidity monitoring
    - Circuit breaker detection
    - Custom risk rules engine
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)

        # Risk limits from config
        self.max_risk_per_trade = self.config.get('max_risk_per_trade', 0.02)
        self.max_daily_loss = self.config.get('max_daily_loss', 0.05)
        self.max_open_positions = self.config.get('max_open_positions', 10)
        self.sector_exposure_limit = self.config.get('sector_exposure_limit', 0.30)
        self.max_overnight_exposure = self.config.get('max_overnight_exposure', 0.20)

        # Risk rules
        self.risk_rules = self._initialize_risk_rules()

        # Risk metrics
        self.metrics = RiskMetrics(
            max_risk_per_trade=self.max_risk_per_trade,
            max_daily_loss=self.max_daily_loss,
            max_open_positions=self.max_open_positions,
            sector_exposure_limit=self.sector_exposure_limit,
            max_overnight_exposure=self.max_overnight_exposure
        )

        # State management
        self.is_enabled = True
        self.emergency_stop_triggered = False
        self.risk_alerts = []
        self.position_risk_cache = {}
        self.last_risk_update = datetime.now()

        # Background monitoring
        self.monitoring_task: Optional[asyncio.Task] = None
        self.is_monitoring = False

        # Risk history
        self.risk_history = []
        self.daily_risk_snapshots = []
        self.max_risk_history_length = 1000

        # Event callbacks
        self.on_risk_alert: List[callable] = []
        self.on_emergency_stop: List[callable] = []

        # Sector mapping (simplified)
        self.sector_mapping = {
            'RELIANCE': 'ENERGY',
            'TCS': 'IT',
            'HDFC': 'FINANCIAL',
            'INFY': 'IT',
            'HINDUNILVR': 'CONSUMER_GOODS',
            'SBIN': 'FINANCIAL',
            'BAJFINANCE': 'FINANCIAL',
            'NIFTY 50': 'INDEX',
            'BANKNIFTY': 'INDEX',
            'FINNIFTY': 'FINANCIAL'
        }

    async def initialize(self, broker: BaseBroker) -> bool:
        """Initialize risk manager with broker connection"""
        try:
            self.logger.info("Initializing Risk Manager...")
            self.broker = broker

            # Load historical risk data
            await self._load_historical_risk_data()

            # Start monitoring
            await self._start_monitoring()

            self.logger.info("Risk Manager initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize Risk Manager: {str(e)}")
            return False

    async def validate_signal(self, signal: StrategySignal) -> bool:
        """Validate trading signal against risk rules"""
        if not self.is_enabled:
            return True

        try:
            # Create context for validation
            context = {
                'symbol': signal.symbol,
                'signal_type': signal.signal_type,
                'position_size': signal.quantity,
                'strategy_id': signal.strategy_id,
                'price': signal.price,
                'stop_loss': signal.stop_loss,
                'sector': self.sector_mapping.get(signal.symbol, 'OTHER')
            }

            # Check against all risk rules
            for rule in self.risk_rules:
                if rule.should_trigger(self.metrics, context):
                    await self._handle_rule_violation(rule, signal, context)
                    if rule.action == "REJECT":
                        self.logger.warning(f"Signal rejected by risk rule {rule.rule_id}: {rule.name}")
                        return False
                    elif rule.action == "HALT":
                        self.logger.critical(f"Risk rule {rule.rule_id} triggered emergency halt")
                        await self._trigger_emergency_stop("Risk rule violation")
                        return False

            # Additional custom validations
            if not await self._validate_custom_rules(signal, context):
                return False

            return True

        except Exception as e:
            self.logger.error(f"Error validating signal: {str(e)}")
            return False

    async def assess_portfolio_risk(self, positions: List[Position], market_data: Dict[str, Any]) -> RiskMetrics:
        """Assess current portfolio risk"""
        try:
            # Update basic metrics
            self.metrics.total_exposure = sum(abs(pos.quantity * pos.current_price) for pos in positions)
            self.metrics.net_exposure = sum(pos.quantity * pos.current_price for pos in positions)
            self.metrics.daily_pnl = sum(pos.realized_pnl + pos.unrealized_pnl for pos in positions)

            # Update sector exposure
            self.metrics.sector_exposure.clear()
            for pos in positions:
                sector = self.sector_mapping.get(pos.symbol, 'OTHER')
                exposure = abs(pos.quantity * pos.current_price)
                self.metrics.sector_exposure[sector] = self.metrics.sector_exposure.get(sector, 0) + exposure

            self.metrics.max_sector_exposure = max(self.metrics.sector_exposure.values()) if self.metrics.sector_exposure else 0

            # Get balance information
            try:
                balance = await self.broker.get_balance()
                self.metrics.used_margin = balance.used_margin
                self.metrics.available_margin = balance.available_balance
            except:
                pass  # Use cached values if broker unavailable

            # Update correlation matrix and advanced metrics
            self.metrics.update_correlation_matrix(positions, market_data)

            # Calculate advanced risk metrics
            self.metrics.calculate_portfolio_beta([0.01] * 252)  # Assume 1% daily returns for simplicity
            self.metrics.calculate_var_95()

            # Update rolling volatility (simplified)
            if len(self.metrics.daily_returns) > 20:
                returns_array = np.array(self.metrics.daily_returns[-20:])
                self.metrics.rolling_volatility = np.std(returns_array) * np.sqrt(252)
                self.metrics.rolling_var = np.var(returns_array)

            # Assess risk level
            self.metrics.risk_level = self.metrics.assess_risk_level()
            self.metrics.last_update = datetime.now()

            # Store risk snapshot
            await self._store_risk_snapshot()

            return self.metrics

        except Exception as e:
            self.logger.error(f"Error assessing portfolio risk: {str(e)}")
            return self.metrics

    async def check_circuit_breaker(self, market_data: Dict[str, Any]) -> bool:
        """Check for circuit breaker conditions"""
        try:
            # Check for extreme market moves
            for symbol, data in market_data.items():
                if hasattr(data, 'change_percent'):
                    change_pct = abs(data.change_percent)

                    if change_pct >= 0.10:  # 10% move
                        self.logger.critical(f"Circuit breaker triggered for {symbol}: {change_pct:.2%} move")
                        await self._trigger_emergency_stop(f"Circuit breaker - {symbol} moved {change_pct:.2%}")
                        return True

                    elif change_pct >= 0.05:  # 5% move - high volatility alert
                        self.logger.warning(f"High volatility alert for {symbol}: {change_pct:.2%} move")
                        await self._send_risk_alert("HIGH_VOLATILITY", f"{symbol} moved {change_pct:.2%}")

            # Check for VIX levels (if available)
            if hasattr(market_data, 'vix') and market_data.get('vix'):
                vix = market_data['vix']
                if vix >= 30:  # High VIX level
                    self.logger.warning(f"High VIX alert: {vix}")
                    await self._send_risk_alert("HIGH_VIX", f"VIX at {vix}")

            return False

        except Exception as e:
            self.logger.error(f"Error checking circuit breaker: {str(e)}")
            return False

    def _initialize_risk_rules(self) -> List[RiskRule]:
        """Initialize default risk rules"""
        return [
            RiskRule(
                rule_id="daily_loss_limit",
                name="Daily Loss Limit",
                description="Stop trading if daily loss exceeds limit",
                check_type=RiskCheckType.DAILY_LOSS,
                threshold=1.0,  # Trigger at 100% of daily loss limit
                action="HALT"
            ),
            RiskRule(
                rule_id="max_positions",
                name="Maximum Open Positions",
                description="Limit maximum number of open positions",
                check_type=RiskCheckType.POSITION_SIZE,
                threshold=1.0,  # Trigger at 100% of limit
                action="REJECT"
            ),
            RiskRule(
                rule_id="sector_exposure",
                name="Sector Exposure Limit",
                description="Limit exposure to any single sector",
                check_type=RiskCheckType.SECTOR_EXPOSURE,
                threshold=1.0,  # Trigger at 100% of sector limit
                action="REJECT"
            ),
            RiskRule(
                rule_id="correlation_risk",
                name="High Correlation Risk",
                description="Alert on high correlation between positions",
                check_type=RiskCheckType.CORRELATION_RISK,
                threshold=0.7,  # 70% average correlation
                action="WARN"
            ),
            RiskRule(
                rule_id="volatility_spike",
                name="Volatility Spike",
                description="Alert on extreme volatility",
                check_type=RiskCheckType.VOLATILITY_RISK,
                threshold=0.05,  # 5% daily volatility
                action="WARN"
            ),
            RiskRule(
                rule_id="margin_utilization",
                name="Margin Utilization",
                description="Alert on high margin utilization",
                check_type=RiskCheckType.MARGIN_RISK,
                threshold=0.9,  # 90% margin utilization
                action="WARN"
            ),
            RiskRule(
                rule_id="concentration_risk",
                name="Position Concentration",
                description="Alert on concentrated positions",
                check_type=RiskCheckType.CONCENTRATION_RISK,
                threshold=0.4,  # 40% in single position/sector
                action="REDUCE"
            )
        ]

    async def _validate_custom_rules(self, signal: StrategySignal, context: Dict[str, Any]) -> bool:
        """Validate against custom risk rules"""
        # Add custom validation logic here
        return True

    async def _handle_rule_violation(self, rule: RiskRule, signal: StrategySignal, context: Dict[str, Any]) -> None:
        """Handle risk rule violations"""
        violation = {
            'rule_id': rule.rule_id,
            'rule_name': rule.name,
            'timestamp': datetime.now(),
            'signal': signal.to_dict(),
            'context': context,
            'action': rule.action,
            'trigger_count': rule.triggered_count
        }

        self.risk_alerts.append(violation)

        # Send alert
        await self._send_risk_alert(rule.rule_id, f"Risk rule '{rule.name}' triggered: {rule.description}")

        # Trigger callbacks
        for callback in self.on_risk_alert:
            try:
                await callback(rule, violation)
            except Exception as e:
                self.logger.error(f"Error in risk alert callback: {str(e)}")

    async def _trigger_emergency_stop(self, reason: str) -> None:
        """Trigger emergency stop"""
        self.emergency_stop_triggered = True
        self.is_enabled = False

        emergency_stop = {
            'timestamp': datetime.now(),
            'reason': reason,
            'final_metrics': self.metrics.get_risk_summary()
        }

        self.logger.critical(f"EMERGENCY STOP TRIGGERED: {reason}")

        # Trigger callbacks
        for callback in self.on_emergency_stop:
            try:
                await callback(emergency_stop)
            except Exception as e:
                self.logger.error(f"Error in emergency stop callback: {str(e)}")

    async def _send_risk_alert(self, alert_type: str, message: str) -> None:
        """Send risk alert"""
        alert = {
            'type': alert_type,
            'message': message,
            'timestamp': datetime.now(),
            'risk_level': self.metrics.risk_level.value,
            'metrics': self.metrics.get_risk_summary()
        }

        # Log alert
        if self.metrics.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL, RiskLevel.EMERGENCY]:
            self.logger.warning(f"RISK ALERT [{alert_type}]: {message}")
        else:
            self.logger.info(f"RISK ALERT [{alert_type}]: {message}")

    async def _store_risk_snapshot(self) -> None:
        """Store current risk metrics snapshot"""
        snapshot = {
            'timestamp': self.metrics.last_update,
            'risk_level': self.metrics.risk_level.value,
            'metrics': self.metrics.get_risk_summary()
        }

        self.daily_risk_snapshots.append(snapshot)

        # Keep only last 1000 snapshots
        if len(self.daily_risk_snapshots) > self.max_risk_history_length:
            self.daily_risk_snapshots = self.daily_risk_snapshots[-self.max_risk_history_length:]

    async def _load_historical_risk_data(self) -> None:
        """Load historical risk data"""
        # This would load from database or file
        # For now, initialize with empty data
        self.risk_history = []
        self.daily_risk_snapshots = []

    async def _start_monitoring(self) -> None:
        """Start background risk monitoring"""
        if self.is_monitoring:
            return

        self.is_monitoring = True
        self.monitoring_task = asyncio.create_task(self._monitoring_loop())

    async def _monitoring_loop(self) -> None:
        """Background risk monitoring loop"""
        while self.is_monitoring:
            try:
                # Update risk metrics
                positions = await self.broker.get_positions()
                market_data = {}  # Would get from market data manager
                await self.assess_portfolio_risk(positions, market_data)

                # Check circuit breakers
                await self.check_circuit_breaker(market_data)

                # Cleanup old data
                await self._cleanup_old_data()

                # Wait before next check
                await asyncio.sleep(30)  # Check every 30 seconds

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in risk monitoring loop: {str(e)}")
                await asyncio.sleep(10)

    async def _cleanup_old_data(self) -> None:
        """Clean up old risk data"""
        try:
            # Remove snapshots older than 30 days
            cutoff_date = datetime.now() - timedelta(days=30)
            self.daily_risk_snapshots = [
                snapshot for snapshot in self.daily_risk_snapshots
                if snapshot['timestamp'] > cutoff_date
            ]

            # Keep only last 100 risk alerts
            if len(self.risk_alerts) > 100:
                self.risk_alerts = self.risk_alerts[-100:]

        except Exception as e:
            self.logger.error(f"Error cleaning up old data: {str(e)}")

    def get_risk_status(self) -> Dict[str, Any]:
        """Get comprehensive risk status"""
        return {
            'enabled': self.is_enabled,
            'emergency_stop': self.emergency_stop_triggered,
            'risk_level': self.metrics.risk_level.value,
            'total_risk_score': self.metrics.total_risk,
            'active_rules': len([r for r in self.risk_rules if r.enabled]),
            'triggered_rules': len([r for r in self.risk_rules if r.triggered_count > 0]),
            'risk_alerts_count': len(self.risk_alerts),
            'last_update': self.metrics.last_update.isoformat(),
            'metrics': self.metrics.get_risk_summary()
        }

    def add_risk_rule(self, rule: RiskRule) -> None:
        """Add custom risk rule"""
        self.risk_rules.append(rule)

    def remove_risk_rule(self, rule_id: str) -> bool:
        """Remove risk rule by ID"""
        for i, rule in enumerate(self.risk_rules):
            if rule.rule_id == rule_id:
                del self.risk_rules[i]
                return True
        return False

    def enable_rule(self, rule_id: str) -> bool:
        """Enable a risk rule"""
        for rule in self.risk_rules:
            if rule.rule_id == rule_id:
                rule.enabled = True
                return True
        return False

    def disable_rule(self, rule_id: str) -> bool:
        """Disable a risk rule"""
        for rule in self.risk_rules:
            if rule.rule_id == rule_id:
                rule.enabled = False
                return True
        return False

    def add_risk_alert_callback(self, callback: callable) -> None:
        """Add callback for risk alerts"""
        self.on_risk_alert.append(callback)

    def add_emergency_stop_callback(self, callback: callable) -> None:
        """Add callback for emergency stop"""
        self.on_emergency_stop.append(callback)

    def reset_emergency_stop(self) -> None:
        """Reset emergency stop condition"""
        self.emergency_stop_triggered = False
        self.is_enabled = True
        self.logger.info("Emergency stop condition reset")

    def __repr__(self) -> str:
        return f"RiskManager(enabled={self.is_enabled}, risk_level={self.metrics.risk_level.value})"