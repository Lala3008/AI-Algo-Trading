"""
EMA Crossover Strategy for Indian Markets

This strategy identifies potential buy and sell signals based on the crossover
of two Exponential Moving Averages (EMAs). It's one of the most widely
used technical indicators for trend following in Indian equity markets.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import logging

from ..base_strategy import (
    BaseStrategy, StrategySignal, SignalType, SignalStrength, SignalTimeframe
)
from ...data.technical_indicators import TechnicalIndicators


class EMACrossStrategy(BaseStrategy):
    """
    EMA Crossover Technical Analysis Strategy

    Generates trading signals when:
    - Fast EMA crosses above Slow EMA (Buy signal)
    - Fast EMA crosses below Slow EMA (Sell signal)
    - Additional confirmation from volume and RSI

    Configuration:
    - fast_period: Fast EMA period (default 9)
    - slow_period: Slow EMA period (default 21)
    - rsi_period: RSI period for confirmation (default 14)
    - volume_confirmation: Require volume spike confirmation (default True)
    - rsi_filter: Use RSI filter for overbought/oversold (default True)
    - rsi_oversold: RSI oversold level (default 30)
    - rsi_overbought: RSI overbought level (default 70)
    - min_volume_increase: Minimum volume increase percentage (default 1.5)
    - lookback_bars: Number of bars to look back for crossovers (default 3)
    """

    def __init__(self, strategy_id: str = "ema_cross", config: Optional[Dict[str, Any]] = None):
        super().__init__(strategy_id, config)

        # Strategy parameters
        self.fast_period = self.config.get('fast_period', 9)
        self.slow_period = self.config.get('slow_period', 21)
        self.rsi_period = self.config.get('rsi_period', 14)
        self.volume_confirmation = self.config.get('volume_confirmation', True)
        self.rsi_filter = self.config.get('rsi_filter', True)
        self.rsi_oversold = self.config.get('rsi_oversold', 30)
        self.rsi_overbought = self.config.get('rsi_overbought', 70)
        self.min_volume_increase = self.config.get('min_volume_increase', 1.5)
        self.lookback_bars = self.config.get('lookback_bars', 3)

        # Technical indicators instance
        self.indicators = TechnicalIndicators()

        # State tracking
        self.last_fast_ema = None
        self.last_slow_ema = None
        self.last_crossover = None  # Track last crossover direction
        self.avg_volume_window = 20  # For volume comparison

        # Strategy metadata
        self.name = "EMA Crossover"
        self.description = "Generate signals based on EMA crossovers with volume and RSI confirmation"
        self.version = "1.0"
        self.author = "AI Trading System"
        self.required_timeframes = [
            SignalTimeframe.ONE_MINUTE,
            SignalTimeframe.FIVE_MINUTE,
            SignalTimeframe.FIFTEEN_MINUTE
        ]
        self.required_indicators = [
            "EMA", "RSI", "Volume"
        ]

        # Risk parameters
        self.stop_loss_atr_multiplier = self.config.get('stop_loss_atr_multiplier', 2.0)
        self.take_profit_atr_multiplier = self.config.get('take_profit_atr_multiplier', 3.0)
        self.max_holding_period = self.config.get('max_holding_period', 240)  # 4 hours
        self.position_size_risk = self.config.get('position_size_risk', self.risk_per_trade)

    async def initialize(self, broker) -> bool:
        """Initialize EMA crossover strategy"""
        try:
            self.logger.info(f"Initializing {self.name} strategy...")

            # Validate parameters
            if self.fast_period >= self.slow_period:
                self.logger.error("Fast EMA period must be less than slow EMA period")
                return False

            if self.fast_period < 1 or self.slow_period < 1:
                self.logger.error("EMA periods must be positive integers")
                return False

            if self.rsi_period < 1:
                self.logger.error("RSI period must be positive integer")
                return False

            # Initialize data structures
            self.market_data_cache = {}
            self.indicator_cache = {}

            self.logger.info(f"{self.name} strategy initialized successfully")
            self.logger.info(f"Parameters: Fast EMA={self.fast_period}, Slow EMA={self.slow_period}")
            self.logger.info(f"RSI Filter: {self.rsi_filter}, RSI Oversold={self.rsi_oversold}, Overbought={self.rsi_overbought}")
            self.logger.info(f"Volume Confirmation: {self.volume_confirmation}, Min Volume Increase: {self.min_volume_increase}x")

            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize {self.name} strategy: {str(e)}")
            return False

    async def generate_signals(self, market_data: Dict[str, Any]) -> List[StrategySignal]:
        """Generate EMA crossover signals from market data"""
        if not self.enabled:
            return []

        signals = []

        try:
            for symbol, data in market_data.items():
                symbol_signals = await self._generate_symbol_signals(symbol, data)
                signals.extend(symbol_signals)

            self.logger.debug(f"{self.name} generated {len(signals)} signals")
            return signals

        except Exception as e:
            self.logger.error(f"Error generating signals in {self.name}: {str(e)}")
            return []

    async def _generate_symbol_signals(self, symbol: str, market_data: Any) -> List[StrategySignal]:
        """Generate signals for a single symbol"""
        signals = []

        try:
            # Convert market data to DataFrame format
            df = self._convert_market_data_to_dataframe(market_data, symbol)

            if df is None or len(df) < max(self.fast_period, self.slow_period, self.rsi_period):
                self.logger.debug(f"Insufficient data for {symbol}")
                return signals

            # Calculate indicators
            await self._calculate_indicators(symbol, df)

            # Get latest values
            latest_data = self.indicator_cache[symbol]
            if not latest_data:
                return signals

            # Detect EMA crossover
            crossover_signal = self._detect_ema_crossover(symbol, latest_data)
            if crossover_signal:
                signals.append(crossover_signal)

            # Check for exit signals
            exit_signals = self._check_exit_conditions(symbol, latest_data)
            signals.extend(exit_signals)

            return signals

        except Exception as e:
            self.logger.error(f"Error generating signals for {symbol}: {str(e)}")
            return signals

    async def _calculate_indicators(self, symbol: str, df: pd.DataFrame) -> None:
        """Calculate required indicators for symbol"""
        try:
            # Calculate EMAs
            fast_ema_result = self.indicators.ema(df['close'], self.fast_period)
            slow_ema_result = self.indicators.ema(df['close'], self.slow_period)

            # Calculate RSI if enabled
            rsi_result = None
            if self.rsi_filter:
                rsi_result = self.indicators.rsi(df['close'], self.rsi_period)

            # Calculate volume metrics
            avg_volume = None
            current_volume = None
            volume_increase = None
            if self.volume_confirmation and 'volume' in df.columns:
                current_volume = df['volume'].iloc[-1]
                avg_volume = df['volume'].rolling(window=self.avg_volume_window).mean().iloc[-1]
                if avg_volume > 0:
                    volume_increase = current_volume / avg_volume

            # Store in cache
            self.indicator_cache[symbol] = {
                'fast_ema': fast_ema_result.get_latest_value(),
                'slow_ema': slow_ema_result.get_latest_value(),
                'rsi': rsi_result.get_latest_value() if rsi_result else None,
                'current_price': df['close'].iloc[-1],
                'current_volume': current_volume,
                'avg_volume': avg_volume,
                'volume_increase': volume_increase,
                'df': df
            }

        except Exception as e:
            self.logger.error(f"Error calculating indicators for {symbol}: {str(e)}")

    def _detect_ema_crossover(self, symbol: str, data: Dict[str, Any]) -> Optional[StrategySignal]:
        """Detect EMA crossover and generate signal"""
        try:
            fast_ema = data['fast_ema']
            slow_ema = data['slow_ema']
            current_price = data['current_price']

            if fast_ema is None or slow_ema is None or current_price is None:
                return None

            # Get previous values
            symbol_key = f"{symbol}_previous"
            previous_data = self.market_data_cache.get(symbol_key, {})

            prev_fast_ema = previous_data.get('fast_ema')
            prev_slow_ema = previous_data.get('slow_ema')

            # Update cache with current values
            self.market_data_cache[symbol_key] = {
                'fast_ema': fast_ema,
                'slow_ema': slow_ema,
                'rsi': data['rsi'],
                'current_price': current_price,
                'volume_increase': data['volume_increase']
            }

            # Detect crossover
            if prev_fast_ema is not None and prev_slow_ema is not None:
                # Previous relationship
                prev_bullish = prev_fast_ema > prev_slow_ema
                current_bullish = fast_ema > slow_ema

                # Bullish crossover (fast crosses above slow)
                if not prev_bullish and current_bullish:
                    return self._create_crossover_signal(
                        symbol, SignalType.BUY, current_price, data,
                        f"Fast EMA ({self.fast_period}) crossed above Slow EMA ({self.slow_period})"
                    )

                # Bearish crossover (fast crosses below slow)
                elif prev_bullish and not current_bullish:
                    return self._create_crossover_signal(
                        symbol, SignalType.SELL, current_price, data,
                        f"Fast EMA ({self.fast_period}) crossed below Slow EMA ({self.slow_period})"
                    )

            return None

        except Exception as e:
            self.logger.error(f"Error detecting EMA crossover for {symbol}: {str(e)}")
            return None

    def _check_exit_conditions(self, symbol: str, data: Dict[str, Any]) -> List[StrategySignal]:
        """Check for exit conditions on existing positions"""
        exit_signals = []

        try:
            # Check for EMA cross in opposite direction (early exit)
            fast_ema = data['fast_ema']
            slow_ema = data['slow_ema']
            current_price = data['current_price']

            if fast_ema is None or slow_ema is None or current_price is None:
                return exit_signals

            # Simple early exit logic
            fast_below_slow = fast_ema < slow_ema
            close_below_fast = current_price < fast_ema

            # Exit long position if price crosses below fast EMA
            if close_below_fast and not fast_below_slow:
                exit_signal = StrategySignal(
                    symbol=symbol,
                    signal_type=SignalType.CLOSE,
                    strength=SignalStrength.WEAK,
                    confidence=0.5,
                    timeframe=SignalTimeframe.ONE_MINUTE,
                    price=current_price,
                    quantity=0,  # Will be calculated by risk manager
                    reasoning="Price crossed below Fast EMA - early exit signal",
                    indicators_used=["EMA_Cross"],
                    strategy_id=self.strategy_id
                )
                exit_signals.append(exit_signal)

            # Additional exit conditions could be added here
            # - Take profit if price moves significantly above EMAs
            # - Stop loss if price moves significantly below EMAs

            return exit_signals

        except Exception as e:
            self.logger.error(f"Error checking exit conditions for {symbol}: {str(e)}")
            return []

    def _create_crossover_signal(self, symbol: str, signal_type: SignalType, price: float,
                                  data: Dict[str, Any], reasoning: str) -> StrategySignal:
        """Create EMA crossover signal with validation"""
        try:
            # Validate signal conditions
            if not self._validate_signal_conditions(symbol, data, signal_type):
                return None

            # Calculate signal strength
            strength = self._calculate_signal_strength(data, signal_type)

            # Calculate confidence
            confidence = self._calculate_confidence(data, signal_type)

            # Calculate stop loss and take profit
            stop_loss = self._calculate_stop_loss(price, data)
            take_profit = self._calculate_take_profit(price, data)

            signal = StrategySignal(
                symbol=symbol,
                signal_type=signal_type,
                strength=strength,
                confidence=confidence,
                timeframe=SignalTimeframe.ONE_MINUTE,
                price=price,
                quantity=0,  # Will be calculated by risk manager
                stop_loss=stop_loss,
                take_profit=take_profit,
                reasoning=reasoning,
                indicators_used=["EMA_Fast", "EMA_Slow", "Volume", "RSI"],
                strategy_id=self.strategy_id,
                expected_return=abs(take_profit - price) / price if take_profit else None,
                holding_period=self.max_holding_period
            )

            return signal

        except Exception as e:
            self.logger.error(f"Error creating crossover signal for {symbol}: {str(e)}")
            return None

    def _validate_signal_conditions(self, symbol: str, data: Dict[str, Any], signal_type: SignalType) -> bool:
        """Validate signal conditions before generating"""
        try:
            # RSI filter validation
            if self.rsi_filter and data['rsi'] is not None:
                rsi = data['rsi']

                if signal_type == SignalType.BUY:
                    # For buy signals, avoid extremely overbought conditions
                    if rsi > self.rsi_overbought:
                        self.logger.debug(f"RSI filter: {symbol} RSI={rsi} is overbought")
                        return False
                elif signal_type == SignalType.SELL:
                    # For sell signals, avoid extremely oversold conditions
                    if rsi < self.rsi_oversold:
                        self.logger.debug(f"RSI filter: {symbol} RSI={rsi} is oversold")
                        return False

            # Volume confirmation validation
            if self.volume_confirmation and data['volume_increase'] is not None:
                volume_increase = data['volume_increase']

                if volume_increase < self.min_volume_increase:
                    self.logger.debug(f"Volume filter: {symbol} volume increase={volume_increase}x below threshold {self.min_volume_increase}x")
                    return False

            # Price validation
            if data['current_price'] <= 0:
                self.logger.warning(f"Price validation: {symbol} price={data['current_price']} is invalid")
                return False

            return True

        except Exception as e:
            self.logger.error(f"Error validating signal conditions for {symbol}: {str(e)}")
            return False

    def _calculate_signal_strength(self, data: Dict[str, Any], signal_type: SignalType) -> SignalStrength:
        """Calculate signal strength based on indicator alignment"""
        try:
            strength_score = 0

            # EMA separation strength
            if data['fast_ema'] and data['slow_ema']:
                ema_separation = abs(data['fast_ema'] - data['slow_ema'])
                ema_avg = (data['fast_ema'] + data['slow_ema']) / 2
                if ema_avg > 0:
                    ema_strength = (ema_separation / ema_avg) * 100
                    strength_score += min(ema_strength, 20)  # Cap at 20 points

            # RSI strength
            if self.rsi_filter and data['rsi'] is not None:
                rsi = data['rsi']
                if signal_type == SignalType.BUY:
                    if rsi < 30:
                        strength_score += 15  # Strongly oversold
                    elif rsi < 40:
                        strength_score += 10  # Moderately oversold
                    elif rsi > 70:
                        strength_score -= 10  # Overbought (negative for buy)
                elif signal_type == SignalType.SELL:
                    if rsi > 70:
                        strength_score += 15  # Strongly overbought
                    elif rsi > 60:
                        strength_score += 10  # Moderately overbought
                    elif rsi < 30:
                        strength_score -= 10  # Oversold (negative for sell)

            # Volume strength
            if self.volume_confirmation and data['volume_increase'] is not None:
                volume_increase = data['volume_increase']
                if volume_increase >= 2.0:
                    strength_score += 15  # Strong volume spike
                elif volume_increase >= 1.5:
                    strength_score += 10  # Moderate volume spike
                elif volume_increase >= 1.2:
                    strength_score += 5   # Small volume spike

            # Convert to strength enum
            if strength_score >= 30:
                return SignalStrength.VERY_STRONG
            elif strength_score >= 20:
                return SignalStrength.STRONG
            elif strength_score >= 10:
                return SignalStrength.MODERATE
            elif strength_score >= 5:
                return SignalStrength.WEAK
            else:
                return SignalStrength.VERY_WEAK

        except Exception as e:
            self.logger.error(f"Error calculating signal strength: {str(e)}")
            return SignalStrength.WEAK

    def _calculate_confidence(self, data: Dict[str, Any], signal_type: SignalType) -> float:
        """Calculate confidence level for the signal"""
        try:
            confidence_factors = []

            # EMA confidence (based on how aligned the EMAs are)
            if data['fast_ema'] and data['slow_ema']:
                ema_alignment = abs(data['fast_ema'] - data['slow_ema']) / data['current_price']
                confidence_factors.append(min(1.0 - ema_alignment, 0.8))

            # RSI confidence (if not in extreme zones)
            if self.rsi_filter and data['rsi'] is not None:
                rsi = data['rsi']
                if 30 <= rsi <= 70:
                    confidence_factors.append(0.8)  # Neutral RSI zone
                elif 20 <= rsi <= 80:
                    confidence_factors.append(0.6)  # Moderate confidence
                else:
                    confidence_factors.append(0.3)  # Extreme RSI zones

            # Volume confidence
            if self.volume_confirmation and data['volume_increase'] is not None:
                volume_increase = data['volume_increase']
                if volume_increase >= 2.0:
                    confidence_factors.append(0.9)  # High volume confirmation
                elif volume_increase >= 1.5:
                    confidence_factors.append(0.7)  # Moderate volume confirmation
                else:
                    confidence_factors.append(0.4)  # Low volume confirmation

            # Calculate overall confidence
            if confidence_factors:
                confidence = sum(confidence_factors) / len(confidence_factors)
                return round(min(confidence, 1.0), 3)
            else:
                return 0.5  # Default confidence

        except Exception as e:
            self.logger.error(f"Error calculating confidence: {str(e)}")
            return 0.5

    def _calculate_stop_loss(self, price: float, data: Dict[str, Any]) -> float:
        """Calculate stop loss based on ATR or percentage"""
        try:
            # Use ATR if available (would be calculated in indicators)
            # For now, use percentage-based stop loss
            stop_loss_pct = self.stop_loss_atr_multiplier * 0.01  # 2% default
            return price * (1 - stop_loss_pct)  # For buy signals
        except Exception as e:
            self.logger.error(f"Error calculating stop loss: {str(e)}")
            return price * 0.98  # Default 2% stop loss

    def _calculate_take_profit(self, price: float, data: Dict[str, Any]) -> float:
        """Calculate take profit based on ATR or percentage"""
        try:
            # Use ATR if available
            # For now, use percentage-based take profit
            take_profit_pct = self.take_profit_atr_multiplier * 0.01  # 3% default
            return price * (1 + take_profit_pct)  # For buy signals
        except Exception as e:
            self.logger.error(f"Error calculating take profit: {str(e)}")
            return price * 1.03  # Default 3% take profit

    def _convert_market_data_to_dataframe(self, market_data: Any, symbol: str) -> Optional[pd.DataFrame]:
        """Convert market data to pandas DataFrame"""
        try:
            # Handle different market data formats
            if isinstance(market_data, pd.DataFrame):
                return market_data
            elif isinstance(market_data, dict):
                # Convert dict to DataFrame
                if 'close' in market_data:
                    return pd.DataFrame([market_data])
                elif 'df' in market_data:
                    return market_data['df']
            elif hasattr(market_data, '__iter__'):
                # Try to create DataFrame from iterable
                return pd.DataFrame(market_data)

            self.logger.warning(f"Could not convert market data for {symbol}")
            return None

        except Exception as e:
            self.logger.error(f"Error converting market data for {symbol}: {str(e)}")
            return None

    def get_strategy_status(self) -> Dict[str, Any]:
        """Get current strategy status"""
        status = super().get_status()

        # Add EMA-specific status
        status.update({
            'fast_ema_period': self.fast_period,
            'slow_ema_period': self.slow_period,
            'rsi_filter_enabled': self.rsi_filter,
            'volume_confirmation_enabled': self.volume_confirmation,
            'current_emonitoring': len(self.indicator_cache),
            'last_crossover': self.last_crossover,
            'parameters': {
                'fast_period': self.fast_period,
                'slow_period': self.slow_period,
                'rsi_period': self.rsi_period,
                'rsi_oversold': self.rsi_oversold,
                'rsi_overbought': self.rsi_overbought,
                'min_volume_increase': self.min_volume_increase,
                'lookback_bars': self.lookback_bars,
                'stop_loss_atr_multiplier': self.stop_loss_atr_multiplier,
                'take_profit_atr_multiplier': self.take_profit_atr_multiplier,
                'max_holding_period': self.max_holding_period
            }
        })

        return status

    def __repr__(self) -> str:
        return f"EMACrossStrategy(id={self.strategy_id}, enabled={self.enabled}, fast={self.fast_period}, slow={self.slow_period})"