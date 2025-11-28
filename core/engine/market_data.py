"""
Market data handling module for real-time and historical data
"""

import asyncio
import logging
import time
import json
import websocket
import aiohttp
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Any, Callable, Tuple
from dataclasses import dataclass, field
from enum import Enum
import threading
from collections import defaultdict, deque
import pytz
import yfinance as yf

from ..brokers import (
    BaseBroker, MarketData, Exchange, BrokerError
)


class DataFeedType(Enum):
    """Data feed types"""
    REAL_TIME = "REAL_TIME"
    DELAYED = "DELAYED"
    HISTORICAL = "HISTORICAL"
    SYNTHETIC = "SYNTHETIC"


class DataFrequency(Enum):
    """Data frequency options"""
    TICK = "TICK"
    ONE_MINUTE = "1min"
    FIVE_MINUTE = "5min"
    FIFTEEN_MINUTE = "15min"
    THIRTY_MINUTE = "30min"
    ONE_HOUR = "1h"
    FOUR_HOUR = "4h"
    ONE_DAY = "1d"
    ONE_WEEK = "1w"
    ONE_MONTH = "1m"


class DataQuality(Enum):
    """Data quality indicators"""
    EXCELLENT = "EXCELLENT"
    GOOD = "GOOD"
    FAIR = "FAIR"
    POOR = "POOR"
    MISSING = "MISSING"


@dataclass
class MarketDataSnapshot:
    """Market data snapshot for a symbol"""
    symbol: str
    exchange: Exchange
    timestamp: datetime

    # Price data
    last_price: float
    bid_price: float
    ask_price: float
    bid_quantity: int
    ask_quantity: int

    # OHLC data (if available)
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: int

    # Technical indicators
    vwap: Optional[float] = None
    change: Optional[float] = None
    change_percent: Optional[float] = None

    # Market statistics
    total_traded_volume: int = 0
    total_traded_value: float = 0.0
    number_of_trades: int = 0

    # Data quality
    data_quality: DataQuality = DataQuality.GOOD
    delay_seconds: float = 0.0
    source: str = "BROKER"

    def calculate_change(self, previous_close: float) -> None:
        """Calculate price change and percentage"""
        if self.last_price and previous_close > 0:
            self.change = self.last_price - previous_close
            self.change_percent = (self.change / previous_close) * 100


@dataclass
class CandleData:
    """Candle/bar data for a time interval"""
    symbol: str
    exchange: Exchange
    frequency: DataFrequency
    timestamp: datetime

    # OHLCV data
    open: float
    high: float
    low: float
    close: float
    volume: int

    # Additional data
    vwap: Optional[float] = None
    open_interest: Optional[int] = None
    number_of_trades: Optional[int] = None

    # Quality indicators
    data_quality: DataQuality = DataQuality.GOOD
    source: str = "BROKER"

    def get_body_size(self) -> float:
        """Get candle body size"""
        return abs(self.close - self.open)

    def get_upper_wick(self) -> float:
        """Get upper wick size"""
        if self.open >= self.close:
            return self.high - self.open
        else:
            return self.high - self.close

    def get_lower_wick(self) -> float:
        """Get lower wick size"""
        if self.open >= self.close:
            return self.close - self.low
        else:
            return self.open - self.low

    def is_bullish(self) -> bool:
        """Check if candle is bullish"""
        return self.close > self.open

    def is_bearish(self) -> bool:
        """Check if candle is bearish"""
        return self.close < self.open

    def get_range(self) -> float:
        """Get candle range"""
        return self.high - self.low


@dataclass
class DataStreamInfo:
    """Data stream information"""
    symbol: str
    exchange: Exchange
    stream_type: DataFeedType
    frequency: DataFrequency
    is_active: bool = False
    last_update: Optional[datetime] = None
    total_updates: int = 0
    errors_count: int = 0
    latency_ms: float = 0.0

    # Stream quality
    packet_loss: float = 0.0
    duplicate_count: int = 0
    out_of_order_count: int = 0


@dataclass
class DataSourceConfig:
    """Data source configuration"""
    primary_source: str = "BROKER"  # BROKER, YFINANCE, ALPHA_VANTAGE, etc.
    backup_sources: List[str] = field(default_factory=list)
    fallback_enabled: bool = True
    cache_enabled: bool = True
    cache_ttl_minutes: int = 1
    max_retry_attempts: int = 3
    retry_delay_seconds: float = 1.0
    connection_timeout_seconds: float = 30.0

    # API configuration
    api_keys: Dict[str, str] = field(default_factory=dict)
    rate_limits: Dict[str, int] = field(default_factory=dict)

    # Quality settings
    min_quality_threshold: DataQuality = DataQuality.FAIR
    max_delay_seconds: float = 5.0
    volume_threshold: int = 100  # Minimum volume for quality check


class MarketDataManager:
    """
    Manages market data collection, processing, and distribution

    Handles:
    - Real-time market data streaming
    - Historical data collection
    - Data quality monitoring
    - Multi-source aggregation
    - Caching and persistence
    - Data feed management
    """

    def __init__(self, broker: BaseBroker, symbols: List[str],
                 enable_streaming: bool = True, config: Optional[DataSourceConfig] = None):
        self.broker = broker
        self.symbols = symbols
        self.enable_streaming = enable_streaming
        self.config = config or DataSourceConfig()
        self.logger = logging.getLogger(__name__)

        # Data storage
        self.real_time_data: Dict[str, MarketDataSnapshot] = {}
        self.historical_data: Dict[str, Dict[DataFrequency, List[CandleData]]] = {}
        self.data_streams: Dict[str, DataStreamInfo] = {}
        self.data_cache: Dict[str, Dict[str, Any]] = {}

        # State management
        self.is_streaming = False
        self.last_update: Dict[str, datetime] = {}
        self.data_quality_monitor: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

        # Background tasks
        self.streaming_task: Optional[asyncio.Task] = None
        self.quality_monitor_task: Optional[asyncio.Task] = None
        self.cleanup_task: Optional[asyncio.Task] = None

        # Event callbacks
        self.on_data_update: List[Callable[[str, MarketDataSnapshot], None]] = []
        self.on_new_candle: List[Callable[[str, CandleData], None]] = []
        self.on_data_quality_change: List[Callable[[str, DataQuality], None]] = []
        self.on_stream_error: List[Callable[[str, Exception], None]] = []

        # Timezone handling
        self.india_tz = pytz.timezone('Asia/Kolkata')
        self.utc_tz = timezone.utc

        # Data validation
        self.price_bounds: Dict[str, Tuple[float, float]] = {}
        self.volume_bounds: Dict[str, Tuple[int, int]] = {}

        # Initialize data structures
        self._initialize_data_structures()

    def _initialize_data_structures(self) -> None:
        """Initialize data structures for all symbols"""
        for symbol in self.symbols:
            # Real-time data
            self.real_time_data[symbol] = None

            # Historical data
            self.historical_data[symbol] = {
                DataFrequency.ONE_MINUTE: deque(maxlen=1440),    # 1 day of 1-min data
                DataFrequency.FIVE_MINUTE: deque(maxlen=288),    # 1 day of 5-min data
                DataFrequency.FIFTEEN_MINUTE: deque(maxlen=96), # 1 day of 15-min data
                DataFrequency.ONE_HOUR: deque(maxlen=24),        # 1 day of hourly data
                DataFrequency.ONE_DAY: deque(maxlen=252)           # 1 year of daily data
            }

            # Stream info
            self.data_streams[symbol] = DataStreamInfo(
                symbol=symbol,
                exchange=Exchange.NSE,
                stream_type=DataFeedType.REAL_TIME,
                frequency=DataFrequency.TICK
            )

            # Last update
            self.last_update[symbol] = None

            # Initialize price bounds (will be updated with real data)
            self.price_bounds[symbol] = (0.0, float('inf'))
            self.volume_bounds[symbol] = (0, int('inf'))

    async def initialize(self) -> bool:
        """Initialize market data manager"""
        try:
            self.logger.info("Initializing market data manager...")

            # Load cached historical data
            if self.config.cache_enabled:
                await self._load_cached_data()

            # Initialize real-time data
            await self._initialize_realtime_data()

            # Load initial historical data
            await self._load_initial_historical_data()

            # Start streaming if enabled
            if self.enable_streaming:
                await self.start_streaming()

            # Start background tasks
            await self._start_background_tasks()

            self.logger.info("Market data manager initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize market data manager: {str(e)}")
            return False

    async def start_streaming(self) -> bool:
        """Start real-time market data streaming"""
        if self.is_streaming:
            self.logger.warning("Streaming already active")
            return True

        try:
            self.logger.info("Starting market data streaming...")

            # Validate broker connection
            if not self.broker.is_connected:
                raise RuntimeError("Broker not connected for streaming")

            # Start streaming for all symbols
            await self.broker.stream_market_data(self.symbols, self._handle_stream_data)

            self.is_streaming = True

            self.logger.info(f"Started streaming for {len(self.symbols)} symbols")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start streaming: {str(e)}")
            return False

    async def stop_streaming(self) -> bool:
        """Stop real-time market data streaming"""
        if not self.is_streaming:
            return True

        try:
            self.logger.info("Stopping market data streaming...")

            self.is_streaming = False

            # Cancel streaming task
            if self.streaming_task and not self.streaming_task.done():
                self.streaming_task.cancel()
                try:
                    await self.streaming_task
                except asyncio.CancelledError:
                    pass

            self.logger.info("Market data streaming stopped")
            return True

        except Exception as e:
            self.logger.error(f"Error stopping streaming: {str(e)}")
            return False

    async def get_latest_data(self, symbols: Optional[List[str]] = None) -> Dict[str, MarketDataSnapshot]:
        """Get latest market data for symbols"""
        if not symbols:
            symbols = self.symbols

        data = {}
        for symbol in symbols:
            if symbol in self.real_time_data and self.real_time_data[symbol]:
                data[symbol] = self.real_time_data[symbol]
            else:
                # Try to fetch from broker
                try:
                    broker_data = await self.broker.get_market_data([symbol])
                    if broker_data:
                        snapshot = await self._convert_broker_data_to_snapshot(broker_data[0])
                        self.real_time_data[symbol] = snapshot
                        data[symbol] = snapshot
                except Exception as e:
                    self.logger.error(f"Failed to fetch data for {symbol}: {str(e)}")

        return data

    async def get_historical_data(self, symbol: str, frequency: DataFrequency,
                                  start_date: datetime, end_date: datetime,
                                  use_cache: bool = True) -> List[CandleData]:
        """
        Get historical data for a symbol

        Args:
            symbol: Trading symbol
            frequency: Data frequency
            start_date: Start date for data
            end_date: End date for data
            use_cache: Whether to use cached data

        Returns:
            List of candle data
        """
        try:
            # Check cache first
            if use_cache and self.config.cache_enabled:
                cached_data = await self._get_cached_historical_data(symbol, frequency, start_date, end_date)
                if cached_data:
                    return list(cached_data)

            # Fetch from broker
            candle_data = await self._fetch_historical_data_from_broker(symbol, frequency, start_date, end_date)

            # Cache the data
            if candle_data and self.config.cache_enabled:
                await self._cache_historical_data(symbol, frequency, candle_data)

            return candle_data

        except Exception as e:
            self.logger.error(f"Failed to get historical data for {symbol}: {str(e)}")
            return []

    async def update_data(self, symbol: str, data: MarketDataSnapshot) -> None:
        """Update market data for a symbol"""
        try:
            # Validate data quality
            if not await self._validate_data_quality(data):
                self.logger.warning(f"Low quality data for {symbol}, skipping update")
                return

            # Update real-time data
            old_data = self.real_time_data.get(symbol)
            self.real_time_data[symbol] = data

            # Update last update timestamp
            self.last_update[symbol] = datetime.now()

            # Update stream info
            if symbol in self.data_streams:
                stream_info = self.data_streams[symbol]
                stream_info.last_update = datetime.now()
                stream_info.total_updates += 1

                # Calculate latency
                if old_data and old_data.timestamp:
                    latency = (data.timestamp - old_data.timestamp).total_seconds() * 1000
                    stream_info.latency_ms = latency

            # Update price bounds for validation
            if data.last_price > 0:
                min_price, max_price = self.price_bounds[symbol]
                self.price_bounds[symbol] = (min(min_price, data.last_price), max(max_price, data.last_price))

            # Update volume bounds for validation
            if data.volume > 0:
                min_volume, max_volume = self.volume_bounds[symbol]
                self.volume_bounds[symbol] = (min(min_volume, data.volume), max(max_volume, data.volume))

            # Generate candles for different timeframes
            await self._update_candles(symbol, data)

            # Trigger callbacks
            await self._trigger_data_update_callbacks(symbol, data, old_data)

        except Exception as e:
            self.logger.error(f"Error updating data for {symbol}: {str(e)}")

    async def _handle_stream_data(self, market_data: MarketData) -> None:
        """Handle incoming streaming market data"""
        try:
            # Convert to snapshot format
            snapshot = await self._convert_broker_data_to_snapshot(market_data)

            # Update data
            await self.update_data(market_data.symbol, snapshot)

        except Exception as e:
            self.logger.error(f"Error handling stream data: {str(e)}")
            if market_data.symbol in self.data_streams:
                self.data_streams[market_data.symbol].errors_count += 1

            # Trigger error callbacks
            for callback in self.on_stream_error:
                try:
                    callback(market_data.symbol, e)
                except Exception as cb_error:
                    self.logger.error(f"Error in stream error callback: {str(cb_error)}")

    async def _convert_broker_data_to_snapshot(self, broker_data: MarketData) -> MarketDataSnapshot:
        """Convert broker market data to snapshot format"""
        snapshot = MarketDataSnapshot(
            symbol=broker_data.symbol,
            exchange=broker_data.exchange,
            timestamp=broker_data.timestamp,
            last_price=broker_data.last_price,
            bid_price=broker_data.bid_price,
            ask_price=broker_data.ask_price,
            bid_quantity=broker_data.bid_quantity,
            ask_quantity=broker_data.ask_quantity,
            open_price=broker_data.open_price,
            high_price=broker_data.high_price,
            low_price=broker_data.low_price,
            close_price=broker_data.close_price,
            volume=broker_data.volume,
            vwap=broker_data.vwap,
            total_traded_volume=broker_data.volume,
            total_traded_value=broker_data.volume * broker_data.last_price if broker_data.last_price else 0.0,
            number_of_trades=0,  # Not available in basic market data
            source="BROKER"
        )

        # Calculate change if we have previous data
        if broker_data.symbol in self.real_time_data and self.real_time_data[broker_data.symbol]:
            previous_close = self.real_time_data[broker_data.symbol].close_price
            snapshot.calculate_change(previous_close)

        # Determine data quality
        snapshot.data_quality = await self._assess_data_quality(snapshot)

        return snapshot

    async def _update_candles(self, symbol: str, data: MarketDataSnapshot) -> None:
        """Update candles for different timeframes"""
        now = data.timestamp.astimezone(self.india_tz)

        # Update 1-minute candles
        await self._update_candle_for_frequency(symbol, DataFrequency.ONE_MINUTE, data, now)

        # Update 5-minute candles (every 5 minutes)
        if now.minute % 5 == 0:
            await self._update_candle_for_frequency(symbol, DataFrequency.FIVE_MINUTE, data, now)

        # Update 15-minute candles (every 15 minutes)
        if now.minute % 15 == 0:
            await self._update_candle_for_frequency(symbol, DataFrequency.FIFTEEN_MINUTE, data, now)

        # Update hourly candles (every hour)
        if now.minute == 0:
            await self._update_candle_for_frequency(symbol, DataFrequency.ONE_HOUR, data, now)

    async def _update_candle_for_frequency(self, symbol: str, frequency: DataFrequency,
                                         data: MarketDataSnapshot, timestamp: datetime) -> None:
        """Update candle for specific frequency"""
        try:
            candles = self.historical_data[symbol][frequency]

            if not candles:
                # Create new candle
                candle = CandleData(
                    symbol=symbol,
                    exchange=data.exchange,
                    frequency=frequency,
                    timestamp=timestamp,
                    open=data.last_price,
                    high=data.last_price,
                    low=data.last_price,
                    close=data.last_price,
                    volume=data.total_traded_volume,
                    vwap=data.vwap,
                    data_quality=data.data_quality,
                    source="REAL_TIME"
                )
                candles.append(candle)
                await self._trigger_new_candle_callbacks(symbol, candle)
            else:
                # Update existing candle
                current_candle = candles[-1]

                # Check if we need a new candle
                candle_time = current_candle.timestamp
                time_diff = (timestamp - candle_time).total_seconds()

                freq_seconds = self._get_frequency_seconds(frequency)

                if time_diff >= freq_seconds:
                    # Create new candle
                    new_candle = CandleData(
                        symbol=symbol,
                        exchange=data.exchange,
                        frequency=frequency,
                        timestamp=timestamp,
                        open=data.last_price,
                        high=data.last_price,
                        low=data.last_price,
                        close=data.last_price,
                        volume=data.total_traded_volume,
                        vwap=data.vwap,
                        data_quality=data.data_quality,
                        source="REAL_TIME"
                    )
                    candles.append(new_candle)
                    await self._trigger_new_candle_callbacks(symbol, new_candle)
                else:
                    # Update existing candle
                    current_candle.high = max(current_candle.high, data.last_price)
                    current_candle.low = min(current_candle.low, data.last_price)
                    current_candle.close = data.last_price
                    current_candle.volume = data.total_traded_volume
                    current_candle.vwap = data.vwap
                    current_candle.data_quality = min(current_candle.data_quality, data.data_quality)

        except Exception as e:
            self.logger.error(f"Error updating candle for {symbol}: {str(e)}")

    def _get_frequency_seconds(self, frequency: DataFrequency) -> int:
        """Get frequency in seconds"""
        mapping = {
            DataFrequency.ONE_MINUTE: 60,
            DataFrequency.FIVE_MINUTE: 300,
            DataFrequency.FIFTEEN_MINUTE: 900,
            DataFrequency.ONE_HOUR: 3600,
            DataFrequency.ONE_DAY: 86400,
            DataFrequency.ONE_WEEK: 604800
        }
        return mapping.get(frequency, 60)

    async def _validate_data_quality(self, data: MarketDataSnapshot) -> bool:
        """Validate market data quality"""
        try:
            # Price validation
            if data.last_price <= 0:
                return False

            # Check price bounds
            min_price, max_price = self.price_bounds[data.symbol]
            if data.last_price < min_price * 0.5 or data.last_price > max_price * 2.0:
                return False

            # Bid-ask spread validation
            if data.bid_price > 0 and data.ask_price > 0:
                if data.bid_price >= data.ask_price:
                    return False

                spread_pct = ((data.ask_price - data.bid_price) / data.bid_price) * 100
                if spread_pct > 5.0:  # More than 5% spread seems suspicious
                    return False

            # Volume validation
            if data.volume < 0:
                return False

            # Timestamp validation
            now = datetime.now()
            if abs((now - data.timestamp).total_seconds()) > 300:  # More than 5 minutes old
                return False

            return True

        except Exception as e:
            self.logger.error(f"Error validating data quality: {str(e)}")
            return False

    async def _assess_data_quality(self, data: MarketDataSnapshot) -> DataQuality:
        """Assess data quality based on various factors"""
        quality_score = 0

        # Timeliness score
        age_seconds = (datetime.now() - data.timestamp).total_seconds()
        if age_seconds < 1:
            quality_score += 30
        elif age_seconds < 5:
            quality_score += 20
        elif age_seconds < 30:
            quality_score += 10
        else:
            quality_score += 0

        # Completeness score
        completeness = 0
        if data.last_price > 0: completeness += 1
        if data.bid_price > 0 and data.ask_price > 0: completeness += 1
        if data.volume > 0: completeness += 1
        if data.open_price > 0 and data.high_price > 0 and data.low_price > 0: completeness += 1

        quality_score += (completeness / 4) * 30

        # Consistency score
        if data.bid_price > 0 and data.ask_price > 0:
            if data.bid_price < data.last_price < data.ask_price:
                quality_score += 20

        # Source reliability score
        if data.source == "BROKER":
            quality_score += 20
        elif data.source in ["YFINANCE", "ALPHA_VANTAGE"]:
            quality_score += 15

        # Determine quality level
        if quality_score >= 90:
            return DataQuality.EXCELLENT
        elif quality_score >= 70:
            return DataQuality.GOOD
        elif quality_score >= 50:
            return DataQuality.FAIR
        elif quality_score >= 30:
            return DataQuality.POOR
        else:
            return DataQuality.MISSING

    async def _fetch_historical_data_from_broker(self, symbol: str, frequency: DataFrequency,
                                               start_date: datetime, end_date: datetime) -> List[CandleData]:
        """Fetch historical data from broker"""
        try:
            # Convert frequency to broker format
            timeframe = self._convert_frequency_to_broker_format(frequency)

            # Fetch data using broker method
            if hasattr(self.broker, 'get_historical_data'):
                broker_data = await self.broker.get_historical_data(symbol, timeframe, start_date, end_date)

                candle_data = []
                for data_point in broker_data:
                    candle = CandleData(
                        symbol=symbol,
                        exchange=Exchange.NSE,  # Default to NSE
                        frequency=frequency,
                        timestamp=data_point.get('timestamp', datetime.now()),
                        open=data_point.get('open', 0.0),
                        high=data_point.get('high', 0.0),
                        low=data_point.get('low', 0.0),
                        close=data_point.get('close', 0.0),
                        volume=data_point.get('volume', 0),
                        vwap=data_point.get('vwap'),
                        open_interest=data_point.get('open_interest'),
                        number_of_trades=data_point.get('number_of_trades'),
                        source="BROKER"
                    )
                    candle_data.append(candle)

                return candle_data
            else:
                # Fallback to yfinance
                return await self._fetch_historical_data_from_yfinance(symbol, frequency, start_date, end_date)

        except Exception as e:
            self.logger.error(f"Error fetching historical data from broker for {symbol}: {str(e)}")
            # Fallback to yfinance
            return await self._fetch_historical_data_from_yfinance(symbol, frequency, start_date, end_date)

    async def _fetch_historical_data_from_yfinance(self, symbol: str, frequency: DataFrequency,
                                                    start_date: datetime, end_date: datetime) -> List[CandleData]:
        """Fetch historical data from yfinance as fallback"""
        try:
            # Convert symbol to yfinance format
            yf_symbol = self._convert_symbol_to_yfinance(symbol)

            # Convert frequency to yfinance interval
            interval = self._convert_frequency_to_yfinance_interval(frequency)

            # Download data
            ticker = yf.Ticker(yf_symbol)
            data = ticker.history(start=start_date, end=end_date, interval=interval)

            candle_data = []
            for timestamp, row in data.iterrows():
                candle = CandleData(
                    symbol=symbol,
                    exchange=Exchange.NSE,
                    frequency=frequency,
                    timestamp=timestamp.to_pydatetime(),
                    open=float(row.get('Open', 0)),
                    high=float(row.get('High', 0)),
                    low=float(row.get('Low', 0)),
                    close=float(row.get('Close', 0)),
                    volume=int(row.get('Volume', 0)),
                    source="YFINANCE"
                )
                candle_data.append(candle)

            self.logger.info(f"Fetched {len(candle_data)} historical data points for {symbol} from yfinance")
            return candle_data

        except Exception as e:
            self.logger.error(f"Error fetching historical data from yfinance for {symbol}: {str(e)}")
            return []

    def _convert_symbol_to_yfinance(self, symbol: str) -> str:
        """Convert Indian symbol to yfinance format"""
        # Common Indian stock symbol conversions
        symbol_mapping = {
            'RELIANCE': 'RELIANCE.NS',
            'TCS': 'TCS.NS',
            'HDFC': 'HDFC.NS',
            'INFY': 'INFY.NS',
            'HINDUNILVR': 'HINDUNILVR.NS',
            'SBIN': 'SBIN.NS',
            'BAJFINANCE': 'BAJFINANCE.NS',
            'NIFTY 50': '^NSEI',
            'BANKNIFTY': '^NSEBANK',
            'FINNIFTY': '^NSEFIN'
        }

        return symbol_mapping.get(symbol, f"{symbol}.NS")

    def _convert_frequency_to_yfinance_interval(self, frequency: DataFrequency) -> str:
        """Convert frequency to yfinance interval format"""
        mapping = {
            DataFrequency.ONE_MINUTE: "1m",
            DataFrequency.FIVE_MINUTE: "5m",
            DataFrequency.FIFTEEN_MINUTE: "15m",
            DataFrequency.ONE_HOUR: "1h",
            DataFrequency.FOUR_HOUR: "1d",  # yfinance doesn't have 4h, use 1d
            DataFrequency.ONE_DAY: "1d",
            DataFrequency.ONE_WEEK: "1wk",
            DataFrequency.ONE_MONTH: "1mo"
        }
        return mapping.get(frequency, "1d")

    def _convert_frequency_to_broker_format(self, frequency: DataFrequency) -> str:
        """Convert frequency to broker API format"""
        mapping = {
            DataFrequency.ONE_MINUTE: "1minute",
            DataFrequency.FIVE_MINUTE: "5minute",
            DataFrequency.FIFTEEN_MINUTE: "15minute",
            DataFrequency.ONE_HOUR: "1hour",
            DataFrequency.ONE_DAY: "1day",
            DataFrequency.ONE_WEEK: "1week"
        }
        return mapping.get(frequency, "1day")

    async def _load_cached_data(self) -> None:
        """Load cached historical data"""
        try:
            # This would implement loading from file/database cache
            # For now, just log that caching is enabled
            self.logger.info("Cache loading - would load historical data from cache")

        except Exception as e:
            self.logger.error(f"Error loading cached data: {str(e)}")

    async def _initialize_realtime_data(self) -> None:
        """Initialize real-time data with current market data"""
        try:
            # Get initial market data for all symbols
            initial_data = await self.get_latest_data()

            for symbol, data in initial_data.items():
                await self.update_data(symbol, data)

            self.logger.info(f"Initialized real-time data for {len(initial_data)} symbols")

        except Exception as e:
            self.logger.error(f"Error initializing real-time data: {str(e)}")

    async def _load_initial_historical_data(self) -> None:
        """Load initial historical data for all symbols"""
        try:
            # Load 1 year of daily data for all symbols
            end_date = datetime.now()
            start_date = end_date - timedelta(days=365)

            for symbol in self.symbols:
                candle_data = await self.get_historical_data(
                    symbol, DataFrequency.ONE_DAY, start_date, end_date
                )

                if candle_data:
                    self.historical_data[symbol][DataFrequency.ONE_DAY].extend(candle_data)
                    self.logger.debug(f"Loaded {len(candle_data)} daily candles for {symbol}")

            self.logger.info(f"Loaded initial historical data for {len(self.symbols)} symbols")

        except Exception as e:
            self.logger.error(f"Error loading initial historical data: {str(e)}")

    async def _start_background_tasks(self) -> None:
        """Start background monitoring tasks"""
        try:
            # Data quality monitoring task
            self.quality_monitor_task = asyncio.create_task(self._quality_monitor_loop())

            # Cache cleanup task
            self.cleanup_task = asyncio.create_task(self._cleanup_loop())

            self.logger.info("Started background monitoring tasks")

        except Exception as e:
            self.logger.error(f"Error starting background tasks: {str(e)}")

    async def _quality_monitor_loop(self) -> None:
        """Monitor data quality across all symbols"""
        while self.is_streaming:
            try:
                current_time = datetime.now()

                for symbol in self.symbols:
                    # Check for stale data
                    if symbol in self.last_update:
                        last_update = self.last_update[symbol]
                        age_seconds = (current_time - last_update).total_seconds()

                        if age_seconds > self.config.max_delay_seconds:
                            old_quality = self.data_quality_monitor[symbol][-1] if self.data_quality_monitor[symbol] else DataQuality.GOOD
                            new_quality = DataQuality.POOR

                            if old_quality != new_quality:
                                await self._trigger_quality_change_callbacks(symbol, old_quality, new_quality)

                    # Update quality monitoring
                    if symbol in self.real_time_data and self.real_time_data[symbol]:
                        quality = self.real_time_data[symbol].data_quality
                        self.data_quality_monitor[symbol].append(quality)

                await asyncio.sleep(30)  # Check every 30 seconds

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in quality monitor loop: {str(e)}")
                await asyncio.sleep(5)

    async def _cleanup_loop(self) -> None:
        """Background cleanup of old data"""
        while self.is_streaming:
            try:
                # Clean old cache entries
                cutoff_time = datetime.now() - timedelta(minutes=self.config.cache_ttl_minutes)

                for symbol in list(self.data_cache.keys()):
                    for key in list(self.data_cache[symbol].keys()):
                        cache_entry = self.data_cache[symbol][key]
                        if isinstance(cache_entry, dict) and 'timestamp' in cache_entry:
                            if cache_entry['timestamp'] < cutoff_time:
                                del self.data_cache[symbol][key]

                await asyncio.sleep(300)  # Cleanup every 5 minutes

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in cleanup loop: {str(e)}")
                await asyncio.sleep(30)

    async def _get_cached_historical_data(self, symbol: str, frequency: DataFrequency,
                                         start_date: datetime, end_date: datetime) -> Optional[List[CandleData]]:
        """Get historical data from cache"""
        try:
            cache_key = f"{symbol}_{frequency.value}_{start_date.date()}_{end_date.date()}"

            if symbol in self.data_cache and cache_key in self.data_cache[symbol]:
                cache_entry = self.data_cache[symbol][cache_key]
                if cache_entry['timestamp'] > datetime.now() - timedelta(minutes=self.config.cache_ttl_minutes):
                    return cache_entry['data']

            return None

        except Exception as e:
            self.logger.error(f"Error getting cached data: {str(e)}")
            return None

    async def _cache_historical_data(self, symbol: str, frequency: DataFrequency,
                                    candle_data: List[CandleData]) -> None:
        """Cache historical data"""
        try:
            if not candle_data:
                return

            start_date = candle_data[0].timestamp.date()
            end_date = candle_data[-1].timestamp.date()
            cache_key = f"{symbol}_{frequency.value}_{start_date}_{end_date}"

            if symbol not in self.data_cache:
                self.data_cache[symbol] = {}

            self.data_cache[symbol][cache_key] = {
                'data': candle_data,
                'timestamp': datetime.now()
            }

        except Exception as e:
            self.logger.error(f"Error caching historical data: {str(e)}")

    async def _trigger_data_update_callbacks(self, symbol: str, new_data: MarketDataSnapshot,
                                          old_data: Optional[MarketDataSnapshot]) -> None:
        """Trigger data update callbacks"""
        for callback in self.on_data_update:
            try:
                await callback(symbol, new_data, old_data)
            except Exception as e:
                self.logger.error(f"Error in data update callback: {str(e)}")

    async def _trigger_new_candle_callbacks(self, symbol: str, candle: CandleData) -> None:
        """Trigger new candle callbacks"""
        for callback in self.on_new_candle:
            try:
                await callback(symbol, candle)
            except Exception as e:
                self.logger.error(f"Error in new candle callback: {str(e)}")

    async def _trigger_quality_change_callbacks(self, symbol: str, old_quality: DataQuality,
                                             new_quality: DataQuality) -> None:
        """Trigger quality change callbacks"""
        for callback in self.on_data_quality_change:
            try:
                await callback(symbol, old_quality, new_quality)
            except Exception as e:
                self.logger.error(f"Error in quality change callback: {str(e)}")

    def get_data_summary(self) -> Dict[str, Any]:
        """Get summary of current data status"""
        summary = {
            'total_symbols': len(self.symbols),
            'streaming_active': self.is_streaming,
            'active_streams': len([s for s in self.data_streams.values() if s.is_active]),
            'data_quality': {},
            'last_updates': {},
            'total_candles': {},
            'latency_stats': {}
        }

        for symbol in self.symbols:
            # Data quality
            if symbol in self.data_quality_monitor and self.data_quality_monitor[symbol]:
                quality_scores = [q.value for q in self.data_quality_monitor[symbol]]
                avg_quality = sum(quality_scores) / len(quality_scores)
                summary['data_quality'][symbol] = avg_quality

            # Last updates
            if symbol in self.last_update:
                summary['last_updates'][symbol] = self.last_update[symbol].isoformat()

            # Candle counts
            candle_counts = {}
            if symbol in self.historical_data:
                for freq, candles in self.historical_data[symbol].items():
                    candle_counts[freq.value] = len(candles)
            summary['total_candles'][symbol] = candle_counts

            # Latency stats
            if symbol in self.data_streams:
                stream_info = self.data_streams[symbol]
                summary['latency_stats'][symbol] = {
                    'latency_ms': stream_info.latency_ms,
                    'total_updates': stream_info.total_updates,
                    'errors_count': stream_info.errors_count
                }

        return summary

    def __repr__(self) -> str:
        return f"MarketDataManager(symbols={len(self.symbols)}, streaming={self.is_streaming})"