"""
Abstract base class for broker implementations
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import asyncio


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LOSS = "SL"
    STOP_LOSS_MARKET = "SL-M"
    STOP_LIMIT = "STOP_LIMIT"


class TransactionType(Enum):
    BUY = "BUY"
    SELL = "SELL"


class ProductType(Enum):
    INTRADAY = "INTRADAY"
    DELIVERY = "DELIVERY"
    CNC = "CNC"  # Cash and Carry
    NRML = "NRML"  # Normal
    MIS = "MIS"  # Margin Intraday Squareoff


class Exchange(Enum):
    NSE = "NSE"
    BSE = "BSE"
    MCX = "MCX"
    NFO = "NFO"  # NSE Futures and Options
    BFO = "BFO"  # BSE Futures and Options
    CDS = "CDS"  # Currency Derivatives


class OrderStatus(Enum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class OrderDetails:
    """Order details for broker execution"""
    symbol: str
    quantity: int
    order_type: OrderType
    transaction_type: TransactionType
    price: Optional[float] = None
    trigger_price: Optional[float] = None
    product: ProductType = ProductType.INTRADAY
    exchange: Exchange = Exchange.NSE
    validity: str = "DAY"
    variety: str = "NORMAL"  # Regular order
    disclosed_quantity: Optional[int] = None
    tag: Optional[str] = None  # Order tag for identification
    user_notes: Optional[str] = None


@dataclass
class OrderResponse:
    """Response from broker order placement"""
    order_id: str
    status: OrderStatus
    symbol: str
    quantity: int
    filled_quantity: int = 0
    average_price: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.now)
    error_message: Optional[str] = None
    exchange_order_id: Optional[str] = None
    order_timestamp: Optional[datetime] = None


@dataclass
class Position:
    """Position information"""
    symbol: str
    quantity: int
    average_price: float
    current_price: float
    unrealized_pnl: float
    realized_pnl: float
    product: ProductType
    exchange: Exchange
    entry_time: datetime
    last_update: datetime = field(default_factory=datetime.now)
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    strategy_id: Optional[str] = None
    lot_size: Optional[int] = None
    instrument_type: Optional[str] = None


@dataclass
class Balance:
    """Account balance information"""
    net_balance: float
    available_balance: float
    used_margin: float
    opening_balance: float
    closing_balance: float
    pnl: float
    adhoc_margin: float
    collateral: float
    credit: float
    debit: float
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class MarketData:
    """Market data tick information"""
    symbol: str
    last_price: float
    bid_price: float
    ask_price: float
    bid_quantity: int
    ask_quantity: int
    volume: int
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    vwap: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.now)
    exchange: Exchange = Exchange.NSE
    instrument_type: str = "EQ"  # Equity


@dataclass
class Holding:
    """Portfolio holding information"""
    symbol: str
    quantity: int
    average_price: float
    current_price: float
    pnl: float
    product: ProductType
    exchange: Exchange
    t1_quantity: Optional[int] = None  # Shares in T1 period
    realisation_price: Optional[float] = None
    collateral_quantity: Optional[int] = None
    collateral_type: Optional[str] = None


@dataclass
class OrderBookEntry:
    """Order book entry"""
    order_id: str
    symbol: str
    quantity: int
    remaining_quantity: int
    price: Optional[float] = None
    trigger_price: Optional[float] = None
    order_type: OrderType
    transaction_type: TransactionType
    status: OrderStatus
    product: ProductType
    exchange: Exchange
    placed_at: datetime
    updated_at: datetime
    validity: str = "DAY"
    variety: str = "NORMAL"
    tag: Optional[str] = None


class BrokerError(Exception):
    """Base exception for broker-related errors"""
    pass


class BrokerConnectionError(BrokerError):
    """Exception for broker connection errors"""
    pass


class OrderError(BrokerError):
    """Exception for order-related errors"""
    pass


class InsufficientFundsError(OrderError):
    """Exception for insufficient funds/margin"""
    pass


class RateLimitError(BrokerError):
    """Exception for API rate limit errors"""
    pass


class AuthenticationError(BrokerError):
    """Exception for authentication errors"""
    pass


class BrokerAPIError(BrokerError):
    """Exception for broker API errors"""
    def __init__(self, message: str, status_code: Optional[int] = None, response: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class BaseBroker(ABC):
    """
    Abstract base class for broker implementations

    This class defines the interface that all broker implementations must follow.
    It provides a unified way to interact with different broker APIs while
    maintaining consistency across different brokers.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.is_connected = False
        self.last_ping_time = None
        self._rate_limiter = {}

    @abstractmethod
    async def connect(self) -> bool:
        """
        Establish connection with broker API

        Returns:
            bool: True if connection successful, False otherwise

        Raises:
            BrokerConnectionError: If connection fails
            AuthenticationError: If authentication fails
        """
        pass

    @abstractmethod
    async def disconnect(self) -> bool:
        """
        Cleanly disconnect from broker API

        Returns:
            bool: True if disconnection successful, False otherwise
        """
        pass

    @abstractmethod
    async def get_balance(self) -> Balance:
        """
        Get account balance and margin information

        Returns:
            Balance: Account balance details

        Raises:
            BrokerAPIError: If API request fails
        """
        pass

    @abstractmethod
    async def get_positions(self) -> List[Position]:
        """
        Get all open positions

        Returns:
            List[Position]: List of open positions

        Raises:
            BrokerAPIError: If API request fails
        """
        pass

    @abstractmethod
    async def place_order(self, order: OrderDetails) -> OrderResponse:
        """
        Place a new order

        Args:
            order: Order details to place

        Returns:
            OrderResponse: Order placement response

        Raises:
            OrderError: If order placement fails
            InsufficientFundsError: If insufficient funds/margin
            RateLimitError: If rate limit exceeded
        """
        pass

    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel a pending order

        Args:
            order_id: Order ID to cancel

        Returns:
            bool: True if cancellation successful, False otherwise

        Raises:
            OrderError: If cancellation fails
        """
        pass

    @abstractmethod
    async def modify_order(self, order_id: str, modifications: Dict[str, Any]) -> OrderResponse:
        """
        Modify an existing order

        Args:
            order_id: Order ID to modify
            modifications: Order modifications (price, quantity, etc.)

        Returns:
            OrderResponse: Updated order response

        Raises:
            OrderError: If modification fails
        """
        pass

    @abstractmethod
    async def get_order_status(self, order_id: str) -> OrderResponse:
        """
        Get order execution status

        Args:
            order_id: Order ID to check

        Returns:
            OrderResponse: Current order status

        Raises:
            OrderError: If order status check fails
        """
        pass

    @abstractmethod
    async def get_order_book(self) -> List[OrderBookEntry]:
        """
        Get order book (pending orders)

        Returns:
            List[OrderBookEntry]: List of pending orders

        Raises:
            BrokerAPIError: If API request fails
        """
        pass

    @abstractmethod
    async def get_market_data(self, symbols: List[str]) -> List[MarketData]:
        """
        Fetch real-time market data for given symbols

        Args:
            symbols: List of symbols to fetch data for

        Returns:
            List[MarketData]: Market data for symbols

        Raises:
            BrokerAPIError: If market data fetch fails
        """
        pass

    @abstractmethod
    async def get_holdings(self) -> List[Holding]:
        """
        Get portfolio holdings (delivery positions)

        Returns:
            List[Holding]: Portfolio holdings

        Raises:
            BrokerAPIError: If holdings fetch fails
        """
        pass

    @abstractmethod
    async def stream_market_data(self, symbols: List[str], callback: Callable[[MarketData], None]) -> None:
        """
        Stream real-time market data

        Args:
            symbols: Symbols to stream data for
            callback: Callback function to handle incoming data

        Raises:
            BrokerConnectionError: If streaming connection fails
        """
        pass

    async def get_historical_data(self, symbol: str, timeframe: str, start_date: datetime, end_date: datetime) -> List[Dict]:
        """
        Get historical data for a symbol

        Args:
            symbol: Trading symbol
            timeframe: Data timeframe (1min, 5min, 1hour, 1day)
            start_date: Start date for data
            end_date: End date for data

        Returns:
            List[Dict]: Historical candle data

        Raises:
            BrokerAPIError: If historical data fetch fails
        """
        # Default implementation - brokers can override
        raise NotImplementedError("Historical data not supported by this broker")

    async def get_trade_book(self) -> List[Dict]:
        """
        Get trade book (executed trades)

        Returns:
            List[Dict]: List of executed trades

        Raises:
            BrokerAPIError: If trade book fetch fails
        """
        # Default implementation - brokers can override
        raise NotImplementedError("Trade book not supported by this broker")

    async def validate_symbol(self, symbol: str, exchange: Exchange) -> bool:
        """
        Validate if a symbol is tradable

        Args:
            symbol: Trading symbol
            exchange: Exchange

        Returns:
            bool: True if symbol is valid and tradable
        """
        # Default implementation - brokers can override
        return True

    async def get_symbol_info(self, symbol: str, exchange: Exchange) -> Dict[str, Any]:
        """
        Get detailed symbol information

        Args:
            symbol: Trading symbol
            exchange: Exchange

        Returns:
            Dict: Symbol details (lot size, tick size, etc.)

        Raises:
            BrokerAPIError: If symbol info fetch fails
        """
        # Default implementation - brokers can override
        return {
            "symbol": symbol,
            "exchange": exchange.value,
            "lot_size": 1,
            "tick_size": 0.01,
            "is_tradable": True
        }

    def _check_rate_limit(self, api_endpoint: str, max_calls: int = 200, time_window: int = 60) -> bool:
        """
        Check if API call is within rate limits

        Args:
            api_endpoint: API endpoint being called
            max_calls: Maximum calls allowed in time window
            time_window: Time window in seconds

        Returns:
            bool: True if within rate limits, False otherwise
        """
        import time
        current_time = time.time()

        if api_endpoint not in self._rate_limiter:
            self._rate_limiter[api_endpoint] = []

        # Remove calls outside the time window
        self._rate_limiter[api_endpoint] = [
            call_time for call_time in self._rate_limiter[api_endpoint]
            if current_time - call_time < time_window
        ]

        # Check if we can make the call
        if len(self._rate_limiter[api_endpoint]) >= max_calls:
            return False

        # Record this call
        self._rate_limiter[api_endpoint].append(current_time)
        return True

    async def _retry_on_failure(self, func, max_retries: int = 3, delay: float = 1.0, *args, **kwargs):
        """
        Retry mechanism for failed API calls

        Args:
            func: Function to retry
            max_retries: Maximum number of retries
            delay: Delay between retries in seconds
            *args, **kwargs: Arguments to pass to function

        Returns:
            Result of function call

        Raises:
            BrokerAPIError: If all retries fail
        """
        import asyncio

        last_exception = None

        for attempt in range(max_retries + 1):
            try:
                return await func(*args, **kwargs)
            except (BrokerConnectionError, RateLimitError) as e:
                last_exception = e
                if attempt < max_retries:
                    await asyncio.sleep(delay * (2 ** attempt))  # Exponential backoff
                else:
                    raise BrokerAPIError(f"Failed after {max_retries + 1} attempts: {str(e)}")
            except Exception as e:
                # Don't retry on non-retryable errors
                if isinstance(e, (AuthenticationError, InsufficientFundsError)):
                    raise
                last_exception = e
                if attempt < max_retries:
                    await asyncio.sleep(delay)
                else:
                    raise

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(connected={self.is_connected})"