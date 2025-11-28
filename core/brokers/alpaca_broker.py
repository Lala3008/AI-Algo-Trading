"""
Alpaca broker implementation for paper trading
"""

import asyncio
import aiohttp
import websocket
import json
import logging
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timezone
import pytz

from alpaca_trade_api import StreamConn, REST
import pandas as pd

from .base import (
    BaseBroker, BrokerError, BrokerConnectionError, OrderError,
    InsufficientFundsError, RateLimitError, AuthenticationError,
    BrokerAPIError, OrderDetails, OrderResponse, OrderStatus,
    TransactionType, OrderType, ProductType, Exchange,
    Position, Balance, MarketData, Holding, OrderBookEntry
)


class AlpacaBroker(BaseBroker):
    """
    Alpaca broker implementation for paper trading and testing

    Provides paper trading environment with realistic market simulation.
    Uses Alpaca's API with proper error handling and retry mechanisms.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

        self.api_key = config.get('api_key', '')
        self.secret_key = config.get('secret_key', '')
        self.base_url = config.get('base_url', 'https://paper-api.alpaca.markets')
        self.data_url = config.get('data_url', 'https://data.alpaca.markets')
        self.paper_trading = config.get('paper_trading', True)
        self.rate_limit = config.get('rate_limit', 200)

        # Indian market timezone
        self.india_tz = pytz.timezone('Asia/Kolkata')
        self.est_tz = pytz.timezone('US/Eastern')

        # Initialize Alpaca REST client
        self.rest_client = None
        self.stream_conn = None
        self._websocket = None

        # Indian symbol mapping
        self.indian_symbol_mapping = {
            'RELIANCE': 'RELI',  # Map Indian stocks to Alpaca symbols
            'TCS': 'TCS',
            'HDFC': 'HDB',
            'INFY': 'INFY',
            'HINDUNILVR': 'HINDUNILVR.NS',
            'SBIN': 'SBIN.NS',
            'BAJFINANCE': 'BAJFINANCE.NS',
            # Add more mappings as needed
        }

        self.logger = logging.getLogger(__name__)

    async def connect(self) -> bool:
        """
        Establish connection with Alpaca API
        """
        try:
            # Initialize REST client
            self.rest_client = REST(
                key_id=self.api_key,
                secret_key=self.secret_key,
                base_url=self.base_url,
                api_version='v2'
            )

            # Initialize stream connection
            self.stream_conn = StreamConn(
                key_id=self.api_key,
                secret_key=self.secret_key,
                base_url=self.data_url,
                data_stream='polygon' if not self.paper_trading else 'alpacadatav1'
            )

            # Test connection with account info
            account = await self._run_async(self.rest_client.get_account)
            if not account:
                raise AuthenticationError("Failed to authenticate with Alpaca")

            self.is_connected = True
            self.last_ping_time = datetime.now()

            self.logger.info("Successfully connected to Alpaca API")
            return True

        except Exception as e:
            self.logger.error(f"Failed to connect to Alpaca: {str(e)}")
            raise BrokerConnectionError(f"Alpaca connection failed: {str(e)}")

    async def disconnect(self) -> bool:
        """
        Cleanly disconnect from Alpaca API
        """
        try:
            if self.stream_conn:
                await self._run_async(self.stream_conn.disconnect)

            self.is_connected = False
            self.rest_client = None
            self.stream_conn = None

            self.logger.info("Successfully disconnected from Alpaca API")
            return True

        except Exception as e:
            self.logger.error(f"Error disconnecting from Alpaca: {str(e)}")
            return False

    async def get_balance(self) -> Balance:
        """
        Get account balance and margin information
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            account = await self._run_async(self.rest_client.get_account)

            return Balance(
                net_balance=float(account.equity),
                available_balance=float(account.buying_power),
                used_margin=float(account.buying_power - account.cash),
                opening_balance=float(account.last_equity),
                closing_balance=float(account.equity),
                pnl=float(account.equity) - float(account.last_equity),
                adhoc_margin=0.0,  # Alpaca doesn't provide this directly
                collateral=float(account.cash),
                credit=0.0,
                debit=0.0
            )

        except Exception as e:
            self.logger.error(f"Failed to get balance: {str(e)}")
            raise BrokerAPIError(f"Failed to get balance: {str(e)}")

    async def get_positions(self) -> List[Position]:
        """
        Get all open positions
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            positions = await self._run_async(self.rest_client.list_positions)
            alpaca_positions = []

            for pos in positions:
                # Convert Alpaca position to our format
                alpaca_positions.append(Position(
                    symbol=pos.symbol,
                    quantity=int(pos.qty),
                    average_price=float(pos.avg_entry_price),
                    current_price=float(pos.current_price),
                    unrealized_pnl=float(pos.unrealized_pl),
                    realized_pnl=float(pos.realized_pl) if hasattr(pos, 'realized_pl') else 0.0,
                    product=ProductType.INTRADAY if pos.side == 'long' else ProductType.INTRADAY,
                    exchange=Exchange.NSE,
                    entry_time=datetime.strptime(pos.created_at, '%Y-%m-%dT%H:%M:%S.%fZ'),
                    stop_loss=None,  # Alpaca doesn't track stop losses directly
                    take_profit=None
                ))

            return alpaca_positions

        except Exception as e:
            self.logger.error(f"Failed to get positions: {str(e)}")
            raise BrokerAPIError(f"Failed to get positions: {str(e)}")

    async def place_order(self, order: OrderDetails) -> OrderResponse:
        """
        Place a new order
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        # Check rate limits
        if not self._check_rate_limit('place_order', max_calls=self.rate_limit):
            raise RateLimitError("Rate limit exceeded for order placement")

        try:
            # Convert order to Alpaca format
            alpaca_order = await self._convert_order_to_alpaca(order)

            # Place the order
            placed_order = await self._run_async(
                self.rest_client.submit_order,
                **alpaca_order
            )

            # Convert response back to our format
            return await self._convert_alpaca_order_response(placed_order, order)

        except Exception as e:
            error_msg = f"Failed to place order for {order.symbol}: {str(e)}"
            self.logger.error(error_msg)

            if "insufficient" in str(e).lower():
                raise InsufficientFundsError(error_msg)
            elif "rejected" in str(e).lower():
                raise OrderError(error_msg)
            else:
                raise BrokerAPIError(error_msg)

    async def cancel_order(self, order_id: str) -> bool:
        """
        Cancel a pending order
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            await self._run_async(self.rest_client.cancel_order, order_id)
            return True

        except Exception as e:
            self.logger.error(f"Failed to cancel order {order_id}: {str(e)}")
            return False

    async def modify_order(self, order_id: str, modifications: Dict[str, Any]) -> OrderResponse:
        """
        Modify an existing order
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            # Cancel original order and place new one
            cancelled = await self.cancel_order(order_id)
            if not cancelled:
                raise OrderError(f"Failed to cancel order {order_id} for modification")

            # Place modified order
            order_details = OrderDetails(**modifications)
            return await self.place_order(order_details)

        except Exception as e:
            self.logger.error(f"Failed to modify order {order_id}: {str(e)}")
            raise OrderError(f"Failed to modify order: {str(e)}")

    async def get_order_status(self, order_id: str) -> OrderResponse:
        """
        Get order execution status
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            order = await self._run_async(self.rest_client.get_order, order_id)
            return await self._convert_alpaca_order_status(order)

        except Exception as e:
            self.logger.error(f"Failed to get order status for {order_id}: {str(e)}")
            raise BrokerAPIError(f"Failed to get order status: {str(e)}")

    async def get_order_book(self) -> List[OrderBookEntry]:
        """
        Get order book (pending orders)
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            orders = await self._run_async(self.rest_client.list_orders, status='open')
            order_book = []

            for order in orders:
                order_book.append(OrderBookEntry(
                    order_id=order.id,
                    symbol=order.symbol,
                    quantity=int(order.qty),
                    remaining_quantity=int(order.qty) - int(order.filled_qty),
                    price=float(order.limit_price) if order.limit_price else None,
                    trigger_price=float(order.stop_price) if order.stop_price else None,
                    order_type=OrderType(order.order_type.upper()),
                    transaction_type=TransactionType(order.side.upper()),
                    status=OrderStatus(order.status.upper()),
                    product=ProductType.INTRADAY,
                    exchange=Exchange.NSE,
                    placed_at=datetime.strptime(order.created_at, '%Y-%m-%dT%H:%M:%S.%fZ'),
                    updated_at=datetime.strptime(order.updated_at, '%Y-%m-%dT%H:%M:%S.%fZ')
                ))

            return order_book

        except Exception as e:
            self.logger.error(f"Failed to get order book: {str(e)}")
            raise BrokerAPIError(f"Failed to get order book: {str(e)}")

    async def get_market_data(self, symbols: List[str]) -> List[MarketData]:
        """
        Fetch real-time market data for given symbols
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            # Map Indian symbols to Alpaca symbols
            alpaca_symbols = [self._map_symbol_to_alpaca(sym) for sym in symbols]

            # Get latest trades
            quotes = {}
            for symbol in alpaca_symbols:
                try:
                    quote = await self._run_async(self.rest_client.get_latest_quote, symbol)
                    quotes[symbol] = quote
                except:
                    continue

            market_data = []
            for original_symbol, alpaca_symbol in zip(symbols, alpaca_symbols):
                if alpaca_symbol in quotes:
                    quote = quotes[alpaca_symbol]
                    market_data.append(MarketData(
                        symbol=original_symbol,
                        last_price=float(quote.ap),  # Ask price as last price
                        bid_price=float(quote.bp),
                        ask_price=float(quote.ap),
                        bid_quantity=int(quote.bs),
                        ask_quantity=int(quote.asize),
                        volume=0,  # Alpaca doesn't provide volume in quotes
                        open_price=0.0,
                        high_price=0.0,
                        low_price=0.0,
                        close_price=0.0,
                        vwap=None,
                        exchange=Exchange.NSE
                    ))
                else:
                    # Create dummy data if quote not available
                    market_data.append(MarketData(
                        symbol=original_symbol,
                        last_price=0.0,
                        bid_price=0.0,
                        ask_price=0.0,
                        bid_quantity=0,
                        ask_quantity=0,
                        volume=0,
                        open_price=0.0,
                        high_price=0.0,
                        low_price=0.0,
                        close_price=0.0,
                        vwap=None,
                        exchange=Exchange.NSE
                    ))

            return market_data

        except Exception as e:
            self.logger.error(f"Failed to get market data: {str(e)}")
            raise BrokerAPIError(f"Failed to get market data: {str(e)}")

    async def get_holdings(self) -> List[Holding]:
        """
        Get portfolio holdings (delivery positions)
        """
        # Alpaca paper trading doesn't distinguish between holdings and positions
        # Return positions as holdings
        positions = await self.get_positions()
        holdings = []

        for pos in positions:
            holdings.append(Holding(
                symbol=pos.symbol,
                quantity=pos.quantity,
                average_price=pos.average_price,
                current_price=pos.current_price,
                pnl=pos.unrealized_pnl,
                product=ProductType.DELIVERY,
                exchange=pos.exchange
            ))

        return holdings

    async def stream_market_data(self, symbols: List[str], callback: Callable[[MarketData], None]) -> None:
        """
        Stream real-time market data
        """
        if not self.is_connected:
            raise BrokerConnectionError("Not connected to Alpaca")

        try:
            alpaca_symbols = [self._map_symbol_to_alpaca(sym) for sym in symbols]

            @self.stream_conn.on(r'^AM$')
            async def on_minute_bar(conn, channel, bar):
                try:
                    # Convert Alpaca bar to our format
                    original_symbol = self._map_alpaca_to_symbol(bar.symbol)
                    market_data = MarketData(
                        symbol=original_symbol,
                        last_price=float(bar.close),
                        bid_price=0.0,
                        ask_price=0.0,
                        bid_quantity=0,
                        ask_quantity=0,
                        volume=int(bar.volume),
                        open_price=float(bar.open),
                        high_price=float(bar.high),
                        low_price=float(bar.low),
                        close_price=float(bar.close),
                        timestamp=datetime.fromtimestamp(bar.start.timestamp()),
                        exchange=Exchange.NSE
                    )
                    callback(market_data)
                except Exception as e:
                    self.logger.error(f"Error processing streaming data: {str(e)}")

            # Subscribe to data streams
            await self._run_async(
                self.stream_conn.subscribe,
                channels=[f'AM.{symbol}' for symbol in alpaca_symbols]
            )

            # Start streaming
            self.stream_conn.run()

        except Exception as e:
            self.logger.error(f"Failed to stream market data: {str(e)}")
            raise BrokerConnectionError(f"Failed to stream data: {str(e)}")

    async def _convert_order_to_alpaca(self, order: OrderDetails) -> Dict[str, Any]:
        """Convert our order format to Alpaca API format"""
        alpaca_symbol = self._map_symbol_to_alpaca(order.symbol)

        alpaca_order = {
            'symbol': alpaca_symbol,
            'qty': order.quantity,
            'side': order.transaction_type.value.lower(),
            'type': order.order_type.value.lower(),
            'time_in_force': 'day'
        }

        # Add price for limit orders
        if order.order_type == OrderType.LIMIT and order.price:
            alpaca_order['limit_price'] = order.price

        # Add stop price for stop orders
        if order.order_type in [OrderType.STOP_LOSS, OrderType.STOP_LIMIT] and order.trigger_price:
            alpaca_order['stop_price'] = order.trigger_price

        return alpaca_order

    async def _convert_alpaca_order_response(self, alpaca_order: Any, original_order: OrderDetails) -> OrderResponse:
        """Convert Alpaca order response to our format"""
        return OrderResponse(
            order_id=alpaca_order.id,
            status=OrderStatus(alpaca_order.status.upper()),
            symbol=original_order.symbol,
            quantity=original_order.quantity,
            filled_quantity=int(alpaca_order.filled_qty),
            average_price=float(alpaca_order.filled_avg_price) if alpaca_order.filled_avg_price else None,
            timestamp=datetime.now(),
            exchange_order_id=alpaca_order.id
        )

    async def _convert_alpaca_order_status(self, alpaca_order: Any) -> OrderResponse:
        """Convert Alpaca order status to our format"""
        return OrderResponse(
            order_id=alpaca_order.id,
            status=OrderStatus(alpaca_order.status.upper()),
            symbol=alpaca_order.symbol,
            quantity=int(alpaca_order.qty),
            filled_quantity=int(alpaca_order.filled_qty),
            average_price=float(alpaca_order.filled_avg_price) if alpaca_order.filled_avg_price else None,
            timestamp=datetime.strptime(alpaca_order.updated_at, '%Y-%m-%dT%H:%M:%S.%fZ'),
            exchange_order_id=alpaca_order.id
        )

    def _map_symbol_to_alpaca(self, symbol: str) -> str:
        """Map Indian symbols to Alpaca symbols"""
        return self.indian_symbol_mapping.get(symbol, symbol)

    def _map_alpaca_to_symbol(self, alpaca_symbol: str) -> str:
        """Map Alpaca symbols back to Indian symbols"""
        for indian_symbol, alpaca_mapped in self.indian_symbol_mapping.items():
            if alpaca_mapped == alpaca_symbol:
                return indian_symbol
        return alpaca_symbol

    async def _run_async(self, func, *args, **kwargs):
        """Run synchronous function asynchronously"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, func, *args, **kwargs)