"""
Order manager for execution and tracking
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Set
from dataclasses import dataclass, field
from enum import Enum
import json
import uuid

from ..brokers import (
    BaseBroker, OrderDetails, OrderResponse, OrderStatus,
    OrderType, TransactionType, ProductType, Exchange,
    BrokerError, InsufficientFundsError, RateLimitError
)


class OrderState(Enum):
    """Order states in our system"""
    INITIATED = "INITIATED"
    VALIDATED = "VALIDATED"
    SUBMITTED = "SUBMITTED"
    PENDING = "PENDING"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"


@dataclass
class ExecutionMetrics:
    """Order execution metrics"""
    total_orders: int = 0
    successful_orders: int = 0
    failed_orders: int = 0
    rejected_orders: int = 0

    # Performance metrics
    avg_execution_time: float = 0.0
    avg_slippage: float = 0.0
    fill_rate: float = 0.0

    # Slippage breakdown
    positive_slippage: float = 0.0
    negative_slippage: float = 0.0
    max_slippage: float = 0.0
    min_slippage: float = 0.0

    # Execution quality
    partial_fills: int = 0
    rejections: int = 0
    timeouts: int = 0

    def calculate_fill_rate(self) -> float:
        """Calculate order fill rate"""
        if self.total_orders == 0:
            return 0.0
        return self.successful_orders / self.total_orders

    def calculate_avg_execution_time(self, execution_times: List[float]) -> float:
        """Calculate average execution time"""
        if not execution_times:
            return 0.0
        return sum(execution_times) / len(execution_times)

    def update_metrics(self, order_result: Dict[str, Any]) -> None:
        """Update metrics with order result"""
        self.total_orders += 1

        if order_result.get('success', False):
            self.successful_orders += 1

            # Update execution time
            exec_time = order_result.get('execution_time', 0.0)
            if exec_time > 0:
                if self.avg_execution_time == 0.0:
                    self.avg_execution_time = exec_time
                else:
                    self.avg_execution_time = (self.avg_execution_time + exec_time) / 2

            # Update slippage
            slippage = order_result.get('slippage', 0.0)
            if slippage != 0.0:
                if self.avg_slippage == 0.0:
                    self.avg_slippage = slippage
                else:
                    self.avg_slippage = (self.avg_slippage + slippage) / 2

                # Track positive/negative slippage
                if slippage > 0:
                    self.positive_slippage = max(self.positive_slippage, slippage)
                else:
                    self.negative_slippage = min(self.negative_slippage, slippage)

                self.max_slippage = max(self.max_slippage, slippage)
                self.min_slippage = min(self.min_slippage, slippage)

            # Check partial fills
            if order_result.get('partial_fill', False):
                self.partial_fills += 1

        else:
            error_type = order_result.get('error_type', 'FAILED')
            if error_type == 'REJECTED':
                self.rejected_orders += 1
                self.rejected_orders += 1
            elif error_type == 'TIMEOUT':
                self.timeouts += 1
            else:
                self.failed_orders += 1

        # Update fill rate
        self.fill_rate = self.calculate_fill_rate()


@dataclass
class OrderTracking:
    """Order tracking information"""
    order_id: str  # Our internal order ID
    broker_order_id: Optional[str] = None
    original_order: Optional[OrderDetails] = None
    broker_response: Optional[OrderResponse] = None
    current_state: OrderState = OrderState.INITIATED

    # Timing information
    created_at: datetime = field(default_factory=datetime.now)
    submitted_at: Optional[datetime] = None
    updated_at: datetime = field(default_factory=datetime.now)
    filled_at: Optional[datetime] = None

    # Execution information
    execution_time: float = 0.0  # Time to execution in seconds
    slippage: float = 0.0  # Price slippage in percentage
    filled_quantity: int = 0
    remaining_quantity: int = 0
    average_fill_price: float = 0.0

    # Error information
    error_message: Optional[str] = None
    error_type: Optional[str] = None
    retry_count: int = 0

    # Strategy information
    strategy_id: Optional[str] = None
    signal_id: Optional[str] = None

    # Validation information
    validated: bool = False
    validation_errors: List[str] = field(default_factory=list)

    # Callback information
    callbacks: List[Callable] = field(default_factory=list)

    def update_state(self, new_state: OrderState, message: Optional[str] = None) -> None:
        """Update order state and timestamp"""
        self.current_state = new_state
        self.updated_at = datetime.now()

        if new_state == OrderState.SUBMITTED:
            self.submitted_at = datetime.now()
        elif new_state == OrderState.FILLED:
            self.filled_at = datetime.now()
            self.execution_time = (self.filled_at - self.submitted_at).total_seconds() if self.submitted_at else 0.0

        if message:
            self.error_message = message

    def add_callback(self, callback: Callable) -> None:
        """Add callback for order state changes"""
        self.callbacks.append(callback)

    def trigger_callbacks(self) -> None:
        """Trigger all registered callbacks"""
        for callback in self.callbacks:
            try:
                callback(self)
            except Exception as e:
                logging.getLogger(__name__).error(f"Error in order callback: {str(e)}")


class OrderManager:
    """
    Manages order placement, tracking, and execution

    Handles:
    - Order validation and pre-trade checks
    - Order placement with retry logic
    - Order state tracking and updates
    - Performance metrics calculation
    - Slippage and execution quality monitoring
    - Order modification and cancellation
    - Callback management for order events
    """

    def __init__(self, broker: BaseBroker, execution_delay: float = 0.1):
        self.broker = broker
        self.execution_delay = execution_delay
        self.logger = logging.getLogger(__name__)

        # Order tracking
        self.active_orders: Dict[str, OrderTracking] = {}
        self.order_history: List[OrderTracking] = []
        self.strategy_orders: Dict[str, Set[str]] = {}  # strategy_id -> order_ids

        # Execution metrics
        self.execution_metrics = ExecutionMetrics()
        self.execution_times: List[float] = []

        # Configuration
        self.max_retry_attempts = 3
        self.retry_delay = 1.0  # seconds
        self.order_timeout = 300  # seconds (5 minutes)
        self.max_concurrent_orders = 50

        # Background tasks
        self.monitoring_task: Optional[asyncio.Task] = None
        self.cleanup_task: Optional[asyncio.Task] = None
        self.is_monitoring = False

        # Locks
        self.order_lock = asyncio.Lock()

        # Event callbacks
        self.on_order_submitted: List[Callable] = []
        self.on_order_filled: List[Callable] = []
        self.on_order_cancelled: List[Callable] = []
        self.on_order_rejected: List[Callable] = []

    async def initialize(self) -> bool:
        """Initialize order manager"""
        try:
            # Load existing orders from broker
            await self.load_pending_orders()

            # Start monitoring tasks
            await self.start_monitoring()

            self.logger.info("Order manager initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize order manager: {str(e)}")
            return False

    async def place_order(self, order: OrderDetails, strategy_id: Optional[str] = None,
                         signal_id: Optional[str] = None, callbacks: Optional[List[Callable]] = None) -> Optional[OrderResponse]:
        """
        Place a new order with full tracking and retry logic

        Args:
            order: Order details to place
            strategy_id: ID of the strategy generating the order
            signal_id: ID of the signal that generated the order
            callbacks: List of callbacks to call on order events

        Returns:
            OrderResponse if successful, None otherwise
        """
        if not self.broker.is_connected:
            self.logger.error("Cannot place order - broker not connected")
            return None

        # Check concurrent order limit
        if len(self.active_orders) >= self.max_concurrent_orders:
            self.logger.warning(f"Concurrent order limit reached ({self.max_concurrent_orders})")
            return None

        # Generate internal order ID
        internal_order_id = str(uuid.uuid4())

        # Create order tracking
        order_tracking = OrderTracking(
            order_id=internal_order_id,
            original_order=order,
            strategy_id=strategy_id,
            signal_id=signal_id,
            remaining_quantity=order.quantity
        )

        # Add callbacks if provided
        if callbacks:
            for callback in callbacks:
                order_tracking.add_callback(callback)

        # Add to active orders
        async with self.order_lock:
            self.active_orders[internal_order_id] = order_tracking

            # Track by strategy
            if strategy_id:
                if strategy_id not in self.strategy_orders:
                    self.strategy_orders[strategy_id] = set()
                self.strategy_orders[strategy_id].add(internal_order_id)

        # Validate order
        order_tracking.update_state(OrderState.VALIDATED)
        if not await self.validate_order(order_tracking):
            order_tracking.update_state(OrderState.REJECTED, "Order validation failed")
            return None

        try:
            # Add execution delay if configured
            if self.execution_delay > 0:
                await asyncio.sleep(self.execution_delay)

            # Submit order to broker
            start_time = time.time()
            broker_response = await self.submit_order_with_retry(order_tracking)
            execution_time = time.time() - start_time

            if broker_response:
                # Update order tracking
                order_tracking.broker_order_id = broker_response.order_id
                order_tracking.broker_response = broker_response
                order_tracking.execution_time = execution_time
                order_tracking.update_state(OrderState.SUBMITTED)

                # Calculate slippage
                if order.order_type == OrderType.LIMIT and order.price:
                    expected_price = order.price
                    actual_price = broker_response.average_price
                    if actual_price and expected_price:
                        slippage = ((actual_price - expected_price) / expected_price) * 100
                        order_tracking.slippage = slippage

                # Update execution metrics
                self.execution_metrics.update_metrics({
                    'success': True,
                    'execution_time': execution_time,
                    'slippage': order_tracking.slippage
                })

                # Log success
                self.logger.info(f"Order placed successfully: {broker_response.order_id} (ID: {internal_order_id})")

                # Trigger callbacks
                order_tracking.trigger_callbacks()

                # Trigger global callbacks
                for callback in self.on_order_submitted:
                    try:
                        callback(order_tracking, broker_response)
                    except Exception as e:
                        self.logger.error(f"Error in submitted callback: {str(e)}")

                return broker_response
            else:
                # Handle submission failure
                order_tracking.update_state(OrderState.FAILED, "Order submission failed")
                self.execution_metrics.update_metrics({'success': False, 'error_type': 'FAILED'})

                # Remove from active orders
                await self.remove_active_order(internal_order_id)

                return None

        except Exception as e:
            self.logger.error(f"Error placing order {internal_order_id}: {str(e)}")
            order_tracking.update_state(OrderState.FAILED, str(e))
            self.execution_metrics.update_metrics({'success': False, 'error_type': 'FAILED'})

            # Remove from active orders
            await self.remove_active_order(internal_order_id)

            return None

    async def cancel_order(self, order_id: str, reason: Optional[str] = None) -> bool:
        """
        Cancel an active order

        Args:
            order_id: Internal order ID to cancel
            reason: Reason for cancellation

        Returns:
            bool: True if cancellation successful
        """
        async with self.order_lock:
            if order_id not in self.active_orders:
                self.logger.warning(f"Order {order_id} not found in active orders")
                return False

            order_tracking = self.active_orders[order_id]

        try:
            # Check if order can be cancelled
            if order_tracking.current_state not in [OrderState.SUBMITTED, OrderState.PENDING, OrderState.PARTIAL_FILLED]:
                self.logger.warning(f"Cannot cancel order {order_id} in state {order_tracking.current_state}")
                return False

            # Cancel with broker
            if order_tracking.broker_order_id:
                success = await self.broker.cancel_order(order_tracking.broker_order_id)

                if success:
                    order_tracking.update_state(OrderState.CANCELLED, reason or "User requested cancellation")

                    # Update metrics
                    self.execution_metrics.update_metrics({
                        'success': True,
                        'error_type': 'CANCELLED'
                    })

                    # Remove from active orders
                    await self.remove_active_order(order_id)

                    # Trigger callbacks
                    order_tracking.trigger_callbacks()

                    # Trigger global callbacks
                    for callback in self.on_order_cancelled:
                        try:
                            callback(order_tracking)
                        except Exception as e:
                            self.logger.error(f"Error in cancelled callback: {str(e)}")

                    self.logger.info(f"Order {order_id} cancelled successfully")
                    return True
                else:
                    self.logger.error(f"Failed to cancel order {order_id}")
                    return False
            else:
                self.logger.warning(f"No broker order ID for order {order_id}")
                return False

        except Exception as e:
            self.logger.error(f"Error cancelling order {order_id}: {str(e)}")
            return False

    async def modify_order(self, order_id: str, modifications: Dict[str, Any]) -> Optional[OrderResponse]:
        """
        Modify an existing order

        Args:
            order_id: Internal order ID to modify
            modifications: Order modifications

        Returns:
            OrderResponse for the new order if successful
        """
        async with self.order_lock:
            if order_id not in self.active_orders:
                self.logger.warning(f"Order {order_id} not found in active orders")
                return None

            order_tracking = self.active_orders[order_id]

        try:
            # Cancel original order
            cancelled = await self.cancel_order(order_id, "Order modification")

            if not cancelled:
                return None

            # Create modified order details
            if order_tracking.original_order:
                modified_order = order_tracking.original_order

                # Apply modifications
                for key, value in modifications.items():
                    if hasattr(modified_order, key):
                        setattr(modified_order, key, value)

                # Place new order
                new_order_response = await self.place_order(
                    modified_order,
                    strategy_id=order_tracking.strategy_id,
                    signal_id=f"{order_tracking.signal_id}_modified"
                )

                return new_order_response

            return None

        except Exception as e:
            self.logger.error(f"Error modifying order {order_id}: {str(e)}")
            return None

    async def get_order_status(self, order_id: str) -> Optional[OrderTracking]:
        """
        Get current order status

        Args:
            order_id: Internal order ID

        Returns:
            OrderTracking with current status
        """
        async with self.order_lock:
            return self.active_orders.get(order_id)

    async def get_orders_by_strategy(self, strategy_id: str) -> List[OrderTracking]:
        """
        Get all orders for a specific strategy

        Args:
            strategy_id: Strategy ID

        Returns:
            List of OrderTracking for the strategy
        """
        async with self.order_lock:
            strategy_order_ids = self.strategy_orders.get(strategy_id, set())
            return [self.active_orders[oid] for oid in strategy_order_ids if oid in self.active_orders]

    async def cancel_strategy_orders(self, strategy_id: str, reason: Optional[str] = None) -> int:
        """
        Cancel all orders for a specific strategy

        Args:
            strategy_id: Strategy ID
            reason: Reason for cancellation

        Returns:
            Number of orders cancelled
        """
        strategy_orders = await self.get_orders_by_strategy(strategy_id)
        cancelled_count = 0

        for order_tracking in strategy_orders:
            success = await self.cancel_order(order_tracking.order_id, reason or f"Strategy {strategy_id} stopped")
            if success:
                cancelled_count += 1

        self.logger.info(f"Cancelled {cancelled_count} orders for strategy {strategy_id}")
        return cancelled_count

    async def cancel_all_orders(self, reason: Optional[str] = None) -> int:
        """
        Cancel all active orders

        Args:
            reason: Reason for cancellation

        Returns:
            Number of orders cancelled
        """
        async with self.order_lock:
            order_ids = list(self.active_orders.keys())

        cancelled_count = 0
        for order_id in order_ids:
            success = await self.cancel_order(order_id, reason or "Cancel all orders")
            if success:
                cancelled_count += 1

        self.logger.info(f"Cancelled {cancelled_count} orders total")
        return cancelled_count

    async def load_pending_orders(self) -> None:
        """Load pending orders from broker"""
        try:
            broker_orders = await self.broker.get_order_book()

            for broker_order in broker_orders:
                # Create internal tracking for pending broker orders
                internal_order_id = str(uuid.uuid4())

                order_tracking = OrderTracking(
                    order_id=internal_order_id,
                    broker_order_id=broker_order.order_id,
                    current_state=OrderState.PENDING
                )

                # Set order details from broker order
                if hasattr(broker_order, 'symbol'):
                    from ..brokers.base import OrderDetails
                    order_tracking.original_order = OrderDetails(
                        symbol=broker_order.symbol,
                        quantity=broker_order.quantity,
                        order_type=broker_order.order_type,
                        transaction_type=broker_order.transaction_type,
                        price=broker_order.price,
                        trigger_price=broker_order.trigger_price,
                        product=broker_order.product,
                        exchange=broker_order.exchange
                    )

                # Add to active orders
                async with self.order_lock:
                    self.active_orders[internal_order_id] = order_tracking

            self.logger.info(f"Loaded {len(broker_orders)} pending orders from broker")

        except Exception as e:
            self.logger.error(f"Error loading pending orders: {str(e)}")

    async def validate_order(self, order_tracking: OrderTracking) -> bool:
        """
        Validate order before submission

        Args:
            order_tracking: Order to validate

        Returns:
            bool: True if order is valid
        """
        if not order_tracking.original_order:
            order_tracking.validation_errors.append("No order details provided")
            return False

        order = order_tracking.original_order

        # Basic validation
        if not order.symbol:
            order_tracking.validation_errors.append("Symbol is required")
            return False

        if order.quantity <= 0:
            order_tracking.validation_errors.append("Quantity must be positive")
            return False

        if order.order_type == OrderType.LIMIT and not order.price:
            order_tracking.validation_errors.append("Price is required for limit orders")
            return False

        if order.order_type in [OrderType.STOP_LOSS, OrderType.STOP_LIMIT] and not order.trigger_price:
            order_tracking.validation_errors.append("Trigger price is required for stop orders")
            return False

        # Broker-specific validation
        try:
            # Validate symbol with broker
            symbol_valid = await self.broker.validate_symbol(order.symbol, order.exchange)
            if not symbol_valid:
                order_tracking.validation_errors.append(f"Symbol {order.symbol} not valid for exchange {order.exchange}")
                return False

            # Check balance for BUY orders
            if order.transaction_type == TransactionType.BUY:
                balance = await self.broker.get_balance()
                required_margin = order.quantity * (order.price or 1000)  # Rough estimate

                if required_margin > balance.available_balance:
                    order_tracking.validation_errors.append(f"Insufficient funds: required {required_margin}, available {balance.available_balance}")
                    return False

        except Exception as e:
            order_tracking.validation_errors.append(f"Broker validation error: {str(e)}")
            return False

        order_tracking.validated = True
        return True

    async def submit_order_with_retry(self, order_tracking: OrderTracking) -> Optional[OrderResponse]:
        """
        Submit order with retry logic

        Args:
            order_tracking: Order to submit

        Returns:
            OrderResponse if successful
        """
        if not order_tracking.original_order:
            return None

        order = order_tracking.original_order

        for attempt in range(self.max_retry_attempts):
            try:
                # Submit order
                response = await self.broker.place_order(order)

                if response:
                    order_tracking.retry_count = attempt
                    return response
                else:
                    self.logger.warning(f"Order submission returned None (attempt {attempt + 1})")

            except InsufficientFundsError as e:
                self.logger.error(f"Insufficient funds for order: {str(e)}")
                order_tracking.error_type = "INSUFFICIENT_FUNDS"
                raise  # Don't retry insufficient funds

            except RateLimitError as e:
                self.logger.warning(f"Rate limit hit, waiting to retry: {str(e)}")
                await asyncio.sleep(self.retry_delay * (2 ** attempt))  # Exponential backoff

            except BrokerError as e:
                self.logger.warning(f"Broker error submitting order (attempt {attempt + 1}): {str(e)}")

                if attempt < self.max_retry_attempts - 1:
                    await asyncio.sleep(self.retry_delay * (2 ** attempt))
                else:
                    order_tracking.error_type = "BROKER_ERROR"
                    order_tracking.error_message = str(e)
                    raise
            except Exception as e:
                self.logger.error(f"Unexpected error submitting order: {str(e)}")
                order_tracking.error_type = "UNKNOWN_ERROR"
                order_tracking.error_message = str(e)
                raise

        return None

    async def update_order_status(self, broker_order_id: str) -> Optional[OrderTracking]:
        """
        Update order status from broker

        Args:
            broker_order_id: Broker order ID to update

        Returns:
            Updated OrderTracking if found
        """
        try:
            # Find our internal order
            internal_order_id = None
            order_tracking = None

            async with self.order_lock:
                for oid, tracking in self.active_orders.items():
                    if tracking.broker_order_id == broker_order_id:
                        internal_order_id = oid
                        order_tracking = tracking
                        break

            if not order_tracking:
                self.logger.warning(f"Order with broker ID {broker_order_id} not found")
                return None

            # Get current status from broker
            broker_response = await self.broker.get_order_status(broker_order_id)

            if broker_response:
                # Update order tracking
                order_tracking.broker_response = broker_response
                order_tracking.filled_quantity = broker_response.filled_quantity
                order_tracking.remaining_quantity = order_tracking.original_order.quantity - broker_response.filled_quantity
                order_tracking.average_fill_price = broker_response.average_price or 0.0

                # Update state based on broker status
                if broker_response.status == OrderStatus.FILLED:
                    old_state = order_tracking.current_state
                    order_tracking.update_state(OrderState.FILLED)

                    # Update metrics if this is a new fill
                    if old_state != OrderState.FILLED:
                        self.execution_metrics.update_metrics({
                            'success': True,
                            'partial_fill': broker_response.filled_quantity < order_tracking.original_order.quantity
                        })

                        # Move to history
                        await self.move_to_history(internal_order_id)

                        # Trigger callbacks
                        order_tracking.trigger_callbacks()

                        # Trigger global callbacks
                        for callback in self.on_order_filled:
                            try:
                                callback(order_tracking)
                            except Exception as e:
                                self.logger.error(f"Error in filled callback: {str(e)}")

                elif broker_response.status == OrderStatus.CANCELLED:
                    order_tracking.update_state(OrderState.CANCELLED)
                    await self.move_to_history(internal_order_id)
                    order_tracking.trigger_callbacks()

                    for callback in self.on_order_cancelled:
                        try:
                            callback(order_tracking)
                        except Exception as e:
                            self.logger.error(f"Error in cancelled callback: {str(e)}")

                elif broker_response.status == OrderStatus.REJECTED:
                    order_tracking.update_state(OrderState.REJECTED, "Order rejected by broker")
                    order_tracking.error_type = "REJECTED"
                    await self.move_to_history(internal_order_id)
                    order_tracking.trigger_callbacks()

                    for callback in self.on_order_rejected:
                        try:
                            callback(order_tracking)
                        except Exception as e:
                            self.logger.error(f"Error in rejected callback: {str(e)}")

                elif broker_response.status == OrderStatus.PARTIAL_FILLED:
                    order_tracking.update_state(OrderState.PARTIAL_FILLED)

                return order_tracking

        except Exception as e:
            self.logger.error(f"Error updating order status for {broker_order_id}: {str(e)}")

        return None

    async def remove_active_order(self, order_id: str) -> None:
        """Remove order from active tracking"""
        async with self.order_lock:
            if order_id in self.active_orders:
                order_tracking = self.active_orders.pop(order_id)

                # Remove from strategy tracking
                if order_tracking.strategy_id and order_tracking.strategy_id in self.strategy_orders:
                    self.strategy_orders[order_tracking.strategy_id].discard(order_id)
                    if not self.strategy_orders[order_tracking.strategy_id]:
                        del self.strategy_orders[order_tracking.strategy_id]

    async def move_to_history(self, order_id: str) -> None:
        """Move order to history"""
        async with self.order_lock:
            if order_id in self.active_orders:
                order_tracking = self.active_orders.pop(order_id)
                self.order_history.append(order_tracking)

    async def start_monitoring(self) -> None:
        """Start background monitoring tasks"""
        if self.is_monitoring:
            return

        self.is_monitoring = True
        self.monitoring_task = asyncio.create_task(self.monitor_active_orders())
        self.cleanup_task = asyncio.create_task(self.cleanup_completed_orders())

        self.logger.info("Order monitoring started")

    async def stop_monitoring(self) -> None:
        """Stop background monitoring tasks"""
        self.is_monitoring = False

        if self.monitoring_task and not self.monitoring_task.done():
            self.monitoring_task.cancel()

        if self.cleanup_task and not self.cleanup_task.done():
            self.cleanup_task.cancel()

        self.logger.info("Order monitoring stopped")

    async def monitor_active_orders(self) -> None:
        """Monitor active orders and update status"""
        while self.is_monitoring:
            try:
                async with self.order_lock:
                    order_ids = list(self.active_orders.keys())

                for order_id in order_ids:
                    try:
                        # Check for orders that need status updates
                        order_tracking = self.active_orders.get(order_id)

                        if order_tracking and order_tracking.broker_order_id:
                            # Update status from broker
                            await self.update_order_status(order_tracking.broker_order_id)

                        # Check for timeout
                        if order_tracking:
                            time_elapsed = (datetime.now() - order_tracking.created_at).total_seconds()
                            if time_elapsed > self.order_timeout:
                                self.logger.warning(f"Order {order_id} timed out")
                                await self.cancel_order(order_id, "Order timeout")

                    except Exception as e:
                        self.logger.error(f"Error monitoring order {order_id}: {str(e)}")

                # Wait before next check
                await asyncio.sleep(10)  # Check every 10 seconds

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in order monitoring: {str(e)}")
                await asyncio.sleep(5)

    async def cleanup_completed_orders(self) -> None:
        """Cleanup completed orders from history"""
        while self.is_monitoring:
            try:
                # Keep only last 1000 orders in memory
                if len(self.order_history) > 1000:
                    async with self.order_lock:
                        self.order_history = self.order_history[-1000:]

                # Cleanup older than 7 days
                cutoff_date = datetime.now() - timedelta(days=7)

                async with self.order_lock:
                    self.order_history = [
                        order for order in self.order_history
                        if order.updated_at > cutoff_date
                    ]

                # Run cleanup every hour
                await asyncio.sleep(3600)

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in order cleanup: {str(e)}")
                await asyncio.sleep(300)

    def get_execution_metrics(self) -> ExecutionMetrics:
        """Get current execution metrics"""
        # Update fill rate
        self.execution_metrics.fill_rate = self.execution_metrics.calculate_fill_rate()

        # Update average execution time
        if self.execution_times:
            self.execution_metrics.avg_execution_time = self.execution_metrics.calculate_avg_execution_time(self.execution_times)

        return self.execution_metrics

    def get_active_orders_count(self) -> int:
        """Get number of active orders"""
        return len(self.active_orders)

    def get_strategy_orders_count(self, strategy_id: str) -> int:
        """Get number of orders for a strategy"""
        return len(self.strategy_orders.get(strategy_id, set()))

    def get_active_orders_summary(self) -> Dict[str, Any]:
        """Get summary of active orders"""
        summary = {
            'total_orders': len(self.active_orders),
            'by_state': {},
            'by_strategy': {},
            'by_symbol': {}
        }

        for order_tracking in self.active_orders.values():
            # Count by state
            state = order_tracking.current_state.value
            summary['by_state'][state] = summary['by_state'].get(state, 0) + 1

            # Count by strategy
            if order_tracking.strategy_id:
                strategy = order_tracking.strategy_id
                summary['by_strategy'][strategy] = summary['by_strategy'].get(strategy, 0) + 1

            # Count by symbol
            if order_tracking.original_order:
                symbol = order_tracking.original_order.symbol
                summary['by_symbol'][symbol] = summary['by_symbol'].get(symbol, 0) + 1

        return summary

    def __repr__(self) -> str:
        return f"OrderManager(active_orders={len(self.active_orders)}, broker={self.broker.__class__.__name__})"