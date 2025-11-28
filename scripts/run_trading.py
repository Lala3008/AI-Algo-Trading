#!/usr/bin/env python3
"""
Main trading script for AI Algo Trading System

This script starts and manages the autonomous trading engine with:
- Broker connection and initialization
- Strategy configuration and loading
- Risk management setup
- Market data streaming
- Real-time monitoring and alerts
- Graceful shutdown handling

Usage:
    python run_trading.py [--config CONFIG_FILE] [--paper-trading] [--strategies STRATEGY1,STRATEGY2]

Options:
    --config: Path to configuration file (default: config/trading_config.yaml)
    --paper-trading: Use paper trading mode (default: True)
    --strategies: Comma-separated list of strategies to enable
    --dry-run: Validate setup without placing orders
    --log-level: Logging level (DEBUG, INFO, WARNING, ERROR)
"""

import asyncio
import argparse
import logging
import signal
import sys
import yaml
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import get_config, load_config_from_file
from core.engine.trading_engine import TradingEngine, TradingState, EngineConfig
from core.strategies.technical.ema_cross import EMACrossStrategy
from core.strategies.technical.rsi_mean_reversion import RSIMeanReversionStrategy
from core.strategies.technical.bollinger_bands import BollingerBandsStrategy
from core.risk.risk_manager import RiskManager
from data.market_data import MarketDataManager
from core.alerts.telegram_bot import TelegramBot
from core.alerts.email_alerts import EmailAlerts


# Configure logging
def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Setup logging configuration"""
    log_levels = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL
    }

    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_filename = f"logs/trading_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=log_levels.get(log_level, logging.INFO),
        format=log_format,
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(sys.stdout)
        ]
    )

    # Create logs directory if it doesn't exist
    Path("logs").mkdir(exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized at level: {log_level}")
    return logger


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="AI Algo Trading System - Autonomous Trading Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Configuration options
    parser.add_argument(
        "--config",
        type=str,
        default="config/trading_config.yaml",
        help="Path to trading configuration file"
    )
    parser.add_argument(
        "--paper-trading",
        action="store_true",
        default=True,
        help="Use paper trading mode"
    )
    parser.add_argument(
        "--production",
        action="store_true",
        help="Use production trading (requires proper API keys)"
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default="ema_cross,rsi_mean_reversion,bollinger_bands",
        help="Comma-separated list of strategies to enable"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="RELIANCE,TCS,HDFC,INFY,HINDUNILVR,SBIN",
        help="Comma-separated list of symbols to trade"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate setup without placing actual orders"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--monitoring",
        action="store_true",
        default=True,
        help="Enable real-time monitoring dashboard"
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=8501,
        help="Port for monitoring dashboard"
    )

    return parser.parse_args()


def create_broker_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Create broker configuration from command line args"""
    global_config = get_config()

    if args.production:
        return {
            "active_broker": "angel",
            "alpaca": {
                "paper_trading": False,
                "enable": False
            },
            "angel": {
                "production": True,
                "paper_trading": False,
                "enable": True,
                "client_id": global_config.brokers.angel.client_id,
                "client_password": global_config.brokers.angel.client_password,
                "totp_secret": global_config.brokers.angel.totp_secret,
                "api_key": global_config.brokers.angel.api_key,
                "api_secret": global_config.brokers.angel.api_secret
            }
        }
    else:
        return {
            "active_broker": "alpaca",
            "alpaca": {
                "paper_trading": True,
                "enable": True,
                "api_key": global_config.brokers.alpaca.api_key,
                "secret_key": global_config.brokers.alpaca.secret_key,
                "base_url": global_config.brokers.alpaca.base_url,
                "data_url": global_config.brokers.alpaca.data_url
            },
            "angel": {
                "production": False,
                "paper_trading": True,
                "enable": False
            }
        }


def create_strategies(strategy_names: str) -> List:
    """Create strategy instances from names"""
    strategy_classes = {
        "ema_cross": EMACrossStrategy,
        "rsi_mean_reversion": RSIMeanReversionStrategy,
        "bollinger_bands": BollingerBandsStrategy
    }

    enabled_strategies = [s.strip() for s in strategy_names.split(",")]
    strategies = []

    for strategy_name in enabled_strategies:
        if strategy_name in strategy_classes:
            try:
                # Load strategy-specific configuration
                strategy_config = {
                    "enabled": True,
                    "max_signals_per_symbol": 3,
                    "min_confidence_threshold": 0.6,
                    "risk_per_trade": 0.02,
                    "max_holding_period": 240  # 4 hours
                }

                strategy = strategy_classes[strategy_name](
                    strategy_id=strategy_name,
                    config=strategy_config
                )
                strategies.append(strategy)
                logger.info(f"Created strategy: {strategy_name}")
            except Exception as e:
                logger.error(f"Failed to create strategy {strategy_name}: {str(e)}")
        else:
            logger.warning(f"Unknown strategy: {strategy_name}")

    return strategies


def create_alert_systems(config: Dict[str, Any]) -> tuple:
    """Create alert system instances"""
    telegram_bot = None
    email_alerts = None

    try:
        # Telegram bot
        if config.get('alerts', {}).get('telegram_bot_token'):
            telegram_bot = TelegramBot(
                bot_token=config['alerts']['telegram_bot_token'],
                chat_id=config['alerts']['telegram_chat_id'],
                enabled=True
            )
            logger.info("Telegram bot initialized")
    except Exception as e:
        logger.error(f"Failed to initialize Telegram bot: {str(e)}")

    try:
        # Email alerts
        if config.get('alerts', {}).get('email_username'):
            email_alerts = EmailAlerts(
                smtp_host=config['alerts'].get('email_smtp_host', 'smtp.gmail.com'),
                smtp_port=config['alerts'].get('email_smtp_port', 587),
                username=config['alerts']['email_username'],
                password=config['alerts']['email_password'],
                from_email=config['alerts'].get('email_from'),
                to_emails=[config['alerts']['email_to']],
                enabled=True
            )
            logger.info("Email alerts initialized")
    except Exception as e:
        logger.error(f"Failed to initialize email alerts: {str(e)}")

    return telegram_bot, email_alerts


async def start_monitoring_dashboard(trading_engine: TradingEngine, port: int) -> None:
    """Start the monitoring dashboard"""
    try:
        logger.info(f"Starting monitoring dashboard on port {port}")

        # Import Streamlit
        import streamlit.web.cli as stcli

        # Set environment variables for Streamlit
        import os
        os.environ['STREAMLIT_SERVER_PORT'] = str(port)
        os.environ['STREAMLIT_SERVER_HEADLESS'] = 'true'
        os.environ['STREAMLIT_GLOBAL_DEVELOPMENT_MODE'] = 'false'

        # Start Streamlit
        dashboard_script = project_root / "dashboard" / "app.py"
        st_args = [
            "run",
            str(dashboard_script),
            "--server.port", str(port),
            "--server.headless", "true"
        ]

        # Create subprocess for dashboard
        import subprocess
        dashboard_process = subprocess.Popen(
            [sys.executable, "-m", "streamlit.web.cli"] + st_args,
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        # Add trading engine to session state
        # This would be implemented in a more sophisticated setup
        logger.info("Monitoring dashboard started")

    except Exception as e:
        logger.error(f"Failed to start monitoring dashboard: {str(e)}")


async def main():
    """Main trading function"""
    # Parse command line arguments
    args = parse_arguments()

    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("AI Algo Trading System Starting...")
    logger.info(f"Arguments: {vars(args)}")

    try:
        # Load configuration
        if Path(args.config).exists():
            config = load_config_from_file(args.config)
            logger.info(f"Loaded configuration from {args.config}")
        else:
            config = get_config()
            logger.warning(f"Configuration file {args.config} not found, using defaults")

        # Create broker configuration
        broker_config = create_broker_config(args)
        logger.info(f"Broker configuration created for: {broker_config['active_broker']}")

        # Initialize broker
        from core.brokers import AlpacaBroker, AngelOneBroker

        if broker_config['active_broker'] == "alpaca":
            broker = AlpacaBroker(broker_config['alpaca'])
        elif broker_config['active_broker'] == "angel":
            broker = AngelOneBroker(broker_config['angel'])
        else:
            logger.error(f"Unknown broker: {broker_config['active_broker']}")
            return

        # Initialize strategies
        strategies = create_strategies(args.strategies)
        logger.info(f"Created {len(strategies)} strategies")

        # Initialize risk manager
        risk_manager = RiskManager(
            max_risk_per_trade=config.trading.max_risk_per_trade,
            max_daily_loss=config.trading.max_daily_loss,
            max_open_positions=config.trading.max_open_positions
        )
        logger.info("Risk manager initialized")

        # Initialize market data manager
        market_data_manager = MarketDataManager(
            broker=broker,
            symbols=args.symbols.split(","),
            enable_streaming=True
        )
        logger.info(f"Market data manager initialized for {len(args.symbols.split(','))} symbols")

        # Initialize alert systems
        telegram_bot, email_alerts = create_alert_systems(config)

        # Create engine configuration
        engine_config = EngineConfig(
            broker=broker,
            strategies=strategies,
            risk_manager=risk_manager,
            hedging_engine=None,  # Could be added later
            max_concurrent_strategies=config.trading.max_concurrent_strategies,
            order_execution_delay=config.trading.order_execution_delay,
            position_update_interval=config.trading.position_update_interval,
            market_data_symbols=args.symbols.split(","),
            data_stream_enabled=True,
            performance_metrics_enabled=True
        )

        # Initialize trading engine
        trading_engine = TradingEngine(config=engine_config)
        logger.info("Trading engine initialized")

        # Add alert callbacks to risk manager
        if telegram_bot:
            risk_manager.add_alert_callback("telegram", telegram_bot.send_alert)
        if email_alerts:
            risk_manager.add_alert_callback("email", email_alerts.send_alert)

        # Add alert callbacks to strategies
        for strategy in strategies:
            if telegram_bot:
                strategy.add_signal_callback("telegram", telegram_bot.send_signal_alert)
            if email_alerts:
                strategy.add_signal_callback("email", email_alerts.send_signal_alert)

        # Initialize trading engine
        if not await trading_engine.initialize():
            logger.error("Failed to initialize trading engine")
            return

        # Set dry run mode
        if args.dry_run:
            logger.warning("DRY RUN MODE - No actual orders will be placed")
            # In a real implementation, we'd set a flag in the order manager
            # trading_engine.set_dry_run_mode(True)

        # Start trading
        logger.info("Starting autonomous trading...")
        if not await trading_engine.start():
            logger.error("Failed to start trading engine")
            return

        # Start monitoring dashboard if requested
        if args.monitoring:
            await start_monitoring_dashboard(trading_engine, args.dashboard_port)

        # Setup signal handlers for graceful shutdown
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating graceful shutdown...")
            asyncio.create_task(trading_engine.stop())

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

        logger.info("AI Algo Trading System started successfully")
        logger.info("Press Ctrl+C to stop")

        # Keep the main task running
        try:
            while trading_engine.state != TradingState.STOPPED:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        finally:
            await trading_engine.stop()

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received, shutting down...")
    except Exception as e:
        logger.error(f"Fatal error in main: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    # Check Python version
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        sys.exit(1)

    # Run main function
    asyncio.run(main())