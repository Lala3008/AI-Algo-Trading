"""
Main configuration settings for the AI Algo Trading System
"""

import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path
from datetime import time

from pydantic import BaseModel, Field


@dataclass
class TradingHours:
    """Trading hours configuration"""
    start: time = time(9, 15)
    end: time = time(15, 30)
    timezone: str = "Asia/Kolkata"


class TradingConfig(BaseModel):
    """Trading parameters configuration"""
    max_risk_per_trade: float = Field(default=0.02, ge=0.001, le=0.10)
    max_daily_loss: float = Field(default=0.05, ge=0.01, le=0.20)
    max_open_positions: int = Field(default=10, ge=1, le=50)
    sector_exposure_limit: float = Field(default=0.30, ge=0.10, le=0.50)
    max_overnight_exposure: float = Field(default=0.20, ge=0.05, le=0.40)
    trading_hours: TradingHours = TradingHours()
    initial_capital: float = Field(default=1000000.0, gt=0)
    commission_per_trade: float = Field(default=0.001, ge=0.0001, le=0.01)


class AlpacaConfig(BaseModel):
    """Alpaca broker configuration"""
    api_key: str = ""
    secret_key: str = ""
    base_url: str = "https://paper-api.alpaca.markets"
    data_url: str = "https://data.alpaca.markets"
    paper_trading: bool = True
    rate_limit: int = 200
    enable: bool = False


class AngelConfig(BaseModel):
    """Angel One broker configuration"""
    client_id: str = ""
    client_password: str = ""
    totp_secret: str = ""
    api_key: str = ""
    api_secret: str = ""
    production: bool = False
    paper_trading: bool = True
    reconnect_attempts: int = 3
    rate_limit: int = 100
    enable: bool = False


class BrokerConfig(BaseModel):
    """Broker configuration"""
    active_broker: str = Field(default="alpaca", regex="^(alpaca|angel|both)$")
    alpaca: AlpacaConfig = AlpacaConfig()
    angel: AngelConfig = AngelConfig()


class DatabaseConfig(BaseModel):
    """Database configuration"""
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "trading_db"
    postgres_user: str = "trading_user"
    postgres_password: str = ""

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: Optional[str] = None
    redis_db: int = 0

    influxdb_host: str = "localhost"
    influxdb_port: int = 8086
    influxdb_org: str = "trading_org"
    influxdb_bucket: str = "trading_data"
    influxdb_token: str = ""


class StrategyConfig(BaseModel):
    """Strategy parameters"""
    update_interval: int = 60  # seconds
    technical_indicators_period: int = 14
    ai_model_retrain_interval: int = 7  # days
    backtest_start_date: str = "2023-01-01"
    backtest_end_date: str = "2023-12-31"

    # EMA strategy
    ema_fast_period: int = 9
    ema_slow_period: int = 21

    # RSI strategy
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0

    # Bollinger Bands
    bollinger_period: int = 20
    bollinger_std: float = 2.0

    # ATR
    atr_period: int = 14
    atr_multiplier: float = 2.0


class RiskConfig(BaseModel):
    """Risk management configuration"""
    max_risk_per_trade: float = Field(default=0.02, ge=0.001, le=0.10)
    max_daily_loss: float = Field(default=0.05, ge=0.01, le=0.20)
    max_open_positions: int = Field(default=10, ge=1, le=50)
    sector_exposure_limit: float = Field(default=0.30, ge=0.10, le=0.50)
    max_overnight_exposure: float = Field(default=0.20, ge=0.05, le=0.40)
    volatility_threshold: float = Field(default=0.02, ge=0.005, le=0.10)
    circuit_breaker_threshold: float = Field(default=0.10, ge=0.05, le=0.20)


class AlertConfig(BaseModel):
    """Alert configuration"""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    email_smtp_host: str = "smtp.gmail.com"
    email_smtp_port: int = 587
    email_username: str = ""
    email_password: str = ""
    email_to: str = ""


class LoggingConfig(BaseModel):
    """Logging configuration"""
    log_level: str = Field(default="INFO", regex="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    log_file_path: str = "logs/trading.log"
    log_max_size: str = "100MB"
    log_backup_count: int = 5


class SecurityConfig(BaseModel):
    """Security configuration"""
    encryption_key: str = Field(min_length=32, max_length=32)
    jwt_secret_key: str = Field(min_length=32)
    jwt_expiration_hours: int = 24


class SystemConfig(BaseModel):
    """System configuration"""
    database: DatabaseConfig = DatabaseConfig()
    alerts: AlertConfig = AlertConfig()
    logging: LoggingConfig = LoggingConfig()
    security: SecurityConfig = SecurityConfig(
        encryption_key="default_32_character_encryption_key",
        jwt_secret_key="default_jwt_secret_key_here"
    )

    # API rate limits
    alpaca_rate_limit: int = 200
    angel_rate_limit: int = 100
    data_update_interval: int = 5  # seconds


@dataclass
class Config:
    """Main configuration class"""
    trading: TradingConfig = field(default_factory=TradingConfig)
    brokers: BrokerConfig = field(default_factory=BrokerConfig)
    strategies: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    system: SystemConfig = field(default_factory=SystemConfig)


def load_env_vars() -> Dict[str, Any]:
    """Load configuration from environment variables"""
    return {
        "trading": {
            "max_risk_per_trade": float(os.getenv("MAX_RISK_PER_TRADE", "0.02")),
            "max_daily_loss": float(os.getenv("MAX_DAILY_LOSS", "0.05")),
            "max_open_positions": int(os.getenv("MAX_OPEN_POSITIONS", "10")),
            "sector_exposure_limit": float(os.getenv("SECTOR_EXPOSURE_LIMIT", "0.30")),
            "max_overnight_exposure": float(os.getenv("MAX_OVERNIGHT_EXPOSURE", "0.20")),
            "initial_capital": float(os.getenv("INITIAL_CAPITAL", "1000000")),
            "commission_per_trade": float(os.getenv("COMMISSION_PER_TRADE", "0.001")),
        },
        "brokers": {
            "active_broker": os.getenv("ACTIVE_BROKER", "alpaca"),
            "alpaca": {
                "api_key": os.getenv("ALPACA_API_KEY", ""),
                "secret_key": os.getenv("ALPACA_SECRET_KEY", ""),
                "base_url": os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"),
                "paper_trading": os.getenv("ALPACA_PAPER_TRADING", "true").lower() == "true",
                "enable": os.getenv("ALPACA_ENABLE", "false").lower() == "true",
            },
            "angel": {
                "client_id": os.getenv("ANGEL_CLIENT_ID", ""),
                "client_password": os.getenv("ANGEL_CLIENT_PASSWORD", ""),
                "totp_secret": os.getenv("ANGEL_TOTP_SECRET", ""),
                "api_key": os.getenv("ANGEL_API_KEY", ""),
                "api_secret": os.getenv("ANGEL_API_SECRET", ""),
                "production": os.getenv("ANGEL_PRODUCTION", "false").lower() == "true",
                "enable": os.getenv("ANGEL_ENABLE", "false").lower() == "true",
            }
        },
        "strategies": {
            "update_interval": int(os.getenv("STRATEGY_UPDATE_INTERVAL", "60")),
            "technical_indicators_period": int(os.getenv("TECHNICAL_INDICATORS_PERIOD", "14")),
            "ai_model_retrain_interval": int(os.getenv("AI_MODEL_RETRAIN_INTERVAL", "7")),
            "backtest_start_date": os.getenv("BACKTEST_START_DATE", "2023-01-01"),
            "backtest_end_date": os.getenv("BACKTEST_END_DATE", "2023-12-31"),
        },
        "risk": {
            "volatility_threshold": float(os.getenv("VOLATILITY_THRESHOLD", "0.02")),
            "circuit_breaker_threshold": float(os.getenv("CIRCUIT_BREAKER_THRESHOLD", "0.10")),
        },
        "system": {
            "database": {
                "postgres_host": os.getenv("POSTGRES_HOST", "localhost"),
                "postgres_port": int(os.getenv("POSTGRES_PORT", "5432")),
                "postgres_db": os.getenv("POSTGRES_DB", "trading_db"),
                "postgres_user": os.getenv("POSTGRES_USER", "trading_user"),
                "postgres_password": os.getenv("POSTGRES_PASSWORD", ""),
                "redis_host": os.getenv("REDIS_HOST", "localhost"),
                "redis_port": int(os.getenv("REDIS_PORT", "6379")),
                "redis_password": os.getenv("REDIS_PASSWORD"),
                "influxdb_host": os.getenv("INFLUXDB_HOST", "localhost"),
                "influxdb_port": int(os.getenv("INFLUXDB_PORT", "8086")),
                "influxdb_org": os.getenv("INFLUXDB_ORG", "trading_org"),
                "influxdb_bucket": os.getenv("INFLUXDB_BUCKET", "trading_data"),
                "influxdb_token": os.getenv("INFLUXDB_TOKEN", ""),
            },
            "alerts": {
                "telegram_bot_token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
                "telegram_chat_id": os.getenv("TELEGRAM_CHAT_ID", ""),
                "email_username": os.getenv("EMAIL_USERNAME", ""),
                "email_password": os.getenv("EMAIL_PASSWORD", ""),
                "email_to": os.getenv("EMAIL_TO", ""),
            },
            "logging": {
                "log_level": os.getenv("LOG_LEVEL", "INFO"),
                "log_file_path": os.getenv("LOG_FILE_PATH", "logs/trading.log"),
                "log_max_size": os.getenv("LOG_MAX_SIZE", "100MB"),
                "log_backup_count": int(os.getenv("LOG_BACKUP_COUNT", "5")),
            },
            "security": {
                "encryption_key": os.getenv("ENCRYPTION_KEY", "default_32_character_encryption_key"),
                "jwt_secret_key": os.getenv("JWT_SECRET_KEY", "default_jwt_secret_key_here"),
                "jwt_expiration_hours": int(os.getenv("JWT_EXPIRATION_HOURS", "24")),
            },
            "alpaca_rate_limit": int(os.getenv("ALPACA_RATE_LIMIT", "200")),
            "angel_rate_limit": int(os.getenv("ANGEL_RATE_LIMIT", "100")),
            "data_update_interval": int(os.getenv("DATA_UPDATE_INTERVAL", "5")),
        }
    }


def load_config_from_file(config_path: str) -> Config:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)

        return Config(
            trading=TradingConfig(**config_data.get('trading', {})),
            brokers=BrokerConfig(**config_data.get('brokers', {})),
            strategies=StrategyConfig(**config_data.get('strategies', {})),
            risk=RiskConfig(**config_data.get('risk', {})),
            system=SystemConfig(**config_data.get('system', {}))
        )
    except FileNotFoundError:
        print(f"Config file {config_path} not found. Using defaults.")
        return get_config()
    except Exception as e:
        print(f"Error loading config file: {e}. Using defaults.")
        return get_config()


def get_config() -> Config:
    """Get current configuration with environment variables"""
    env_vars = load_env_vars()
    return Config(
        trading=TradingConfig(**env_vars.get('trading', {})),
        brokers=BrokerConfig(**env_vars.get('brokers', {})),
        strategies=StrategyConfig(**env_vars.get('strategies', {})),
        risk=RiskConfig(**env_vars.get('risk', {})),
        system=SystemConfig(**env_vars.get('system', {}))
    )


def update_config(config: Config, updates: Dict[str, Any]) -> Config:
    """Update configuration with new values"""
    for section, values in updates.items():
        if hasattr(config, section) and isinstance(values, dict):
            current_section = getattr(config, section)
            for key, value in values.items():
                if hasattr(current_section, key):
                    setattr(current_section, key, value)
    return config


# Global config instance
_config = get_config()


def config() -> Config:
    """Get global configuration instance"""
    return _config


def reload_config() -> Config:
    """Reload configuration from environment"""
    global _config
    _config = get_config()
    return _config