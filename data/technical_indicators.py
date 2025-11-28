"""
Technical indicators library for Indian markets
"""

import numpy as np
import pandas as pd
import talib
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging


@dataclass
class IndicatorResult:
    """Result of technical indicator calculation"""
    name: str
    values: np.ndarray
    timestamps: np.ndarray
    parameters: Dict[str, Any] = None

    def to_series(self, name_suffix: str = "") -> pd.Series:
        """Convert result to pandas Series"""
        return pd.Series(
            self.values,
            index=self.timestamps,
            name=f"{self.name}{name_suffix}"
        )

    def get_latest_value(self) -> Optional[float]:
        """Get the most recent indicator value"""
        return float(self.values[-1]) if len(self.values) > 0 else None


class TechnicalIndicators:
    """
    Comprehensive technical indicators for Indian markets

    Includes:
    - Moving Averages (EMA, SMA, WMA, VWAP)
    - Momentum Indicators (RSI, MACD, Stochastic)
    - Volatility Indicators (Bollinger Bands, ATR, VIX)
    - Trend Indicators (ADX, Parabolic SAR, Ichimoku)
    - Volume Indicators (OBV, Volume Profile, MFI)
    - Support/Resistance (Pivot Points, Fibonacci)
    - Pattern Recognition (Candlestick patterns)
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    # ==================== MOVING AVERAGES ====================

    def sma(self, data: pd.Series, period: int) -> IndicatorResult:
        """
        Simple Moving Average

        Args:
            data: Price series
            period: SMA period

        Returns:
            IndicatorResult with SMA values
        """
        try:
            if len(data) < period:
                return self._create_empty_result("SMA", data.index)

            values = talib.SMA(data.values, timeperiod=period)

            return IndicatorResult(
                name="SMA",
                values=values,
                timestamps=data.index.values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating SMA: {str(e)}")
            return self._create_empty_result("SMA", data.index)

    def ema(self, data: pd.Series, period: int) -> IndicatorResult:
        """
        Exponential Moving Average

        Args:
            data: Price series
            period: EMA period

        Returns:
            IndicatorResult with EMA values
        """
        try:
            if len(data) < period:
                return self._create_empty_result("EMA", data.index)

            values = talib.EMA(data.values, timeperiod=period)

            return IndicatorResult(
                name="EMA",
                values=values,
                timestamps=data.index.values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating EMA: {str(e)}")
            return self._create_empty_result("EMA", data.index)

    def wma(self, data: pd.Series, period: int) -> IndicatorResult:
        """
        Weighted Moving Average

        Args:
            data: Price series
            period: WMA period

        Returns:
            IndicatorResult with WMA values
        """
        try:
            if len(data) < period:
                return self._create_empty_result("WMA", data.index)

            values = talib.WMA(data.values, timeperiod=period)

            return IndicatorResult(
                name="WMA",
                values=values,
                timestamps=data.index.values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating WMA: {str(e)}")
            return self._create_empty_result("WMA", data.index)

    def vwap(self, data: pd.DataFrame, period: Optional[int] = None) -> IndicatorResult:
        """
        Volume Weighted Average Price

        Args:
            data: DataFrame with 'close' and 'volume' columns
            period: Optional VWAP period (None for intraday session)

        Returns:
            IndicatorResult with VWAP values
        """
        try:
            if 'close' not in data.columns or 'volume' not in data.columns:
                raise ValueError("Data must contain 'close' and 'volume' columns")

            if period and len(data) < period:
                return self._create_empty_result("VWAP", data.index)

            if period:
                # Time-based VWAP
                values = []
                for i in range(len(data)):
                    start_idx = max(0, i - period + 1)
                    window_data = data.iloc[start_idx:i+1]
                    if len(window_data) == 0:
                        values.append(np.nan)
                    else:
                        typical_price = (window_data['high'] + window_data['low'] + window_data['close']) / 3
                        vwap_val = (typical_price * window_data['volume']).sum() / window_data['volume'].sum()
                        values.append(vwap_val)
                values = np.array(values)
            else:
                # Cumulative VWAP (intraday session)
                typical_price = (data['high'] + data['low'] + data['close']) / 3
                cumulative_volume = data['volume'].cumsum()
                cumulative_price_volume = (typical_price * data['volume']).cumsum()
                values = cumulative_price_volume / cumulative_volume

            return IndicatorResult(
                name="VWAP",
                values=values,
                timestamps=data.index.values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating VWAP: {str(e)}")
            return self._create_empty_result("VWAP", data.index)

    # ==================== MOMENTUM INDICATORS ====================

    def rsi(self, data: pd.Series, period: int = 14) -> IndicatorResult:
        """
        Relative Strength Index

        Args:
            data: Price series
            period: RSI period (default 14)

        Returns:
            IndicatorResult with RSI values
        """
        try:
            if len(data) < period:
                return self._create_empty_result("RSI", data.index)

            values = talib.RSI(data.values, timeperiod=period)

            return IndicatorResult(
                name="RSI",
                values=values,
                timestamps=data.index.values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating RSI: {str(e)}")
            return self._create_empty_result("RSI", data.index)

    def macd(self, data: pd.Series, fast_period: int = 12, slow_period: int = 26,
               signal_period: int = 9) -> Dict[str, IndicatorResult]:
        """
        Moving Average Convergence Divergence

        Args:
            data: Price series
            fast_period: Fast EMA period
            slow_period: Slow EMA period
            signal_period: Signal line period

        Returns:
            Dictionary with MACD, signal, and histogram results
        """
        try:
            if len(data) < slow_period:
                empty_result = self._create_empty_result("MACD", data.index)
                return {"macd": empty_result, "signal": empty_result, "histogram": empty_result}

            macd_line, signal_line, histogram = talib.MACD(
                data.values, fastperiod=fast_period, slowperiod=slow_period, signalperiod=signal_period
            )

            timestamps = data.index.values

            macd_result = IndicatorResult(
                name="MACD",
                values=macd_line,
                timestamps=timestamps,
                parameters={"fast": fast_period, "slow": slow_period, "signal": signal_period}
            )

            signal_result = IndicatorResult(
                name="MACD_Signal",
                values=signal_line,
                timestamps=timestamps,
                parameters={"period": signal_period}
            )

            histogram_result = IndicatorResult(
                name="MACD_Histogram",
                values=histogram,
                timestamps=timestamps,
                parameters={}
            )

            return {
                "macd": macd_result,
                "signal": signal_result,
                "histogram": histogram_result
            }

        except Exception as e:
            self.logger.error(f"Error calculating MACD: {str(e)}")
            empty_result = self._create_empty_result("MACD", data.index)
            return {"macd": empty_result, "signal": empty_result, "histogram": empty_result}

    def stochastic(self, high: pd.Series, low: pd.Series, close: pd.Series,
                   k_period: int = 14, d_period: int = 3, slowing_period: int = 3) -> Dict[str, IndicatorResult]:
        """
        Stochastic Oscillator

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            k_period: %K period
            d_period: %D period
            slowing_period: Slowing period

        Returns:
            Dictionary with %K and %D results
        """
        try:
            min_length = min(len(high), len(low), len(close))
            if min_length < k_period:
                empty_result = self._create_empty_result("Stochastic", close.index)
                return {"k": empty_result, "d": empty_result}

            k_values, d_values = talib.STOCH(
                high.values[:min_length],
                low.values[:min_length],
                close.values[:min_length],
                fastk_period=k_period,
                slowk_period=d_period,
                slowd_period=slowing_period
            )

            timestamps = close.index[:min_length].values

            k_result = IndicatorResult(
                name="Stochastic_K",
                values=k_values,
                timestamps=timestamps,
                parameters={"k_period": k_period, "d_period": d_period, "slowing": slowing_period}
            )

            d_result = IndicatorResult(
                name="Stochastic_D",
                values=d_values,
                timestamps=timestamps,
                parameters={"period": d_period}
            )

            return {"k": k_result, "d": d_result}

        except Exception as e:
            self.logger.error(f"Error calculating Stochastic: {str(e)}")
            empty_result = self._create_empty_result("Stochastic", close.index)
            return {"k": empty_result, "d": empty_result}

    def williams_r(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> IndicatorResult:
        """
        Williams %R

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            period: Williams %R period

        Returns:
            IndicatorResult with Williams %R values
        """
        try:
            min_length = min(len(high), len(low), len(close))
            if min_length < period:
                return self._create_empty_result("Williams_R", close.index)

            values = talib.WILLR(
                high.values[:min_length],
                low.values[:min_length],
                close.values[:min_length],
                timeperiod=period
            )

            return IndicatorResult(
                name="Williams_R",
                values=values,
                timestamps=close.index[:min_length].values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating Williams %R: {str(e)}")
            return self._create_empty_result("Williams_R", close.index)

    def cci(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> IndicatorResult:
        """
        Commodity Channel Index

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            period: CCI period

        Returns:
            IndicatorResult with CCI values
        """
        try:
            min_length = min(len(high), len(low), len(close))
            if min_length < period:
                return self._create_empty_result("CCI", close.index)

            values = talib.CCI(
                high.values[:min_length],
                low.values[:min_length],
                close.values[:min_length],
                timeperiod=period
            )

            return IndicatorResult(
                name="CCI",
                values=values,
                timestamps=close.index[:min_length].values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating CCI: {str(e)}")
            return self._create_empty_result("CCI", close.index)

    # ==================== VOLATILITY INDICATORS ====================

    def bollinger_bands(self, data: pd.Series, period: int = 20, std_dev: float = 2.0) -> Dict[str, IndicatorResult]:
        """
        Bollinger Bands

        Args:
            data: Price series
            period: Moving average period
            std_dev: Standard deviation multiplier

        Returns:
            Dictionary with upper, middle, and lower band results
        """
        try:
            if len(data) < period:
                empty_result = self._create_empty_result("BB", data.index)
                return {"upper": empty_result, "middle": empty_result, "lower": empty_result}

            upper_band, middle_band, lower_band = talib.BBANDS(
                data.values, timeperiod=period, nbdevup=std_dev, nbdevdn=std_dev
            )

            timestamps = data.index.values

            upper_result = IndicatorResult(
                name="BB_Upper",
                values=upper_band,
                timestamps=timestamps,
                parameters={"period": period, "std_dev": std_dev}
            )

            middle_result = IndicatorResult(
                name="BB_Middle",
                values=middle_band,
                timestamps=timestamps,
                parameters={"period": period}
            )

            lower_result = IndicatorResult(
                name="BB_Lower",
                values=lower_band,
                timestamps=timestamps,
                parameters={"period": period, "std_dev": std_dev}
            )

            return {
                "upper": upper_result,
                "middle": middle_result,
                "lower": lower_result
            }

        except Exception as e:
            self.logger.error(f"Error calculating Bollinger Bands: {str(e)}")
            empty_result = self._create_empty_result("BB", data.index)
            return {"upper": empty_result, "middle": empty_result, "lower": empty_result}

    def atr(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> IndicatorResult:
        """
        Average True Range

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            period: ATR period

        Returns:
            IndicatorResult with ATR values
        """
        try:
            min_length = min(len(high), len(low), len(close))
            if min_length < period:
                return self._create_empty_result("ATR", close.index)

            values = talib.ATR(
                high.values[:min_length],
                low.values[:min_length],
                close.values[:min_length],
                timeperiod=period
            )

            return IndicatorResult(
                name="ATR",
                values=values,
                timestamps=close.index[:min_length].values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating ATR: {str(e)}")
            return self._create_empty_result("ATR", close.index)

    def historical_volatility(self, data: pd.Series, period: int = 20) -> IndicatorResult:
        """
        Historical Volatility (Standard Deviation of Returns)

        Args:
            data: Price series
            period: Volatility calculation period

        Returns:
            IndicatorResult with volatility values
        """
        try:
            if len(data) < period:
                return self._create_empty_result("Volatility", data.index)

            # Calculate returns
            returns = data.pct_change().dropna()

            # Calculate rolling standard deviation
            values = returns.rolling(window=period).std() * np.sqrt(252)  # Annualized

            return IndicatorResult(
                name="Volatility",
                values=values.values,
                timestamps=returns.index.values,
                parameters={"period": period, "annualized": True}
            )

        except Exception as e:
            self.logger.error(f"Error calculating Historical Volatility: {str(e)}")
            return self._create_empty_result("Volatility", data.index)

    # ==================== TREND INDICATORS ====================

    def adx(self, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> Dict[str, IndicatorResult]:
        """
        Average Directional Index

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            period: ADX period

        Returns:
            Dictionary with ADX, +DI, and -DI results
        """
        try:
            min_length = min(len(high), len(low), len(close))
            if min_length < period:
                empty_result = self._create_empty_result("ADX", close.index)
                return {"adx": empty_result, "plus_di": empty_result, "minus_di": empty_result}

            adx_values, plus_di, minus_di = talib.ADX(
                high.values[:min_length],
                low.values[:min_length],
                close.values[:min_length],
                timeperiod=period
            )

            timestamps = close.index[:min_length].values

            adx_result = IndicatorResult(
                name="ADX",
                values=adx_values,
                timestamps=timestamps,
                parameters={"period": period}
            )

            plus_di_result = IndicatorResult(
                name="Plus_DI",
                values=plus_di,
                timestamps=timestamps,
                parameters={"period": period}
            )

            minus_di_result = IndicatorResult(
                name="Minus_DI",
                values=minus_di,
                timestamps=timestamps,
                parameters={"period": period}
            )

            return {
                "adx": adx_result,
                "plus_di": plus_di_result,
                "minus_di": minus_di_result
            }

        except Exception as e:
            self.logger.error(f"Error calculating ADX: {str(e)}")
            empty_result = self._create_empty_result("ADX", close.index)
            return {"adx": empty_result, "plus_di": empty_result, "minus_di": empty_result}

    def parabolic_sar(self, high: pd.Series, low: pd.Series,
                       acceleration: float = 0.02, maximum: float = 0.2) -> IndicatorResult:
        """
        Parabolic SAR

        Args:
            high: High price series
            low: Low price series
            acceleration: Acceleration factor
            maximum: Maximum acceleration factor

        Returns:
            IndicatorResult with Parabolic SAR values
        """
        try:
            min_length = min(len(high), len(low))
            if min_length < 2:
                return self._create_empty_result("PSAR", low.index)

            values = talib.SAR(
                high.values[:min_length],
                low.values[:min_length],
                acceleration=acceleration,
                maximum=maximum
            )

            return IndicatorResult(
                name="PSAR",
                values=values,
                timestamps=low.index[:min_length].values,
                parameters={"acceleration": acceleration, "maximum": maximum}
            )

        except Exception as e:
            self.logger.error(f"Error calculating Parabolic SAR: {str(e)}")
            return self._create_empty_result("PSAR", low.index)

    def ichimoku(self, high: pd.Series, low: pd.Series, close: pd.Series,
                   tenkan_period: int = 9, kijun_period: int = 26,
                   senkou_b_period: int = 52, senkou_shift: int = 26) -> Dict[str, IndicatorResult]:
        """
        Ichimoku Cloud

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            tenkan_period: Tenkan-sen period
            kijun_period: Kijun-sen period
            senkou_b_period: Senkou Span B period
            senkou_shift: Senkou Span shift

        Returns:
            Dictionary with all Ichimoku components
        """
        try:
            min_length = min(len(high), len(low), len(close))
            if min_length < kijun_period:
                empty_result = self._create_empty_result("Ichimoku", close.index)
                return {
                    "tenkan": empty_result, "kijun": empty_result,
                    "senkou_a": empty_result, "senkou_b": empty_result,
                    "chikou": empty_result
                }

            tenkan, kijun, senkou_a, senkou_b, chikou = talib.ICHIMOKU(
                high.values[:min_length],
                low.values[:min_length],
                close.values[:min_length],
                tenkan_period,
                kijun_period,
                senkou_b_period,
                senkou_shift
            )

            timestamps = close.index[:min_length].values

            tenkan_result = IndicatorResult(
                name="Ichimoku_Tenkan",
                values=tenkan,
                timestamps=timestamps,
                parameters={"period": tenkan_period}
            )

            kijun_result = IndicatorResult(
                name="Ichimoku_Kijun",
                values=kijun,
                timestamps=timestamps,
                parameters={"period": kijun_period}
            )

            senkou_a_result = IndicatorResult(
                name="Ichimoku_SenkouA",
                values=senkou_a,
                timestamps=timestamps,
                parameters={"shift": senkou_shift}
            )

            senkou_b_result = IndicatorResult(
                name="Ichimoku_SenkouB",
                values=senkou_b,
                timestamps=timestamps,
                parameters={"period": senkou_b_period}
            )

            chikou_result = IndicatorResult(
                name="Ichimoku_Chikou",
                values=chikou,
                timestamps=timestamps,
                parameters={"shift": -26}  # Chikou is shifted back 26 periods
            )

            return {
                "tenkan": tenkan_result,
                "kijun": kijun_result,
                "senkou_a": senkou_a_result,
                "senkou_b": senkou_b_result,
                "chikou": chikou_result
            }

        except Exception as e:
            self.logger.error(f"Error calculating Ichimoku: {str(e)}")
            empty_result = self._create_empty_result("Ichimoku", close.index)
            return {
                "tenkan": empty_result, "kijun": empty_result,
                "senkou_a": empty_result, "senkou_b": empty_result,
                "chikou": empty_result
            }

    # ==================== VOLUME INDICATORS ====================

    def obv(self, close: pd.Series, volume: pd.Series) -> IndicatorResult:
        """
        On-Balance Volume

        Args:
            close: Close price series
            volume: Volume series

        Returns:
            IndicatorResult with OBV values
        """
        try:
            min_length = min(len(close), len(volume))
            if min_length < 2:
                return self._create_empty_result("OBV", close.index)

            values = talib.OBV(close.values[:min_length], volume.values[:min_length])

            return IndicatorResult(
                name="OBV",
                values=values,
                timestamps=close.index[:min_length].values,
                parameters={}
            )

        except Exception as e:
            self.logger.error(f"Error calculating OBV: {str(e)}")
            return self._create_empty_result("OBV", close.index)

    def volume_profile(self, data: pd.DataFrame, bins: int = 50) -> Dict[str, Any]:
        """
        Volume Profile Analysis

        Args:
            data: DataFrame with price and volume data
            bins: Number of price bins

        Returns:
            Dictionary with volume profile statistics
        """
        try:
            if 'close' not in data.columns or 'volume' not in data.columns:
                raise ValueError("Data must contain 'close' and 'volume' columns")

            # Create price bins
            price_min = data['close'].min()
            price_max = data['close'].max()
            price_bins = np.linspace(price_min, price_max, bins + 1)

            # Calculate volume for each bin
            volume_by_bin = np.zeros(bins)
            for i in range(len(data)):
                price = data['close'].iloc[i]
                volume = data['volume'].iloc[i]
                bin_idx = np.digitize(price, price_bins) - 1
                if 0 <= bin_idx < bins:
                    volume_by_bin[bin_idx] += volume

            # Find high volume nodes
            max_volume = volume_by_bin.max()
            high_volume_bins = np.where(volume_by_bin >= max_volume * 0.7)[0]  # 70% threshold

            # Calculate Value Area (VWAP)
            total_volume = volume_by_bin.sum()
            cumulative_volume = np.cumsum(volume_by_bin)
            value_area_threshold = total_volume * 0.68  # 68% value area
            value_area_bins = np.where(cumulative_volume <= value_area_threshold)[0]

            # Calculate POC (Point of Control)
            poc_bin = np.argmax(volume_by_bin)
            poc_price = (price_bins[poc_bin] + price_bins[poc_bin + 1]) / 2 if poc_bin < bins else price_bins[poc_bin]

            return {
                "price_bins": price_bins,
                "volume_by_bin": volume_by_bin,
                "high_volume_bins": high_volume_bins,
                "poc_price": poc_price,
                "poc_volume": max_volume,
                "value_area_bins": value_area_bins,
                "total_volume": total_volume
            }

        except Exception as e:
            self.logger.error(f"Error calculating Volume Profile: {str(e)}")
            return {}

    def mfi(self, high: pd.Series, low: pd.Series, close: pd.Series,
               volume: pd.Series, period: int = 14) -> IndicatorResult:
        """
        Money Flow Index

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            volume: Volume series
            period: MFI period

        Returns:
            IndicatorResult with MFI values
        """
        try:
            min_length = min(len(high), len(low), len(close), len(volume))
            if min_length < period:
                return self._create_empty_result("MFI", close.index)

            values = talib.MFI(
                high.values[:min_length],
                low.values[:min_length],
                close.values[:min_length],
                volume.values[:min_length],
                timeperiod=period
            )

            return IndicatorResult(
                name="MFI",
                values=values,
                timestamps=close.index[:min_length].values,
                parameters={"period": period}
            )

        except Exception as e:
            self.logger.error(f"Error calculating MFI: {str(e)}")
            return self._create_empty_result("MFI", close.index)

    # ==================== SUPPORT/RESISTANCE ====================

    def pivot_points(self, high: pd.Series, low: pd.Series, close: pd.Series,
                     period: int = 1) -> Dict[str, IndicatorResult]:
        """
        Pivot Points

        Args:
            high: High price series
            low: Low price series
            close: Close price series
            period: Period for pivot calculation (1 for daily, 5 for weekly, etc.)

        Returns:
            Dictionary with pivot levels
        """
        try:
            min_length = min(len(high), len(low), len(close))
            if min_length < period + 1:
                empty_result = self._create_empty_result("Pivots", close.index)
                return {
                    "pivot": empty_result, "r1": empty_result, "r2": empty_result,
                    "r3": empty_result, "s1": empty_result, "s2": empty_result, "s3": empty_result
                }

            # Group data by period
            grouped_data = []
            for i in range(0, len(close) - period + 1, period):
                window_data = {
                    'high': high.iloc[i:i+period+1].max(),
                    'low': low.iloc[i:i+period+1].min(),
                    'close': close.iloc[i:i+period-1].iloc[-1]  # Previous close
                }
                grouped_data.append(window_data)

            # Calculate pivot points
            pivot_values = []
            r1_values = []
            r2_values = []
            r3_values = []
            s1_values = []
            s2_values = []
            s3_values = []

            for data_point in grouped_data:
                h = data_point['high']
                l = data_point['low']
                c = data_point['close']

                # Classic pivot formula
                pivot = (h + l + c) / 3

                # Support and resistance levels
                r1 = (2 * pivot) - l
                s1 = (2 * pivot) - h
                r2 = pivot + (h - l)
                s2 = pivot - (h - l)
                r3 = h + 2 * (pivot - l)
                s3 = l - 2 * (h - pivot)

                pivot_values.append(pivot)
                r1_values.append(r1)
                r2_values.append(r2)
                r3_values.append(r3)
                s1_values.append(s1)
                s2_values.append(s2)
                s3_values.append(s3)

            # Create results with proper alignment
            start_idx = period
            timestamps = close.index[start_idx:].values

            return {
                "pivot": IndicatorResult("Pivot", np.array(pivot_values), timestamps, {"period": period}),
                "r1": IndicatorResult("R1", np.array(r1_values), timestamps, {"period": period}),
                "r2": IndicatorResult("R2", np.array(r2_values), timestamps, {"period": period}),
                "r3": IndicatorResult("R3", np.array(r3_values), timestamps, {"period": period}),
                "s1": IndicatorResult("S1", np.array(s1_values), timestamps, {"period": period}),
                "s2": IndicatorResult("S2", np.array(s2_values), timestamps, {"period": period}),
                "s3": IndicatorResult("S3", np.array(s3_values), timestamps, {"period": period})
            }

        except Exception as e:
            self.logger.error(f"Error calculating Pivot Points: {str(e)}")
            empty_result = self._create_empty_result("Pivots", close.index)
            return {
                "pivot": empty_result, "r1": empty_result, "r2": empty_result,
                "r3": empty_result, "s1": empty_result, "s2": empty_result, "s3": empty_result
            }

    def fibonacci_levels(self, high: pd.Series, low: pd.Series) -> Dict[str, float]:
        """
        Fibonacci Retracement Levels

        Args:
            high: High price series
            low: Low price series

        Returns:
            Dictionary with Fibonacci levels
        """
        try:
            if len(high) == 0 or len(low) == 0:
                return {}

            # Find swing high and swing low
            swing_high = high.max()
            swing_low = low.min()
            diff = swing_high - swing_low

            # Calculate Fibonacci levels
            levels = {
                "0%": swing_high,
                "23.6%": swing_high - diff * 0.236,
                "38.2%": swing_high - diff * 0.382,
                "50%": swing_high - diff * 0.5,
                "61.8%": swing_high - diff * 0.618,
                "78.6%": swing_high - diff * 0.786,
                "100%": swing_low
            }

            return levels

        except Exception as e:
            self.logger.error(f"Error calculating Fibonacci levels: {str(e)}")
            return {}

    # ==================== PATTERN RECOGNITION ====================

    def detect_candlestick_patterns(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """
        Detect Candlestick Patterns

        Args:
            data: DataFrame with OHLC data

        Returns:
            Dictionary with pattern recognition results
        """
        try:
            if not all(col in data.columns for col in ['open', 'high', 'low', 'close']):
                raise ValueError("Data must contain OHLC columns")

            results = {}

            # Pattern recognition using TA-Lib
            patterns = [
                ("DOJI", talib.CDLDOJI),
                ("HAMMER", talib.CDLHAMMER),
                ("HANGING_MAN", talib.CDLHANGINGMAN),
                ("ENGULFING", talib.CDLENGULFING),
                ("MORNING_STAR", talib.CDLMORNINGSTAR),
                ("EVENING_STAR", talib.CDLEVENINGSTAR),
                ("SHOOTING_STAR", talib.CDLSHOOTINGSTAR),
                ("HARAMI", talib.CDLHARAMI),
                ("MARUBOZU", talib.CDLMARUBOZU),
                ("SPINNING_TOP", talib.CDLSPINNINGTOP),
                ("THREE_BLACK_CROWS", talib.CDL3BLACKCROWS),
                ("THREE_WHITE_SOLDIERS", talib.CDL3WHITESOLDIERS)
            ]

            for pattern_name, pattern_func in patterns:
                try:
                    pattern_values = pattern_func(
                        data['open'].values,
                        data['high'].values,
                        data['low'].values,
                        data['close'].values
                    )

                    results[pattern_name] = IndicatorResult(
                        name=pattern_name,
                        values=pattern_values,
                        timestamps=data.index.values,
                        parameters={}
                    )

                except Exception as e:
                    self.logger.warning(f"Error detecting pattern {pattern_name}: {str(e)}")
                    continue

            return results

        except Exception as e:
            self.logger.error(f"Error detecting candlestick patterns: {str(e)}")
            return {}

    # ==================== UTILITY METHODS ====================

    def calculate_all_indicators(self, data: pd.DataFrame) -> Dict[str, IndicatorResult]:
        """
        Calculate all commonly used indicators

        Args:
            data: DataFrame with OHLCV data

        Returns:
            Dictionary with all indicator results
        """
        try:
            if not all(col in data.columns for col in ['open', 'high', 'low', 'close', 'volume']):
                raise ValueError("Data must contain OHLCV columns")

            indicators = {}

            # Moving Averages
            indicators["sma_20"] = self.sma(data['close'], 20)
            indicators["sma_50"] = self.sma(data['close'], 50)
            indicators["sma_200"] = self.sma(data['close'], 200)
            indicators["ema_9"] = self.ema(data['close'], 9)
            indicators["ema_21"] = self.ema(data['close'], 21)
            indicators["vwap"] = self.vwap(data)

            # Momentum Indicators
            indicators["rsi_14"] = self.rsi(data['close'], 14)
            macd_results = self.macd(data['close'])
            indicators.update(macd_results)
            stochastic_results = self.stochastic(data['high'], data['low'], data['close'])
            indicators.update(stochastic_results)
            indicators["williams_r"] = self.williams_r(data['high'], data['low'], data['close'])
            indicators["cci"] = self.cci(data['high'], data['low'], data['close'])

            # Volatility Indicators
            bb_results = self.bollinger_bands(data['close'])
            indicators.update(bb_results)
            indicators["atr_14"] = self.atr(data['high'], data['low'], data['close'])
            indicators["volatility"] = self.historical_volatility(data['close'])

            # Trend Indicators
            adx_results = self.adx(data['high'], data['low'], data['close'])
            indicators.update(adx_results)
            indicators["parabolic_sar"] = self.parabolic_sar(data['high'], data['low'])
            ichimoku_results = self.ichimoku(data['high'], data['low'], data['close'])
            indicators.update(ichimoku_results)

            # Volume Indicators
            indicators["obv"] = self.obv(data['close'], data['volume'])
            indicators["mfi"] = self.mfi(data['high'], data['low'], data['close'], data['volume'])

            # Support/Resistance
            pivot_results = self.pivot_points(data['high'], data['low'], data['close'])
            indicators.update(pivot_results)
            indicators["fibonacci"] = self.fibonacci_levels(data['high'], data['low'])

            # Pattern Recognition
            patterns = self.detect_candlestick_patterns(data)
            indicators.update(patterns)

            return indicators

        except Exception as e:
            self.logger.error(f"Error calculating all indicators: {str(e)}")
            return {}

    def create_indicators_dataframe(self, indicators: Dict[str, IndicatorResult]) -> pd.DataFrame:
        """
        Convert indicators dictionary to DataFrame

        Args:
            indicators: Dictionary of indicator results

        Returns:
            DataFrame with all indicators
        """
        try:
            df_data = {}

            for name, indicator in indicators.items():
                if isinstance(indicator, dict):
                    # Handle multi-output indicators like MACD
                    for sub_name, sub_indicator in indicator.items():
                        if hasattr(sub_indicator, 'to_series'):
                            series = sub_indicator.to_series(f"_{name}")
                            df_data[f"{name}_{sub_name}"] = series
                        else:
                            # Direct assignment
                            df_data[f"{name}_{sub_name}"] = sub_indicator.values
                else:
                    # Handle single indicators
                    if hasattr(indicator, 'to_series'):
                        series = indicator.to_series()
                        df_data[name] = series
                    else:
                        # Direct assignment
                        df_data[name] = indicator.values

            return pd.DataFrame(df_data)

        except Exception as e:
            self.logger.error(f"Error creating indicators DataFrame: {str(e)}")
            return pd.DataFrame()

    def _create_empty_result(self, name: str, timestamps) -> IndicatorResult:
        """Create empty indicator result for insufficient data"""
        return IndicatorResult(
            name=name,
            values=np.full(len(timestamps), np.nan),
            timestamps=timestamps,
            parameters={}
        )

    def get_indicator_signals(self, indicators: Dict[str, IndicatorResult]) -> Dict[str, str]:
        """
        Generate simple signals from indicators

        Args:
            indicators: Dictionary of indicator results

        Returns:
            Dictionary with signal descriptions
        """
        try:
            signals = {}

            # RSI signals
            if "rsi_14" in indicators:
                rsi_latest = indicators["rsi_14"].get_latest_value()
                if rsi_latest is not None:
                    if rsi_latest < 30:
                        signals["rsi"] = "oversold_buy"
                    elif rsi_latest > 70:
                        signals["rsi"] = "overbought_sell"
                    else:
                        signals["rsi"] = "neutral"

            # MACD signals
            if "macd" in indicators and "signal" in indicators:
                macd_latest = indicators["macd"].get_latest_value()
                signal_latest = indicators["signal"].get_latest_value()
                if macd_latest is not None and signal_latest is not None:
                    if macd_latest > signal_latest and macd_latest > 0:
                        signals["macd"] = "bullish_crossover"
                    elif macd_latest < signal_latest and macd_latest < 0:
                        signals["macd"] = "bearish_crossover"
                    else:
                        signals["macd"] = "neutral"

            # Bollinger Bands signals
            if "bb_upper" in indicators and "bb_lower" in indicators:
                close_price = self._get_latest_close(indicators)
                if close_price is not None:
                    upper_latest = indicators["bb_upper"].get_latest_value()
                    lower_latest = indicators["bb_lower"].get_latest_value()

                    if upper_latest and lower_latest:
                        if close_price > upper_latest:
                            signals["bollinger"] = "upper_band_breach_sell"
                        elif close_price < lower_latest:
                            signals["bollinger"] = "lower_band_breach_buy"
                        else:
                            signals["bollinger"] = "within_bands"

            # ADX signals
            if "adx" in indicators:
                adx_latest = indicators["adx"].get_latest_value()
                if adx_latest is not None:
                    if adx_latest > 25:
                        signals["trend"] = "strong_trend"
                    elif adx_latest > 20:
                        signals["trend"] = "moderate_trend"
                    else:
                        signals["trend"] = "weak_or_no_trend"

            return signals

        except Exception as e:
            self.logger.error(f"Error generating indicator signals: {str(e)}")
            return {}

    def _get_latest_close(self, indicators: Dict[str, IndicatorResult]) -> Optional[float]:
        """Get latest close price from indicators"""
        # This would require the close price to be in the indicators
        # For now, return None as placeholder
        return None

    def __repr__(self) -> str:
        return f"TechnicalIndicators(logger={self.logger.name})"