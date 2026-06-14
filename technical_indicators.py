import pandas as pd
import numpy as np
from typing import Dict

class TechnicalAnalyzer:
    def __init__(self):
        pass
    
    def calculate_all(self, df: pd.DataFrame) -> Dict:
        """Calculate all technical indicators"""
        if df.empty:
            return {}
        
        close = df['Close'].values
        high = df['High'].values
        low = df['Low'].values
        volume = df['Volume'].values
        
        # Trend Indicators
        ema_9 = self._calculate_ema(close, 9)
        ema_21 = self._calculate_ema(close, 21)
        ema_50 = self._calculate_ema(close, 50) if len(close) >= 50 else ema_21
        ema_200 = self._calculate_ema(close, 200) if len(close) >= 200 else ema_50
        
        # RSI
        rsi = self._calculate_rsi(close, 14)
        
        # MACD
        macd, signal, histogram = self._calculate_macd(close)
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self._calculate_bollinger_bands(close)
        
        # ATR
        atr = self._calculate_atr(high, low, close, 14)
        
        # Volume Indicators
        obv = self._calculate_obv(close, volume)
        vwap = self._calculate_vwap(df)
        
        # Momentum
        roc = self._calculate_roc(close, 10)
        
        # ADX
        adx = self._calculate_adx(high, low, close, 14)
        
        # Stochastic RSI
        stoch_rsi = self._calculate_stoch_rsi(close, 14)
        
        # Get latest values
        latest_idx = -1
        
        # Pattern detection
        patterns = self._detect_patterns(df)
        
        return {
            "ema_9": float(ema_9[latest_idx]) if not np.isnan(ema_9[latest_idx]) else 0,
            "ema_21": float(ema_21[latest_idx]) if not np.isnan(ema_21[latest_idx]) else 0,
            "ema_50": float(ema_50[latest_idx]) if not np.isnan(ema_50[latest_idx]) else 0,
            "ema_200": float(ema_200[latest_idx]) if not np.isnan(ema_200[latest_idx]) else 0,
            "rsi": float(rsi[latest_idx]) if not np.isnan(rsi[latest_idx]) else 50,
            "macd": float(macd[latest_idx]) if not np.isnan(macd[latest_idx]) else 0,
            "macd_signal": float(signal[latest_idx]) if not np.isnan(signal[latest_idx]) else 0,
            "macd_histogram": float(histogram[latest_idx]) if not np.isnan(histogram[latest_idx]) else 0,
            "bollinger_upper": float(bb_upper[latest_idx]) if not np.isnan(bb_upper[latest_idx]) else close[latest_idx] * 1.02,
            "bollinger_middle": float(bb_middle[latest_idx]) if not np.isnan(bb_middle[latest_idx]) else close[latest_idx],
            "bollinger_lower": float(bb_lower[latest_idx]) if not np.isnan(bb_lower[latest_idx]) else close[latest_idx] * 0.98,
            "atr": float(atr[latest_idx]) if not np.isnan(atr[latest_idx]) else 0,
            "vwap": float(vwap[latest_idx]) if not np.isnan(vwap[latest_idx]) else close[latest_idx],
            "roc": float(roc[latest_idx]) if not np.isnan(roc[latest_idx]) else 0,
            "adx": float(adx[latest_idx]) if not np.isnan(adx[latest_idx]) else 25,
            "stoch_rsi": float(stoch_rsi[latest_idx]) if not np.isnan(stoch_rsi[latest_idx]) else 50,
            "patterns": patterns,
            "trend": self._determine_trend(ema_9, ema_21, ema_50)
        }
    
    def _calculate_ema(self, prices, period):
        return pd.Series(prices).ewm(span=period, adjust=False).mean().values
    
    def _calculate_rsi(self, prices, period=14):
        deltas = np.diff(prices)
        seed = deltas[:period+1]
        up = seed[seed >= 0].sum() / period
        down = -seed[seed < 0].sum() / period
        rs = up / down if down != 0 else 100
        rsi = np.zeros_like(prices)
        rsi[:period] = np.nan
        rsi[period] = 100 - 100 / (1 + rs)
        
        for i in range(period + 1, len(prices)):
            delta = deltas[i - 1]
            if delta > 0:
                upval = delta
                downval = 0
            else:
                upval = 0
                downval = -delta
            
            up = (up * (period - 1) + upval) / period
            down = (down * (period - 1) + downval) / period
            rs = up / down if down != 0 else 100
            rsi[i] = 100 - 100 / (1 + rs)
        
        return rsi
    
    def _calculate_macd(self, prices, fast=12, slow=26, signal=9):
        ema_fast = pd.Series(prices).ewm(span=fast, adjust=False).mean()
        ema_slow = pd.Series(prices).ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        histogram = macd - signal_line
        return macd.values, signal_line.values, histogram.values
    
    def _calculate_bollinger_bands(self, prices, period=20, std_dev=2):
        sma = pd.Series(prices).rolling(window=period).mean()
        std = pd.Series(prices).rolling(window=period).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return upper_band.values, sma.values, lower_band.values
    
    def _calculate_atr(self, high, low, close, period=14):
        tr1 = high - low
        tr2 = np.abs(high - np.roll(close, 1))
        tr3 = np.abs(low - np.roll(close, 1))
        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        atr = pd.Series(tr).rolling(window=period).mean().values
        return atr
    
    def _calculate_obv(self, close, volume):
        obv = np.zeros_like(close)
        for i in range(1, len(close)):
            if close[i] > close[i-1]:
                obv[i] = obv[i-1] + volume[i]
            elif close[i] < close[i-1]:
                obv[i] = obv[i-1] - volume[i]
            else:
                obv[i] = obv[i-1]
        return obv
    
    def _calculate_vwap(self, df):
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        vwap = (typical_price * df['Volume']).cumsum() / df['Volume'].cumsum()
        return vwap.values
    
    def _calculate_roc(self, prices, period=10):
        roc = np.zeros_like(prices)
        roc[:period] = np.nan
        for i in range(period, len(prices)):
            roc[i] = ((prices[i] - prices[i-period]) / prices[i-period]) * 100
        return roc
    
    def _calculate_adx(self, high, low, close, period=14):
        # Simplified ADX calculation
        plus_dm = np.zeros_like(high)
        minus_dm = np.zeros_like(high)
        
        for i in range(1, len(high)):
            up_move = high[i] - high[i-1]
            down_move = low[i-1] - low[i]
            
            if up_move > down_move and up_move > 0:
                plus_dm[i] = up_move
            else:
                plus_dm[i] = 0
                
            if down_move > up_move and down_move > 0:
                minus_dm[i] = down_move
            else:
                minus_dm[i] = 0
        
        atr = self._calculate_atr(high, low, close, period)
        
        plus_di = 100 * (pd.Series(plus_dm).rolling(window=period).mean() / pd.Series(atr).rolling(window=period).mean())
        minus_di = 100 * (pd.Series(minus_dm).rolling(window=period).mean() / pd.Series(atr).rolling(window=period).mean())
        
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = pd.Series(dx).rolling(window=period).mean().values
        
        return adx
    
    def _calculate_stoch_rsi(self, prices, period=14):
        rsi = self._calculate_rsi(prices, period)
        stoch_rsi = (rsi - np.minimum.accumulate(rsi)) / (np.maximum.accumulate(rsi) - np.minimum.accumulate(rsi))
        stoch_rsi = np.nan_to_num(stoch_rsi, nan=0.5) * 100
        return stoch_rsi
    
    def _detect_patterns(self, df):
        """Detect basic candlestick patterns"""
        patterns = []
        close = df['Close'].values
        open_p = df['Open'].values
        high = df['High'].values
        low = df['Low'].values
        
        if len(close) < 2:
            return patterns
        
        # Hammer (bullish reversal)
        body = abs(close[-1] - open_p[-1])
        lower_shadow = min(open_p[-1], close[-1]) - low[-1]
        upper_shadow = high[-1] - max(open_p[-1], close[-1])
        
        if lower_shadow > body * 2 and upper_shadow < body * 0.5:
            patterns.append({"pattern": "Hammer", "direction": "Bullish", "confidence": 0.75})
        
        # Doji
        if body < (high[-1] - low[-1]) * 0.1:
            patterns.append({"pattern": "Doji", "direction": "Neutral", "confidence": 0.6})
        
        # Engulfing
        if close[-1] > open_p[-1] and close[-2] < open_p[-2]:
            if close[-1] > open_p[-2] and open_p[-1] < close[-2]:
                patterns.append({"pattern": "Bullish Engulfing", "direction": "Bullish", "confidence": 0.8})
        elif close[-1] < open_p[-1] and close[-2] > open_p[-2]:
            if close[-1] < open_p[-2] and open_p[-1] > close[-2]:
                patterns.append({"pattern": "Bearish Engulfing", "direction": "Bearish", "confidence": 0.8})
        
        return patterns
    
    def _determine_trend(self, ema_9, ema_21, ema_50):
        """Determine market trend based on EMAs"""
        if ema_9[-1] > ema_21[-1] > ema_50[-1]:
            return "Bullish"
        elif ema_9[-1] < ema_21[-1] < ema_50[-1]:
            return "Bearish"
        else:
            return "Sideways"