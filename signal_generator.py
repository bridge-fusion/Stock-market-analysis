import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

class SignalGenerator:
    def __init__(self):
        self.signals_history = {}
    
    def generate_signal(self, symbol: str, df: pd.DataFrame, 
                       technicals: Dict, sector: str) -> Optional[Dict]:
        """Generate buy/sell/hold signal based on multiple factors"""
        
        current_price = float(df['Close'].iloc[-1])
        
        # Score components (0-100)
        technical_score = self._score_technicals(technicals)
        pattern_score = self._score_patterns(technicals.get('patterns', []))
        trend_score = self._score_trend(technicals.get('trend', 'Sideways'))
        momentum_score = self._score_momentum(df)
        volume_score = self._score_volume(df)
        
        # Weighted final score
        weights = {
            'technical': 0.30,
            'pattern': 0.20,
            'trend': 0.20,
            'momentum': 0.15,
            'volume': 0.15
        }
        
        final_score = (
            technical_score * weights['technical'] +
            pattern_score * weights['pattern'] +
            trend_score * weights['trend'] +
            momentum_score * weights['momentum'] +
            volume_score * weights['volume']
        )
        
        # Determine signal
        if final_score >= 70:
            signal = "BUY"
            stop_loss_pct = 0.02
            target_pct = 0.04
        elif final_score <= 30:
            signal = "SELL"
            stop_loss_pct = -0.02
            target_pct = -0.04
        else:
            signal = "HOLD"
            stop_loss_pct = 0.01
            target_pct = 0.02
        
        # Calculate levels
        entry = current_price
        stop_loss = entry * (1 - stop_loss_pct) if signal == "BUY" else entry * (1 + abs(stop_loss_pct))
        target = entry * (1 + target_pct) if signal == "BUY" else entry * (1 - abs(target_pct))
        risk_reward = abs((target - entry) / (entry - stop_loss)) if (entry - stop_loss) != 0 else 1.0
        
        # Confidence based on score
        confidence = int(final_score)
        
        # Risk assessment
        risk_level = self._assess_risk(technicals, df)
        
        return {
            "symbol": symbol,
            "signal": signal,
            "entry": round(entry, 2),
            "stop_loss": round(stop_loss, 2),
            "target": round(target, 2),
            "risk_reward": round(risk_reward, 2),
            "confidence": confidence,
            "risk_level": risk_level,
            "technical_score": int(technical_score),
            "timestamp": datetime.now().isoformat()
        }
    
    def _score_technicals(self, technicals: Dict) -> float:
        """Score based on technical indicators"""
        score = 50  # Neutral base
        
        # RSI (oversold = bullish, overbought = bearish)
        rsi = technicals.get('rsi', 50)
        if rsi < 30:
            score += 20
        elif rsi < 40:
            score += 10
        elif rsi > 70:
            score -= 20
        elif rsi > 60:
            score -= 10
        
        # MACD
        macd = technicals.get('macd', 0)
        macd_signal = technicals.get('macd_signal', 0)
        if macd > macd_signal:
            score += 15
        elif macd < macd_signal:
            score -= 15
        
        # Bollinger Bands
        current_price = technicals.get('bollinger_middle', 0)
        bb_lower = technicals.get('bollinger_lower', 0)
        bb_upper = technicals.get('bollinger_upper', 0)
        
        if current_price and bb_lower and current_price < bb_lower:
            score += 15  # Oversold
        elif current_price and bb_upper and current_price > bb_upper:
            score -= 15  # Overbought
        
        # ATR (volatility)
        atr = technicals.get('atr', 0)
        if atr > 2:  # High volatility
            score += 5
        
        return max(0, min(100, score))
    
    def _score_patterns(self, patterns: List) -> float:
        """Score based on detected patterns"""
        if not patterns:
            return 50
        
        score = 50
        for pattern in patterns:
            if pattern['direction'] == 'Bullish':
                score += 20 * pattern.get('confidence', 0.5)
            elif pattern['direction'] == 'Bearish':
                score -= 20 * pattern.get('confidence', 0.5)
        
        return max(0, min(100, score))
    
    def _score_trend(self, trend: str) -> float:
        """Score based on trend"""
        if trend == "Bullish":
            return 75
        elif trend == "Bearish":
            return 25
        else:
            return 50
    
    def _score_momentum(self, df: pd.DataFrame) -> float:
        """Score based on momentum indicators"""
        if df.empty or len(df) < 5:
            return 50
        
        # Price momentum
        returns = df['Close'].pct_change()
        recent_momentum = returns.iloc[-5:].mean() * 100
        
        if recent_momentum > 0.5:
            return 75
        elif recent_momentum > 0:
            return 60
        elif recent_momentum > -0.5:
            return 40
        else:
            return 25
    
    def _score_volume(self, df: pd.DataFrame) -> float:
        """Score based on volume analysis"""
        if df.empty or len(df) < 20:
            return 50
        
        avg_volume = df['Volume'].iloc[-20:].mean()
        current_volume = df['Volume'].iloc[-1]
        volume_ratio = current_volume / avg_volume
        
        price_change = df['Close'].pct_change().iloc[-1]
        
        # Volume confirms price movement
        if price_change > 0 and volume_ratio > 1.2:
            return 75  # Bullish volume confirmation
        elif price_change < 0 and volume_ratio > 1.2:
            return 25  # Bearish volume confirmation
        elif volume_ratio > 1.5:
            return 60
        else:
            return 50
    
    def _assess_risk(self, technicals: Dict, df: pd.DataFrame) -> str:
        """Assess risk level"""
        risk_score = 0
        
        # Volatility risk
        atr = technicals.get('atr', 0)
        price = technicals.get('bollinger_middle', 100)
        if price > 0 and atr / price > 0.03:
            risk_score += 2
        
        # Trend risk (sideways = higher risk)
        if technicals.get('trend') == "Sideways":
            risk_score += 1
        
        # RSI extreme risk
        rsi = technicals.get('rsi', 50)
        if rsi > 80 or rsi < 20:
            risk_score += 1
        
        if risk_score >= 3:
            return "HIGH"
        elif risk_score >= 2:
            return "MEDIUM"
        else:
            return "LOW"
    
    def backtest(self, df: pd.DataFrame, symbol: str) -> Dict:
        """Simple backtest of the strategy"""
        if df.empty or len(df) < 100:
            return {
                "accuracy": 0,
                "total_trades": 0,
                "win_rate": 0,
                "sharpe_ratio": 0
            }
        
        trades = []
        position = None
        entry_price = 0
        
        for i in range(50, len(df) - 5):
            window = df.iloc[i-50:i]
            current_price = df.iloc[i]['Close']
            
            # Generate signal for this point
            technicals = self._calculate_basic_technicals(window)
            signal_data = self.generate_signal(symbol, window, technicals, "OTHER")
            
            if signal_data and position is None:
                if signal_data['signal'] == 'BUY':
                    position = 'long'
                    entry_price = current_price
                elif signal_data['signal'] == 'SELL':
                    position = 'short'
                    entry_price = current_price
            
            elif position is not None:
                # Check exit 5 periods later
                future_price = df.iloc[i+5]['Close'] if i+5 < len(df) else current_price
                
                if position == 'long':
                    pnl = (future_price - entry_price) / entry_price
                else:
                    pnl = (entry_price - future_price) / entry_price
                
                trades.append(pnl)
                position = None
        
        if not trades:
            return {"accuracy": 0, "total_trades": 0, "win_rate": 0}
        
        win_trades = sum(1 for t in trades if t > 0)
        win_rate = win_trades / len(trades)
        avg_return = np.mean(trades)
        
        return {
            "accuracy": win_rate * 100,
            "total_trades": len(trades),
            "win_rate": win_rate * 100,
            "avg_return": avg_return * 100,
            "sharpe_ratio": avg_return / np.std(trades) if np.std(trades) > 0 else 0
        }
    
    def _calculate_basic_technicals(self, df: pd.DataFrame) -> Dict:
        """Quick technical calculation for backtest"""
        if df.empty:
            return {}
        
        close = df['Close'].values
        
        # Simple EMA
        ema_9 = np.mean(close[-9:]) if len(close) >= 9 else close[-1]
        ema_21 = np.mean(close[-21:]) if len(close) >= 21 else close[-1]
        
        # Simple RSI proxy
        returns = np.diff(close) / close[:-1]
        avg_gain = np.mean(returns[returns > 0]) if any(returns > 0) else 0
        avg_loss = abs(np.mean(returns[returns < 0])) if any(returns < 0) else 0
        rsi = 50 if avg_loss == 0 else 100 - (100 / (1 + avg_gain/avg_loss))
        
        return {
            "rsi": rsi,
            "trend": "Bullish" if ema_9 > ema_21 else "Bearish" if ema_9 < ema_21 else "Sideways",
            "patterns": []
        }