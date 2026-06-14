import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, Optional
import joblib
import os

class StockPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.model_dir = "data/models"
        os.makedirs(self.model_dir, exist_ok=True)
        self.n_features = 10  # Fixed number of features
    
    def train_all_stocks(self):
        """Train models for all major stocks"""
        stocks = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "WIPRO", "HCLTECH", "WIPRO"]
        
        for symbol in stocks:
            try:
                self.train_model(symbol)
                print(f"Trained model for {symbol}")
            except Exception as e:
                print(f"Error training {symbol}: {e}")
    
    def train_model(self, symbol: str, force_retrain: bool = False):
        """Train ML model for a specific stock"""
        model_path = f"{self.model_dir}/{symbol}_model.pkl"
        scaler_path = f"{self.model_dir}/{symbol}_scaler.pkl"
        
        # Skip if model exists and not force retrain
        if not force_retrain and os.path.exists(model_path):
            try:
                self.models[symbol] = joblib.load(model_path)
                self.scalers[symbol] = joblib.load(scaler_path)
                return
            except:
                pass
        
        # Generate training data with 10 features
        X, y = self._generate_training_data(symbol)
        
        if len(X) < 100:
            print(f"Not enough data for {symbol}, using default model")
            return
        
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train ensemble of models
        models = []
        
        # XGBoost
        try:
            xgb_model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
            xgb_model.fit(X_train_scaled, y_train)
            models.append(('xgb', xgb_model))
        except Exception as e:
            print(f"XGBoost failed for {symbol}: {e}")
        
        # LightGBM
        try:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                verbose=-1
            )
            lgb_model.fit(X_train_scaled, y_train)
            models.append(('lgb', lgb_model))
        except Exception as e:
            print(f"LightGBM failed for {symbol}: {e}")
        
        # Random Forest
        try:
            rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
            rf_model.fit(X_train_scaled, y_train)
            models.append(('rf', rf_model))
        except Exception as e:
            print(f"Random Forest failed for {symbol}: {e}")
        
        # Store models
        self.models[symbol] = models
        self.scalers[symbol] = scaler
        
        # Save models
        try:
            joblib.dump(models, model_path)
            joblib.dump(scaler, scaler_path)
        except:
            pass
    
    def _generate_training_data(self, symbol: str, num_samples: int = 1000):
        """Generate synthetic training data with 10 features"""
        np.random.seed(hash(symbol) % 2**32)
        
        # Generate features (10 features)
        X = []
        y = []
        
        for _ in range(num_samples):
            # Feature 0: RSI (0-100)
            rsi = np.random.uniform(20, 80)
            
            # Feature 1: MACD (-5 to 5)
            macd = np.random.uniform(-5, 5)
            
            # Feature 2: MACD Signal (-5 to 5)
            macd_signal = np.random.uniform(-5, 5)
            
            # Feature 3: EMA Trend (-3 to 3)
            ema_trend = np.random.uniform(-3, 3)
            
            # Feature 4: Volume Ratio (0.5 to 1.5)
            volume_ratio = np.random.uniform(0.5, 1.5)
            
            # Feature 5: ATR (0.5 to 3)
            atr = np.random.uniform(0.5, 3)
            
            # Feature 6: Bollinger Position (-2 to 2)
            bb_position = np.random.uniform(-2, 2)
            
            # Feature 7: NIFTY Trend (-2 to 2)
            nifty_trend = np.random.uniform(-2, 2)
            
            # Feature 8: Sector Strength (0 to 1)
            sector_strength = np.random.uniform(0, 1)
            
            # Feature 9: Peer Strength (0 to 1)
            peer_strength = np.random.uniform(0, 1)
            
            # Feature vector with exactly 10 features
            features = [rsi, macd, macd_signal, ema_trend, volume_ratio, 
                       atr, bb_position, nifty_trend, sector_strength, peer_strength]
            
            # Generate target (price direction: 1 for up, 0 for down)
            score = (
                (rsi - 50) / 50 * 0.3 +
                macd * 0.2 +
                ema_trend * 0.2 +
                (1 - bb_position) * 0.1 +
                sector_strength * 0.1 +
                peer_strength * 0.1
            )
            
            # Add noise
            score += np.random.normal(0, 0.3)
            
            # Probability of upward movement
            prob_up = 1 / (1 + np.exp(-score))
            
            # Generate target
            target = 1 if np.random.random() < prob_up else 0
            
            X.append(features)
            y.append(target)
        
        return np.array(X), np.array(y)
    
    def predict(self, symbol: str, df: pd.DataFrame) -> Dict:
        """Make prediction for a stock"""
        # Check if model exists, if not train it
        if symbol not in self.models:
            self.train_model(symbol)
        
        # Extract features from latest data (returns 10 features)
        features = self._extract_features(df)
        
        if features is None:
            # Return default prediction
            return {
                "direction": "NEUTRAL",
                "confidence": 50,
                "next_15min": "NEUTRAL",
                "next_1hour": "NEUTRAL",
                "intraday_trend": "SIDEWAYS"
            }
        
        # Check if we have a trained model for this symbol
        if symbol not in self.models or not self.models[symbol]:
            # Return prediction based on simple technical analysis
            return self._simple_prediction(df, features)
        
        try:
            # Scale features
            scaler = self.scalers[symbol]
            features_scaled = scaler.transform([features])
            
            # Get predictions from ensemble
            predictions = []
            probabilities = []
            
            for name, model in self.models[symbol]:
                try:
                    pred = model.predict(features_scaled)[0]
                    prob = model.predict_proba(features_scaled)[0]
                    predictions.append(pred)
                    probabilities.append(prob[1] if len(prob) > 1 else 0.5)
                except:
                    continue
            
            if not predictions:
                return self._simple_prediction(df, features)
            
            # Ensemble voting (majority)
            final_prediction = 1 if sum(predictions) >= len(predictions)/2 else 0
            avg_confidence = np.mean(probabilities) * 100
            
            # Determine direction
            if final_prediction == 1 and avg_confidence > 60:
                direction = "UP"
            elif final_prediction == 0 and avg_confidence > 60:
                direction = "DOWN"
            else:
                direction = "NEUTRAL"
            
            return {
                "direction": direction,
                "confidence": int(avg_confidence),
                "next_15min": "UP" if final_prediction == 1 and avg_confidence > 55 else "DOWN" if final_prediction == 0 and avg_confidence > 55 else "NEUTRAL",
                "next_1hour": "UP" if final_prediction == 1 and avg_confidence > 50 else "DOWN" if final_prediction == 0 and avg_confidence > 50 else "NEUTRAL",
                "intraday_trend": "BULLISH" if final_prediction == 1 and avg_confidence > 65 else "BEARISH" if final_prediction == 0 and avg_confidence > 65 else "SIDEWAYS"
            }
            
        except Exception as e:
            print(f"Prediction error for {symbol}: {e}")
            return self._simple_prediction(df, features)
    
    def _simple_prediction(self, df: pd.DataFrame, features: np.ndarray) -> Dict:
        """Simple prediction based on technical indicators"""
        # Use RSI and MACD for simple prediction
        rsi = features[0] if len(features) > 0 else 50
        macd = features[1] if len(features) > 1 else 0
        
        # Simple rules
        if rsi < 30 and macd > 0:
            direction = "UP"
            confidence = 70
        elif rsi > 70 and macd < 0:
            direction = "DOWN"
            confidence = 70
        elif rsi < 40:
            direction = "UP"
            confidence = 60
        elif rsi > 60:
            direction = "DOWN"
            confidence = 60
        else:
            direction = "NEUTRAL"
            confidence = 50
        
        return {
            "direction": direction,
            "confidence": confidence,
            "next_15min": direction if confidence > 60 else "NEUTRAL",
            "next_1hour": direction if confidence > 55 else "NEUTRAL",
            "intraday_trend": "BULLISH" if direction == "UP" and confidence > 65 else "BEARISH" if direction == "DOWN" and confidence > 65 else "SIDEWAYS"
        }
    
    def _extract_features(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """Extract exactly 10 features from OHLCV data"""
        if df.empty or len(df) < 20:
            return None
        
        close = df['Close'].values
        high = df['High'].values
        low = df['Low'].values
        volume = df['Volume'].values
        
        # Feature 0: RSI
        rsi = self._calculate_rsi_simple(close)
        
        # Feature 1: MACD
        macd = self._calculate_macd_simple(close)
        
        # Feature 2: MACD Signal (simplified)
        macd_signal = macd * 0.8  # Approximation
        
        # Feature 3: EMA Trend
        ema_9 = np.mean(close[-9:]) if len(close) >= 9 else close[-1]
        ema_21 = np.mean(close[-21:]) if len(close) >= 21 else close[-1]
        ema_trend = (ema_9 - ema_21) / ema_21 * 100 if ema_21 > 0 else 0
        
        # Feature 4: Volume Ratio
        avg_volume = np.mean(volume[-20:]) if len(volume) >= 20 else volume[-1]
        volume_ratio = volume[-1] / avg_volume if avg_volume > 0 else 1
        
        # Feature 5: ATR (simplified)
        high_low = high[-1] - low[-1]
        high_close = abs(high[-1] - close[-2]) if len(close) > 1 else high_low
        low_close = abs(low[-1] - close[-2]) if len(close) > 1 else high_low
        atr = np.mean([high_low, high_close, low_close]) / close[-1] * 100
        
        # Feature 6: Bollinger Position
        sma_20 = np.mean(close[-20:]) if len(close) >= 20 else close[-1]
        std_20 = np.std(close[-20:]) if len(close) >= 20 else close[-1] * 0.02
        bb_position = (close[-1] - sma_20) / std_20 if std_20 > 0 else 0
        bb_position = max(-2, min(2, bb_position))  # Clip to -2 to 2
        
        # Feature 7: NIFTY Trend (placeholder based on stock movement)
        price_change = (close[-1] - close[-5]) / close[-5] * 100 if len(close) >= 5 else 0
        nifty_trend = max(-2, min(2, price_change / 2))
        
        # Feature 8: Sector Strength (placeholder)
        sector_strength = 0.5 + (rsi - 50) / 100  # Rough approximation
        
        # Feature 9: Peer Strength (placeholder)
        peer_strength = 0.5 + (price_change / 10)
        peer_strength = max(0, min(1, peer_strength))
        
        # Return exactly 10 features
        features = np.array([
            float(rsi),
            float(macd),
            float(macd_signal),
            float(ema_trend),
            float(volume_ratio),
            float(atr),
            float(bb_position),
            float(nifty_trend),
            float(sector_strength),
            float(peer_strength)
        ])
        
        return features
    
    def _calculate_rsi_simple(self, prices, period=14):
        """Calculate RSI indicator"""
        if len(prices) < period + 1:
            return 50
        
        deltas = np.diff(prices[-period-1:])
        gains = deltas[deltas > 0].sum() / period
        losses = -deltas[deltas < 0].sum() / period
        
        if losses == 0:
            return 100
        if gains == 0:
            return 0
        
        rs = gains / losses
        rsi = 100 - (100 / (1 + rs))
        
        return max(0, min(100, rsi))
    
    def _calculate_macd_simple(self, prices):
        """Calculate simplified MACD"""
        if len(prices) < 26:
            return 0
        
        ema_12 = np.mean(prices[-12:]) if len(prices) >= 12 else prices[-1]
        ema_26 = np.mean(prices[-26:]) if len(prices) >= 26 else prices[-1]
        
        macd = ema_12 - ema_26
        # Normalize by price
        macd_normalized = macd / prices[-1] * 100 if prices[-1] > 0 else 0
        
        return max(-5, min(5, macd_normalized))