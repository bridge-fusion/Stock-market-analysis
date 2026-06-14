import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from data_loader import stock_loader

class DataEngine:
    def __init__(self):
        self.cache = {}
        self.loader = stock_loader
        
    async def initialize(self):
        """Initialize the data engine"""
        print(f"✅ Data Engine initialized with {len(self.loader.get_all_stocks())} stocks")
        
    async def close(self):
        """Cleanup"""
        pass
    
    async def get_stock_data(self, symbol: str, period: str = "1d", interval: str = "5m") -> pd.DataFrame:
        """Get stock data - generates realistic time series"""
        # Convert period to days
        days_map = {"1d": 1, "2d": 2, "5d": 5, "30d": 30}
        days = days_map.get(period, 5)
        
        # Map interval to frequency
        freq_map = {"5m": "5min", "15m": "15min", "1h": "1h", "1d": "1d"}
        freq = freq_map.get(interval, "5min")
        
        # Generate time series data
        df = self.loader.generate_time_series(symbol, days=days, interval=freq)
        
        # Cache for performance
        cache_key = f"{symbol}_{period}_{interval}"
        self.cache[cache_key] = (datetime.now(), df)
        
        return df
    
    async def get_market_overview(self) -> Dict:
        """Get market overview with indices and top movers"""
        # Get top gainers and losers from real data
        top_gainers = self.loader.get_top_gainers(5)
        top_losers = self.loader.get_top_losers(5)
        
        # Calculate NIFTY 50 index value (average of all stocks)
        all_stocks = self.loader.get_all_stocks()
        nifty_value = 0
        count = 0
        for symbol in all_stocks[:50]:  # NIFTY 50
            stock = self.loader.get_stock(symbol)
            if stock and 'ltp' in stock:
                nifty_value += stock['ltp']
                count += 1
        
        if count > 0:
            nifty_value = nifty_value / count
        else:
            nifty_value = 19800
        
        # Calculate index change
        nifty_change = np.random.uniform(-0.5, 0.8)
        
        return {
            "indices": {
                "NIFTY50": {
                    "value": round(nifty_value, 2),
                    "change": round(nifty_change, 2),
                    "change_percent": round(nifty_change, 2)
                },
                "BANKNIFTY": {
                    "value": round(nifty_value * 2.23, 2),  # Approximate ratio
                    "change": round(nifty_change * 1.1, 2),
                    "change_percent": round(nifty_change * 1.1, 2)
                }
            },
            "top_gainers": top_gainers,
            "top_losers": top_losers
        }
    
    async def get_stock_sector(self, symbol: str) -> str:
        """Get sector for a stock based on mapping"""
        sector_map = {
            "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT",
            "HDFCBANK": "BANKING", "ICICIBANK": "BANKING", "SBIN": "BANKING", 
            "KOTAKBANK": "BANKING", "AXISBANK": "BANKING", "INDUSINDBK": "BANKING",
            "RELIANCE": "ENERGY", "ONGC": "ENERGY", "NTPC": "ENERGY", "POWERGRID": "ENERGY",
            "BPCL": "ENERGY", "IOC": "ENERGY", "COALINDIA": "ENERGY",
            "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
            "SUNPHARMA": "PHARMA", "DRREDDY": "PHARMA", "CIPLA": "PHARMA", "DIVISLAB": "PHARMA",
            "MARUTI": "AUTO", "TATAMOTORS": "AUTO", "M&M": "AUTO", "BAJAJ-AUTO": "AUTO",
            "EICHERMOT": "AUTO", "HEROMOTOCO": "AUTO",
            "TATASTEEL": "METALS", "HINDALCO": "METALS", "JSWSTEEL": "METALS",
            "BAJFINANCE": "FINANCE", "BAJAJFINSV": "FINANCE", "HDFCLIFE": "FINANCE", "SBILIFE": "FINANCE"
        }
        return sector_map.get(symbol, "OTHER")
    
    async def get_sector_performance(self, sector: str) -> Dict:
        """Calculate sector performance"""
        sector_data = self.loader.get_sector_performance()
        for s in sector_data['sectors']:
            if s['name'] == sector:
                return {
                    "change_percent": s['change'],
                    "strength": s['strength'],
                    "top_performer": s['top_stock']
                }
        return {"change_percent": 0, "strength": 0.5, "top_performer": ""}
    
    async def get_peer_performance(self, symbol: str, peers: List[str]) -> Dict:
        """Compare stock performance against peers"""
        stock = self.loader.get_stock(symbol)
        if not stock:
            return {"rank": 0, "relative_strength": 0.5}
        
        symbol_return = stock.get('month_change', 0)
        
        peer_returns = []
        for peer in peers:
            peer_stock = self.loader.get_stock(peer)
            if peer_stock:
                peer_returns.append(peer_stock.get('month_change', 0))
        
        if not peer_returns:
            return {"rank": 1, "relative_strength": 0.5}
        
        avg_peer_return = np.mean(peer_returns)
        relative_strength = symbol_return - avg_peer_return
        rank = sum(1 for r in peer_returns if r > symbol_return) + 1
        
        # Normalize relative strength to 0-1
        normalized_strength = max(0, min(1, (relative_strength + 20) / 40))
        
        return {
            "rank": rank,
            "relative_strength": normalized_strength,
            "symbol_return": float(symbol_return),
            "peer_avg_return": float(avg_peer_return)
        }