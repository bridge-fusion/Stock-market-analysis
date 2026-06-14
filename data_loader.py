import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import os

class RealStockDataLoader:
    def __init__(self, csv_path: str = None):
        # Set default CSV path to same folder
        if csv_path is None:
            # Look for CSV file in current directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            possible_names = [
                "5_6156479462947954341.csv",
                "nifty50_data.csv",
                "stock_data.csv"
            ]
            
            for name in possible_names:
                test_path = os.path.join(current_dir, name)
                if os.path.exists(test_path):
                    csv_path = test_path
                    break
            
            if csv_path is None:
                csv_path = os.path.join(current_dir, "5_6156479462947954341.csv")
        
        self.csv_path = csv_path
        self.stock_data = {}
        self.load_data()
    
    def load_data(self):
        """Load and parse the CSV file"""
        try:
            if not os.path.exists(self.csv_path):
                print(f"⚠️ CSV file not found at: {self.csv_path}")
                print("Creating sample data structure...")
                self._create_sample_data()
                return
                
            df = pd.read_csv(self.csv_path)
            print(f"✅ Loaded {len(df)} stocks from CSV: {os.path.basename(self.csv_path)}")
            
            for _, row in df.iterrows():
                symbol = row['Symbol']
                
                # Clean the data (remove commas and convert to float)
                try:
                    open_price = self._clean_number(row['Open'])
                    high = self._clean_number(row['High'])
                    low = self._clean_number(row['Low'])
                    ltp = self._clean_number(row['LTP'])
                    change_percent = self._clean_number(row['% Chng'])
                    volume = self._clean_number(row['Volume (lacs)']) * 100000  # Convert to actual volume
                    turnover = self._clean_number(row['Turnover (crs.)']) * 10000000  # Convert to actual turnover
                    high_52w = self._clean_number(row['52w H'])
                    low_52w = self._clean_number(row['52w L'])
                    year_change = self._clean_number(row['365 d % chng'])
                    month_change = self._clean_number(row['30 d % chng'])
                    
                    self.stock_data[symbol] = {
                        'symbol': symbol,
                        'open': open_price,
                        'high': high,
                        'low': low,
                        'ltp': ltp,
                        'change_percent': change_percent,
                        'volume': volume,
                        'turnover': turnover,
                        'high_52w': high_52w,
                        'low_52w': low_52w,
                        'year_change': year_change,
                        'month_change': month_change
                    }
                except Exception as e:
                    print(f"Warning: Could not parse {symbol}: {e}")
                    
            print(f"✅ Successfully processed {len(self.stock_data)} stocks")
            
            # Print sample of loaded data
            if len(self.stock_data) > 0:
                sample_symbol = list(self.stock_data.keys())[0]
                sample = self.stock_data[sample_symbol]
                print(f"📊 Sample data for {sample_symbol}: ₹{sample['ltp']:.2f} ({sample['change_percent']:.2f}%)")
            
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            self._create_sample_data()
    
    def _clean_number(self, value):
        """Clean and convert number values"""
        if pd.isna(value):
            return 0.0
        if isinstance(value, str):
            # Remove commas, quotes, and percentage signs
            value = value.replace(',', '').replace('"', '').replace('%', '').strip()
        try:
            return float(value)
        except:
            return 0.0
    
    def _create_sample_data(self):
        """Create sample data if CSV not found"""
        print("Creating sample stock data...")
        sample_stocks = ['RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK', 'WIPRO', 'HCLTECH']
        for symbol in sample_stocks:
            base_price = np.random.uniform(500, 5000)
            self.stock_data[symbol] = {
                'symbol': symbol,
                'ltp': base_price,
                'change_percent': np.random.uniform(-5, 5),
                'volume': np.random.randint(100000, 10000000),
                'turnover': np.random.randint(100, 10000),
                'high_52w': base_price * 1.2,
                'low_52w': base_price * 0.8,
                'year_change': np.random.uniform(-20, 100),
                'month_change': np.random.uniform(-15, 15)
            }
        print(f"✅ Created {len(self.stock_data)} sample stocks")
    
    def get_stock(self, symbol: str) -> Dict:
        """Get stock data by symbol"""
        return self.stock_data.get(symbol.upper())
    
    def get_all_stocks(self) -> List[str]:
        """Get all stock symbols"""
        return list(self.stock_data.keys())
    
    def get_top_gainers(self, n: int = 5) -> List[Dict]:
        """Get top gaining stocks"""
        stocks = [s for s in self.stock_data.values() if s.get('change_percent', 0) is not None]
        sorted_stocks = sorted(stocks, key=lambda x: x.get('change_percent', -100), reverse=True)
        return [{'symbol': s['symbol'], 'price': s['ltp'], 'change_percent': s['change_percent']} 
                for s in sorted_stocks[:n]]
    
    def get_top_losers(self, n: int = 5) -> List[Dict]:
        """Get top losing stocks"""
        stocks = [s for s in self.stock_data.values() if s.get('change_percent', 0) is not None]
        sorted_stocks = sorted(stocks, key=lambda x: x.get('change_percent', 100))
        return [{'symbol': s['symbol'], 'price': s['ltp'], 'change_percent': s['change_percent']} 
                for s in sorted_stocks[:n]]
    
    def get_sector_performance(self) -> Dict:
        """Calculate sector performance based on stock data"""
        sectors = {
            'IT': ['TCS', 'INFY', 'WIPRO', 'HCLTECH', 'TECHM'],
            'BANKING': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'KOTAKBANK', 'AXISBANK', 'INDUSINDBK'],
            'ENERGY': ['RELIANCE', 'ONGC', 'NTPC', 'POWERGRID', 'BPCL', 'IOC', 'COALINDIA'],
            'FMCG': ['HINDUNILVR', 'ITC', 'NESTLEIND', 'BRITANNIA'],
            'PHARMA': ['SUNPHARMA', 'DRREDDY', 'CIPLA', 'DIVISLAB'],
            'AUTO': ['MARUTI', 'TATAMOTORS', 'M&M', 'BAJAJ-AUTO', 'EICHERMOT', 'HEROMOTOCO'],
            'METALS': ['TATASTEEL', 'HINDALCO', 'JSWSTEEL'],
            'FINANCE': ['BAJFINANCE', 'BAJAJFINSV', 'HDFCLIFE', 'SBILIFE']
        }
        
        sector_data = []
        for sector, symbols in sectors.items():
            changes = []
            for symbol in symbols:
                stock = self.get_stock(symbol)
                if stock and 'change_percent' in stock:
                    changes.append(stock['change_percent'])
            
            if changes:
                avg_change = np.mean(changes)
                strength = max(0, min(1, (avg_change + 5) / 10))  # Normalize
                
                # Find top performer in sector
                top_performer = symbols[0]
                best_change = -100
                for symbol in symbols:
                    stock = self.get_stock(symbol)
                    if stock and stock.get('change_percent', -100) > best_change:
                        best_change = stock['change_percent']
                        top_performer = symbol
                
                sector_data.append({
                    'name': sector,
                    'change': round(avg_change, 2),
                    'strength': round(strength, 2),
                    'top_stock': top_performer
                })
        
        return {'sectors': sector_data}
    
    def generate_time_series(self, symbol: str, days: int = 30, interval: str = '5min') -> pd.DataFrame:
        """Generate realistic time series data based on current stock price"""
        stock = self.get_stock(symbol)
        if not stock:
            return pd.DataFrame()
        
        base_price = stock['ltp']
        volatility = abs(stock.get('change_percent', 0)) / 100
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        if interval == '5min':
            dates = pd.date_range(start=start_date, end=end_date, freq='5min')
        elif interval == '1d':
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
        else:
            dates = pd.date_range(start=start_date, end=end_date, freq='15min')
        
        # Generate realistic price movements
        np.random.seed(hash(symbol) % 2**32)
        
        # Add drift based on year change
        drift = stock.get('year_change', 0) / 100 / 252  # Daily drift
        
        # Generate returns
        returns = np.random.randn(len(dates)) * (volatility / 100) + drift / 100
        prices = base_price * np.exp(np.cumsum(returns))
        
        # Generate OHLC data
        ohlc_data = []
        for i in range(len(dates)):
            open_price = prices[i]
            close_price = prices[i] * (1 + np.random.randn() * (volatility / 50))
            high_price = max(open_price, close_price) * (1 + abs(np.random.randn() * (volatility / 100)))
            low_price = min(open_price, close_price) * (1 - abs(np.random.randn() * (volatility / 100)))
            
            ohlc_data.append({
                'Open': open_price,
                'High': high_price,
                'Low': low_price,
                'Close': close_price,
                'Volume': stock['volume'] * np.random.uniform(0.5, 1.5)
            })
        
        df = pd.DataFrame(ohlc_data, index=dates)
        return df

# Initialize global loader
stock_loader = RealStockDataLoader()