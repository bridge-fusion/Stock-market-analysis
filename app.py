from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from data_engine import DataEngine
from technical_indicators import TechnicalAnalyzer
from ml_model import StockPredictor
from signal_generator import SignalGenerator
from data_loader import stock_loader
import asyncio
from contextlib import asynccontextmanager

# Initialize components
data_engine = DataEngine()
tech_analyzer = TechnicalAnalyzer()
predictor = StockPredictor()
signal_generator = SignalGenerator()

# Global cache for real-time data
market_cache = {}
last_update = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Train models and load initial data
    print("Initializing Stock Market Platform...")
    await data_engine.initialize()
    print(f"✅ Loaded {len(stock_loader.get_all_stocks())} stocks from CSV")
    print("Training ML models...")
    predictor.train_all_stocks()
    print("Platform ready!")
    yield
    # Shutdown: Cleanup
    await data_engine.close()

app = FastAPI(title="Indian Stock Market Analysis Platform", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper function to get stock sector
def get_stock_sector(symbol: str) -> str:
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

@app.get("/")
async def root():
    return {
        "message": "Indian Stock Market Analysis Platform", 
        "status": "running",
        "csv_loaded": len(stock_loader.get_all_stocks()),
        "endpoints": {
            "dashboard": "/dashboard",
            "docs": "/docs",
            "market_overview": "/api/market/overview",
            "signals": "/api/signals/live",
            "all_stocks": "/api/stocks/all"
        }
    }

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy", 
        "timestamp": datetime.now().isoformat(),
        "stocks_loaded": len(stock_loader.get_all_stocks())
    }

@app.get("/api/market/overview")
async def get_market_overview():
    """Get market indices and top movers"""
    global market_cache, last_update
    
    # Update cache every 30 seconds
    if last_update is None or (datetime.now() - last_update).seconds > 30:
        market_cache = await data_engine.get_market_overview()
        last_update = datetime.now()
    
    return market_cache

@app.get("/api/stock/{symbol}")
async def get_stock_details(symbol: str):
    """Get detailed stock analysis"""
    symbol = symbol.upper()
    
    # Check if stock exists in CSV
    stock_data = stock_loader.get_stock(symbol)
    if not stock_data:
        raise HTTPException(status_code=404, detail=f"Stock {symbol} not found in CSV")
    
    # Fetch stock time series data
    df = await data_engine.get_stock_data(symbol, period="5d", interval="5m")
    if df.empty:
        df = stock_loader.generate_time_series(symbol, days=5)
    
    # Calculate technical indicators
    tech_indicators = tech_analyzer.calculate_all(df)
    
    # Get latest values from CSV
    current_price = stock_data['ltp']
    change_percent = stock_data.get('change_percent', 0)
    volume = stock_data.get('volume', 0)
    
    # Get prediction
    prediction = predictor.predict(symbol, df)
    
    # Get sector info
    sector = get_stock_sector(symbol)
    
    # Get sector performance
    sector_data = await data_engine.get_sector_performance(sector)
    
    # Get peer comparison (find peers in same sector)
    peers = [s for s in stock_loader.get_all_stocks() if get_stock_sector(s) == sector and s != symbol][:5]
    peer_performance = await data_engine.get_peer_performance(symbol, peers)
    
    return {
        "symbol": symbol,
        "sector": sector,
        "current_price": current_price,
        "change_percent": change_percent,
        "volume": volume,
        "high_52w": stock_data.get('high_52w', 0),
        "low_52w": stock_data.get('low_52w', 0),
        "year_change": stock_data.get('year_change', 0),
        "month_change": stock_data.get('month_change', 0),
        "technicals": tech_indicators,
        "prediction": prediction,
        "sector_performance": sector_data,
        "peer_rank": peer_performance.get("rank", 0),
        "relative_strength": peer_performance.get("relative_strength", 0.5),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/api/signals/live")
async def get_live_signals():
    """Get live trading signals for all stocks"""
    signals = []
    all_stocks = stock_loader.get_all_stocks()
    
    for symbol in all_stocks[:20]:  # Limit to top 20 for performance
        try:
            stock_data = stock_loader.get_stock(symbol)
            if not stock_data:
                continue
                
            df = await data_engine.get_stock_data(symbol, period="2d", interval="15m")
            if df.empty:
                df = stock_loader.generate_time_series(symbol, days=2, interval='15min')
            
            if not df.empty:
                tech_indicators = tech_analyzer.calculate_all(df)
                
                # Generate signal
                sector = get_stock_sector(symbol)
                signal = signal_generator.generate_signal(
                    symbol, 
                    df, 
                    tech_indicators, 
                    sector
                )
                
                if signal and signal.get("confidence", 0) > 65:  # Only show high confidence
                    # Add real price from CSV
                    signal['entry'] = stock_data['ltp']
                    signals.append(signal)
        except Exception as e:
            print(f"Error processing {symbol}: {e}")
        
        await asyncio.sleep(0.05)  # Rate limiting
    
    # Sort by confidence
    signals.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    
    return {
        "signals": signals[:10],  # Top 10 signals
        "total_signals": len(signals),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/api/sector/performance")
async def get_sector_performance():
    """Get sector-wise performance heatmap"""
    sector_data = stock_loader.get_sector_performance()
    return sector_data

@app.get("/api/predict/{symbol}")
async def get_prediction(symbol: str):
    """Get ML model prediction"""
    symbol = symbol.upper()
    
    # Check if stock exists
    if not stock_loader.get_stock(symbol):
        raise HTTPException(status_code=404, detail=f"Stock {symbol} not found")
    
    df = await data_engine.get_stock_data(symbol, period="5d", interval="5m")
    if df.empty:
        df = stock_loader.generate_time_series(symbol, days=5)
    
    if df.empty:
        raise HTTPException(status_code=404, detail="No data available")
    
    prediction = predictor.predict(symbol, df)
    return {
        "symbol": symbol,
        "prediction": prediction,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/api/stocks/all")
async def get_all_stocks():
    """Get all stocks from CSV"""
    stocks = []
    for symbol in stock_loader.get_all_stocks():
        stock = stock_loader.get_stock(symbol)
        if stock:
            stocks.append({
                "symbol": symbol,
                "ltp": stock['ltp'],
                "change_percent": stock.get('change_percent', 0),
                "volume": stock.get('volume', 0),
                "turnover": stock.get('turnover', 0),
                "high_52w": stock.get('high_52w', 0),
                "low_52w": stock.get('low_52w', 0),
                "year_change": stock.get('year_change', 0),
                "month_change": stock.get('month_change', 0)
            })
    return {"stocks": stocks, "total": len(stocks)}

@app.get("/api/stocks/top-gainers")
async def get_top_gainers():
    """Get top gaining stocks"""
    return {"gainers": stock_loader.get_top_gainers(10)}

@app.get("/api/stocks/top-losers")
async def get_top_losers():
    """Get top losing stocks"""
    return {"losers": stock_loader.get_top_losers(10)}

@app.get("/api/stats/summary")
async def get_market_summary():
    """Get market summary statistics"""
    stocks = stock_loader.get_all_stocks()
    changes = []
    volumes = []
    year_changes = []
    
    for symbol in stocks:
        stock = stock_loader.get_stock(symbol)
        if stock:
            if 'change_percent' in stock:
                changes.append(stock['change_percent'])
            if 'volume' in stock:
                volumes.append(stock['volume'])
            if 'year_change' in stock:
                year_changes.append(stock['year_change'])
    
    gainers = len([c for c in changes if c > 0])
    losers = len([c for c in changes if c < 0])
    
    return {
        "total_stocks": len(stocks),
        "avg_change": round(np.mean(changes), 2) if changes else 0,
        "max_gainer": round(max(changes), 2) if changes else 0,
        "max_loser": round(min(changes), 2) if changes else 0,
        "total_volume": sum(volumes) if volumes else 0,
        "gainers": gainers,
        "losers": losers,
        "advance_decline_ratio": round(gainers / losers, 2) if losers > 0 else 0,
        "avg_year_change": round(np.mean(year_changes), 2) if year_changes else 0
    }

@app.get("/dashboard", response_class=HTMLResponse)
async def get_dashboard():
    """Serve the dashboard HTML"""
    try:
        # Open with UTF-8 encoding
        with open("static/dashboard.html", "r", encoding="utf-8") as f:
            content = f.read()
        return HTMLResponse(content=content)
    except FileNotFoundError:
        # Fallback simple dashboard
        fallback_html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Stock Market Platform</title>
            <style>
                body { font-family: Arial; background: #0a0a0a; color: white; padding: 20px; }
                .card { background: #1a1a2e; padding: 20px; border-radius: 10px; margin: 10px 0; }
                .positive { color: #10b981; }
                .negative { color: #ef4444; }
                button { background: #3b82f6; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
                button:hover { background: #2563eb; }
            </style>
        </head>
        <body>
            <h1>📊 Indian Stock Market Platform</h1>
            <div class="card">
                <h2>✅ Platform is Running!</h2>
                <p>CSV Data Loaded Successfully</p>
                <button onclick="loadData()">Load Market Data</button>
                <div id="data"></div>
            </div>
            <script>
                async function loadData() {
                    const response = await fetch('/api/stats/summary');
                    const data = await response.json();
                    document.getElementById('data').innerHTML = '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
                }
                loadData();
            </script>
        </body>
        </html>
        """
        return HTMLResponse(content=fallback_html)

# Background task for real-time updates
@app.on_event("startup")
async def start_background_tasks():
    asyncio.create_task(update_market_data())

async def update_market_data():
    """Background task to update market data"""
    while True:
        try:
            global market_cache, last_update
            market_cache = await data_engine.get_market_overview()
            last_update = datetime.now()
            await asyncio.sleep(30)  # Update every 30 seconds
        except Exception as e:
            print(f"Error updating market data: {e}")
            await asyncio.sleep(60)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)