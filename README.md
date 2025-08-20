# Options Screener

A hedge-fund-grade options scanner with Streamlit GUI featuring real-time quotes, advanced regime analysis, Monte Carlo simulations, and AI-powered explanations.

## Features

- **Real-time Quotes**: Live options and stock quotes via Polygon WebSockets or yfinance polling
- **Advanced Regime Analysis**: Market regime detection using multiple indicators
- **Monte Carlo Simulations**: Risk assessment and probability calculations
- **AI-Powered Explanations**: Groq-powered trade analysis and news briefs
- **News & Analyst Integration**: Free sentiment analysis and analyst recommendations
- **Multiple Strategies**: Long calls/puts, bull/bear spreads, and more
- **Live Repricing**: Real-time option pricing updates
- **Enhanced UI**: Beautiful charts, payoff diagrams, and interactive features

## Requirements

```bash
pip install yfinance pandas numpy requests beautifulsoup4 pytz python-dateutil tabulate streamlit matplotlib openai websocket-client python-dotenv
# Optional (improves sentiment analysis):
pip install vaderSentiment
```

## Environment Variables

Create a `.env` file with your API keys:

```
GROQ_API_KEY="your_groq_key_here"
POLYGON_API_KEY="your_polygon_key_here"
```

## Usage

### Streamlit GUI
```bash
streamlit run morning_options_scanner_1.py
```

### Command Line
```bash
# Run a single scan
python morning_options_scanner_1.py --run-once --limit 100

# Custom parameters
python morning_options_scanner_1.py --run-once --budget 500 --horizon-days 3 --workers 8
```

## Key Components

- **Universe Fetching**: S&P 500 and NASDAQ-100 symbols from Wikipedia
- **Options Chain Analysis**: Real-time options data with Greeks calculations
- **Strategy Generation**: Automated generation of profitable option strategies
- **Risk Management**: Monte Carlo simulations and probability analysis
- **News Integration**: Sentiment analysis from multiple news sources
- **Live Quotes**: Real-time pricing via Polygon or yfinance

## File Structure

- `morning_options_scanner_1.py` - Main scanner application
- `.env` - Environment variables (API keys)
- `picks_log.csv` - Historical scan results
- `.options_cache/` - Cached options chain data
- `.llm_cache/` - Cached AI responses

## License

MIT License