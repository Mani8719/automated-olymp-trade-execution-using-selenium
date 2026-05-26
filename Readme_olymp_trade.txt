Markdown
# Olymp Trade Automated Trading Bot 📈🤖

An automated trading bot for Olymp Trade that fetches live market data via the Twelve Data API, evaluates complex technical indicator strategies, and physically executes trades directly in your Chrome browser using Selenium WebDriver.

## ✨ Features
* **Automated Data Fetching:** Pulls 1-minute historical candle data using the Twelve Data API.
* **Advanced Technical Analysis:** Calculates and evaluates multiple indicators simultaneously:
  * Simple Moving Average (SMA)
  * Relative Strength Index (RSI)
  * Stochastic Oscillator
  * Moving Average Convergence Divergence (MACD)
  * Donchian Channels
  * Average True Range (ATR) for volatility checks.
* **Browser Automation:** Uses Selenium to open Olymp Trade, wait for your manual login, and automatically click the "Up" (Buy) or "Down" (Sell) buttons when a strong setup is found.
* **Paper & Live Trading Modes:** Test your strategy safely in "Paper Mode" (logging signals without clicking) or enable "Live Mode" for actual execution.
* **Automated Risk Management:** Halts trading automatically if it hits a maximum number of consecutive losses or fails to maintain a minimum win rate over a rolling window.
* **Trade Journaling:** Logs all entries, exits, scores, and results automatically to a `trade_journal.csv` file.

---

## 🛠️ Prerequisites

Before you begin, ensure you have the following installed:
1. **Python 3.8+**
2. **Google Chrome Browser:** Must be installed on your machine.
3. **Twelve Data API Key:** The script has a default key, but it is highly recommended to get your own free API key from https://twelvedata.com/

---

## 🚀 Installation

**1. Clone the repository**
```bash
git clone [https://github.com/yourusername/automated-olymp-trade-execution-using-selenium.git](https://github.com/yourusername/automated-olymp-trade-execution-using-selenium.git)
cd automated-olymp-trade-execution-using-selenium
2. Create a virtual environment (Recommended)

Bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
3. Install dependencies
Create a requirements.txt file with the following content, or install them directly:

Bash
pip install numpy pandas requests selenium
⚙️ Configuration
The bot is highly customizable via Environment Variables. If not set, it defaults to the values inside the Config dataclass. You can set these in your terminal before running the script.

Key Configurations
Variable	Default	Description
ASSET	EUR/USD	The currency pair or asset to trade.
TRADE_DURATION_MINS	2	Duration of the trade in minutes.
TRADE_INTERVAL_SECONDS	120	How often the bot checks for a new setup.
LIVE_TRADING	False	Set to True to enable actual browser clicking.
MIN_SCORE	82	Minimum strategy score required to place a trade.
MAX_CONSECUTIVE_LOSSES	2	Stops the bot if this many losses happen in a row.
💻 Usage
1. Run the Bot
Execute the script from your terminal:

Bash
python main.py
(Note: Replace main.py with whatever you named your python file).

2. Browser Initialization

A Google Chrome window will automatically open and navigate to Olymp Trade.

Important: You must manually log into your Olymp Trade account, select the correct asset (e.g., EUR/USD), and set your trade duration (e.g., 2 minutes) and trade amount in the browser UI.

3. Start Trading

Look at your terminal window. The bot will pause and ask:

Type LIVE for real clicks, or just ENTER for paper mode...

Press ENTER to safely test the bot (Paper Mode).

Type LIVE and press Enter if you want the bot to physically click the Buy/Sell buttons on your screen.

4. Monitoring

The bot will output signal logs to the console every interval.

Check the generated trade_journal.csv file in your directory to view your trading history and performance.

5. Stopping the Bot

Press Ctrl + C in your terminal to safely stop the script at any time.

⚠️ Disclaimer & Risk Warning
USE AT YOUR OWN RISK. Trading binary options, forex, and other financial instruments involves significant risk of loss and is not suitable for all investors. This bot is provided for educational and experimental purposes only. The creators and contributors of this repository are not responsible for any financial losses incurred while using this software. Always test strategies thoroughly on a demo account before risking real money.