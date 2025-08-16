import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# --- User input ---
ticker = input("Enter stock ticker (e.g., AAPL, TSLA, RELIANCE.NS): ")

# --- Download data ---
data = yf.download(ticker, period="6mo", interval="1d")
if data.empty:
    print(f"❌ No data found for {ticker}")
    exit()

# --- Fix multi-index columns if present ---
if isinstance(data.columns, pd.MultiIndex):
    data.columns = [col[0] for col in data.columns]

data = data.reset_index()
data["Close"] = pd.to_numeric(data["Close"], errors="coerce")
data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce")
data = data.dropna(subset=["Close", "Volume"])

# --- Indicators ---
data["SMA20"] = data["Close"].rolling(20).mean()
data["SMA50"] = data["Close"].rolling(50).mean()

delta = data["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
data["RSI"] = 100 - (100 / (1 + rs))

obv = [0]
for i in range(1, len(data)):
    if data["Close"].iloc[i] > data["Close"].iloc[i-1]:
        obv.append(obv[-1] + data["Volume"].iloc[i])
    elif data["Close"].iloc[i] < data["Close"].iloc[i-1]:
        obv.append(obv[-1] - data["Volume"].iloc[i])
    else:
        obv.append(obv[-1])
data["OBV"] = obv

# --- Signals ---
data["Signal"] = "HOLD"
data.loc[(data["RSI"] < 30) & (data["SMA20"] > data["SMA50"]), "Signal"] = "BUY"
data.loc[(data["RSI"] > 70) & (data["SMA20"] < data["SMA50"]), "Signal"] = "SELL"

latest = data.iloc[-1]

# --- Probabilities ---
buy_prob = 0
sell_prob = 0
if latest["RSI"] < 30: buy_prob += 50
elif latest["RSI"] > 70: sell_prob += 50
if latest["SMA20"] > latest["SMA50"]: buy_prob += 30
elif latest["SMA20"] < latest["SMA50"]: sell_prob += 30
if latest["OBV"] > data["OBV"].iloc[-2]: buy_prob += 10
elif latest["OBV"] < data["OBV"].iloc[-2]: sell_prob += 10
buy_prob = min(buy_prob, 100)
sell_prob = min(sell_prob, 100)

# --- Output latest metrics ---
print("\n📊 Latest Metrics:")
metrics = {
    "Close": latest['Close'],
    "SMA20": latest['SMA20'],
    "SMA50": latest['SMA50'],
    "RSI": latest['RSI'],
    "OBV": latest['OBV'],
    "Signal": latest['Signal'],
    "Buy Prob (%)": buy_prob,
    "Sell Prob (%)": sell_prob
}
for k, v in metrics.items():
    if isinstance(v, float):
        print(f"{k}: {v:.2f}")
    else:
        print(f"{k}: {v}")

# --- Plot all indicators neatly ---
plt.figure(figsize=(12,8))
plt.style.use('ggplot')

# Price + SMA
plt.subplot(3,1,1)
plt.plot(data["Date"], data["Close"], label="Close", color="#1f1f1f", linewidth=2)
plt.plot(data["Date"], data["SMA20"], label="SMA20", color="#377eb8", linewidth=1.5)
plt.plot(data["Date"], data["SMA50"], label="SMA50", color="#e41a1c", linewidth=1.5)
plt.scatter(data[data["Signal"]=="BUY"]["Date"], data[data["Signal"]=="BUY"]["Close"], 
            marker="^", color="#4daf4a", s=80, label="BUY")
plt.scatter(data[data["Signal"]=="SELL"]["Date"], data[data["Signal"]=="SELL"]["Close"], 
            marker="v", color="#ff7f00", s=80, label="SELL")
plt.title(f"{ticker} Price & SMAs")
plt.legend(frameon=False)

# RSI
plt.subplot(3,1,2)
plt.plot(data["Date"], data["RSI"], color="#984ea3", linewidth=1.5)
plt.axhline(70, color="#d7191c", linestyle="--", alpha=0.7)
plt.axhline(30, color="#2ca25f", linestyle="--", alpha=0.7)
plt.title("RSI")

# OBV
plt.subplot(3,1,3)
plt.plot(data["Date"], data["OBV"], color="#ffbf00", linewidth=1.5)
plt.title("On-Balance Volume (OBV)")

plt.tight_layout()
plt.show()