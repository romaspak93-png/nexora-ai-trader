
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="NEXORA AI TRADER",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 NEXORA AI TRADER")
st.caption("Intelligent Market Analysis | Version 0.1")

st.warning(
    "Аналітичний інструмент для навчання. "
    "Сигнали не гарантують прибутку. "
    "Не використовуйте їх як рекомендацію для ставок."
)

st.sidebar.header("Налаштування")

symbol = st.sidebar.selectbox(
    "Актив",
    ["EURUSD=X", "GBPUSD=X", "USDJPY=X",
     "BTC-USD", "ETH-USD", "AAPL", "NVDA"]
)

interval = st.sidebar.selectbox(
    "Таймфрейм",
    ["5m", "15m", "30m", "1h", "1d"]
)

period = "5d" if interval in ["5m", "15m", "30m"] else "1mo"


@st.cache_data(ttl=60)
def get_data(symbol, interval, period):
    data = yf.download(
        symbol,
        period=period,
        interval=interval,
        progress=False
    )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data.dropna()


def calculate_indicators(df):
    df = df.copy()
    close = df["Close"]

    df["EMA20"] = close.ewm(span=20).mean()
    df["EMA50"] = close.ewm(span=50).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()

    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9).mean()

    return df.dropna()


def analyze(df):
    last = df.iloc[-1]
    score = 0
    reasons = []

    if last["EMA20"] > last["EMA50"]:
        score += 1
        reasons.append("EMA20 вище EMA50")
    else:
        score -= 1
        reasons.append("EMA20 нижче EMA50")

    if last["MACD"] > last["Signal"]:
        score += 1
        reasons.append("MACD вище сигнальної лінії")
    else:
        score -= 1
        reasons.append("MACD нижче сигнальної лінії")

    if 50 < last["RSI"] < 70:
        score += 1
        reasons.append(
            "RSI підтверджує висхідний імпульс"
        )
    elif 30 < last["RSI"] < 50:
        score -= 1
        reasons.append(
            "RSI підтверджує слабкість"
        )
    else:
        reasons.append(
            "RSI у зоні ризику або нейтральній зоні"
        )

    if score >= 2:
        signal = "CALL"
    elif score <= -2:
        signal = "PUT"
    else:
        signal = "HOLD"

    return signal, score, reasons


if st.button("🔄 ПРОАНАЛІЗУВАТИ РИНОК"):
    st.cache_data.clear()

try:
    data = get_data(symbol, interval, period)

    if data.empty or len(data) < 60:
        st.error(
            "Недостатньо ринкових даних. "
            "Спробуй інший актив."
        )
        st.stop()

    df = calculate_indicators(data)

    signal, score, reasons = analyze(df)

    a, b, c = st.columns(3)

    a.metric("Актив", symbol)
    b.metric(
        "RSI",
        round(float(df["RSI"].iloc[-1]), 2)
    )
    c.metric("Бал аналізу", f"{score}/3")

    st.subheader("Результат аналізу")

    if signal == "CALL":
        st.success("CALL — висхідний сигнал")
    elif signal == "PUT":
        st.error("PUT — низхідний сигнал")
    else:
        st.info("HOLD — недостатньо підтверджень")

    st.write("Причини:")

    for reason in reasons:
        st.write("•", reason)

    st.subheader("Графік ринку")

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Свічки"
    ))

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["EMA20"],
        name="EMA 20"
    ))

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df["EMA50"],
        name="EMA 50"
    ))

    fig.update_layout(
        height=550,
        xaxis_rangeslider_visible=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("MACD та RSI")

    st.line_chart(df[["MACD", "Signal"]])
    st.line_chart(df[["RSI"]])

    st.subheader("Останні дані")

    st.dataframe(
        df.tail(10),
        use_container_width=True
    )

    st.caption(
        "NEXORA 0.1 використовує алгоритмічну "
        "систему оцінки, а не навчену AI-модель. "
        "Дані Yahoo Finance можуть відрізнятися "
        "від котирувань Pocket Option."
    )

except Exception as e:
    st.error(f"Помилка отримання даних: {e}")
