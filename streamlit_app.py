import os
import requests
import streamlit as st
import yfinance as yf
from groq import Groq
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ================== CONFIG ==================
st.set_page_config(page_title="AI Stock Analyzer", layout="wide")

# ================== SECRETS / API KEYS ==================
try:
    NEWS_API_KEY = st.secrets["NEWS_API_KEY"]
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    NEWS_API_KEY = os.getenv("NEWS_API_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not NEWS_API_KEY or not GROQ_API_KEY:
    st.error("Missing API keys. Set NEWS_API_KEY and GROQ_API_KEY.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)
analyzer = SentimentIntensityAnalyzer()
MODEL = "openai/gpt-oss-120b"

# ================== SETTINGS ==================
# Ticker -> company name (searching by name gives far more relevant news)
TOP_STOCKS = {
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Google", "AMZN": "Amazon",
    "NVDA": "Nvidia", "META": "Meta Platforms", "TSLA": "Tesla",
    "JPM": "JPMorgan", "V": "Visa", "XOM": "ExxonMobil",
}
TYPICAL_VOLATILITY = 0.25  # typical large-cap stock, annualized


# ================== DATA ==================
@st.cache_data(ttl=1800)
def get_company_name(ticker):
    if ticker in TOP_STOCKS:
        return TOP_STOCKS[ticker]
    try:
        return yf.Ticker(ticker).info.get("shortName") or ticker
    except Exception:
        return ticker


@st.cache_data(ttl=1800)
def get_top_articles(ticker):
    name = get_company_name(ticker)
    params = {
        "q": f'"{name}" OR {ticker}',
        "searchIn": "title,description",
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 15,
        "apiKey": NEWS_API_KEY,
    }
    try:
        r = requests.get("https://newsapi.org/v2/everything", params=params, timeout=15)
        r.raise_for_status()
        return r.json().get("articles", [])
    except Exception as e:
        st.warning(f"Could not fetch news: {e}")
        return []


@st.cache_data(ttl=1800)
def get_history(ticker):
    return yf.Ticker(ticker).history(period="1mo")


# ================== ANALYSIS ==================
def analyze_sentiment(text):
    return analyzer.polarity_scores(text)["compound"]  # -1 (negative) to 1 (positive)


def analyze_articles(articles):
    scored = []
    for a in articles:
        text = f"{a.get('title') or ''}. {a.get('description') or ''}".strip(". ")
        if text:
            scored.append((analyze_sentiment(text), a.get("title") or ""))
    avg = sum(s for s, _ in scored) / len(scored) if scored else 0
    return avg, scored


def get_stock_data(ticker):
    hist = get_history(ticker)
    if hist.empty or len(hist) < 2:
        return None
    close = hist["Close"]
    price = close.iloc[-1]
    month_return = close.iloc[-1] / close.iloc[0] - 1          # 0.05 = +5%
    volatility = close.pct_change().std() * (252 ** 0.5)       # 0.30 = 30% per year
    return price, month_return, volatility, hist


def investment_score(sentiment, month_return, volatility):
    s = max(-1, min(1, sentiment))
    t = max(-1, min(1, month_return / 0.10))   # +/-10% month -> +/-1
    v = max(0, min(1, volatility / 0.60))      # 60% yearly volatility -> 1
    raw = 0.4 * s + 0.4 * t - 0.2 * v
    return (max(-1, min(1, raw)) + 1) * 50


# ================== LLM ==================
def stream_text(stream):
    """Yield text pieces from a Groq streaming response."""
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def generate_explanation(ticker, price, sentiment, month_return, volatility, score, scored_headlines):
    best = sorted(scored_headlines, key=lambda x: x[0], reverse=True)
    headline_lines = "\n".join(f"- ({s:+.2f}) {t}" for s, t in (best[:3] + best[-3:]) if t) or "- (no news found)"
    prompt = f"""
You are a financial analyst explaining stock data to a high school student.

Stock: {ticker} ({get_company_name(ticker)})
Price: ${price:.2f}
1-month return: {month_return:+.1%}
Annualized volatility: {volatility:.0%} (a typical large-cap stock is about {TYPICAL_VOLATILITY:.0%})
News sentiment (-1 to 1, average of {len(scored_headlines)} articles): {sentiment:+.2f}
Investment score: {score:.1f}/100 (50 = neutral)

Most positive and most negative recent headlines, with sentiment scores:
{headline_lines}

Explain in under 200 words:
- What drove this score (which of sentiment, return, volatility mattered most)
- Risk level compared with a typical large-cap stock
- Whether the short-term outlook looks positive or negative, and why

Refer to at least two specific headlines and the exact numbers above.
Do not give generic advice. End with one sentence noting this is not financial advice.
"""
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=600,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Error generating explanation: {e}"


def chat_with_context(user_message):
    prompt = f"""
You are a stock analysis chatbot.
Answer ONLY from the analysis below. Do not guess or predict beyond this data.
If the question can't be answered from it, say so.

ANALYSIS:
{st.session_state.analysis_context}

Question: {user_message}
"""
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            max_completion_tokens=400,
        )
        yield from stream_text(stream)
    except Exception as e:
        yield f"Error: {e}"


# ================== SESSION STATE ==================
for key, default in [("analysis_context", ""), ("chat_history", []), ("current_stock", ""), ("result", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ================== UI ==================
st.title("📈 AI-Powered Stock News Analyzer")

choice = st.selectbox("Select a stock", list(TOP_STOCKS) + ["Other"])
ticker = st.text_input("Enter stock ticker").upper().strip() if choice == "Other" else choice

if st.button("Analyze") and ticker:
    if ticker != st.session_state.current_stock:
        st.session_state.chat_history = []
        st.session_state.current_stock = ticker

    with st.spinner("Analyzing..."):
        data = get_stock_data(ticker)
        if data is None:
            st.error(f"No price data found for {ticker}. Check the ticker.")
            st.stop()
        price, month_return, volatility, hist = data
        articles = get_top_articles(ticker)
        sentiment, scored = analyze_articles(articles)
        score = investment_score(sentiment, month_return, volatility)
        explanation = generate_explanation(ticker, price, sentiment, month_return, volatility, score, scored)

    st.session_state.analysis_context = (
        f"Stock {ticker}: price ${price:.2f}, 1-month return {month_return:+.1%}, "
        f"volatility {volatility:.0%}, sentiment {sentiment:+.2f}, score {score:.1f}/100.\n\n{explanation}"
    )
    st.session_state.result = dict(
        ticker=ticker, price=price, month_return=month_return, volatility=volatility,
        sentiment=sentiment, score=score, hist=hist, explanation=explanation, scored=scored,
    )

# Show the latest result (stays on screen while you chat)
res = st.session_state.result
if res:
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Price", f"${res['price']:.2f}", f"{res['month_return']:+.1%} (1 mo)")
        a, b, c = st.columns(3)
        a.metric("Score", f"{res['score']:.0f}/100")
        b.metric("Sentiment", f"{res['sentiment']:+.2f}")
        c.metric("Volatility", f"{res['volatility']:.0%}")
        st.line_chart(res["hist"]["Close"])
    with col2:
        st.subheader(f"🧠 AI Explanation: {res['ticker']}")
        st.markdown(res["explanation"])
        with st.expander(f"Headlines used ({len(res['scored'])})"):
            for s, t in sorted(res["scored"], key=lambda x: x[0], reverse=True):
                st.write(f"{s:+.2f}  {t}")

# ================== CHATBOT ==================
st.markdown("---")
st.header("💬 Ask About This Stock")

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask about the stock (e.g. Why is the risk high?)")
if user_input:
    if not st.session_state.analysis_context:
        st.info("Analyze a stock first, then ask questions about it.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            reply = st.write_stream(chat_with_context(user_input))
        st.session_state.chat_history.append({"role": "assistant", "content": reply})

# ================== TOP STOCKS ==================
st.markdown("---")
st.header("📊 Top 10 Stocks: Last Month")
cols = st.columns(2)
for i, t in enumerate(TOP_STOCKS):
    hist = get_history(t)
    with cols[i % 2]:
        if hist.empty:
            st.subheader(t)
            st.caption("No data")
            continue
        change = hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1
        st.subheader(f"{t}  ({change:+.1%})")
        st.line_chart(hist["Close"])

