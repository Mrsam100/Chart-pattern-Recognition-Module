import pandas as pd
import numpy as np
import mplfinance as mpf

# === DOJI ===
def detect_doji(df, alpha=0.15):
    body = (df['Close'] - df['Open']).abs()
    range_ = df['High'] - df['Low']
    condition = body <= alpha * range_
    confidence = 1 - (body / (alpha * range_)).clip(upper=1)
    return condition, confidence

# === ENGULFING ===
def detect_engulfing(df, wick_strict=True):
    prev = df.shift(1)
    body_curr = (df['Close'] - df['Open']).abs()
    body_prev = (prev['Close'] - prev['Open']).abs()

    bullish = (df['Open'] < prev['Close']) & (df['Close'] > prev['Open']) & (body_curr > body_prev)
    bearish = (df['Open'] > prev['Close']) & (df['Close'] < prev['Open']) & (body_curr > body_prev)

    if wick_strict:
        wick_ok = (df['High'] >= prev['High']) & (df['Low'] <= prev['Low'])
        bullish &= wick_ok
        bearish &= wick_ok

    confidence = (body_curr / body_prev).clip(upper=2) / 2
    return bullish, bearish, confidence

# === HAMMER / SHOOTING STAR ===
def detect_hammer_star(df, ratio=2.0):
    body = (df['Close'] - df['Open']).abs()
    lower_shadow = df[['Open', 'Close']].min(axis=1) - df['Low']
    upper_shadow = df['High'] - df[['Open', 'Close']].max(axis=1)

    hammer = (lower_shadow >= ratio * body) & (upper_shadow <= 0.3 * body)
    star = (upper_shadow >= ratio * body) & (lower_shadow <= 0.3 * body)

    confidence_hammer = (lower_shadow / (ratio * body)).clip(upper=1)
    confidence_star = (upper_shadow / (ratio * body)).clip(upper=1)

    return hammer, confidence_hammer, star, confidence_star

# === MORNING / EVENING STAR ===
def detect_star_sequences(df, tolerance=0.3):
    prev = df.shift(1)
    next_ = df.shift(-1)

    body_prev = (prev['Close'] - prev['Open']).abs()
    body_curr = (df['Close'] - df['Open']).abs()
    body_next = (next_['Close'] - next_['Open']).abs()

    small_body = body_curr < tolerance * body_prev
    gap = (df['Open'] > prev['Close']) & (df['Close'] < next_['Open'])

    morning_star = gap & small_body & (next_['Close'] > prev['Open'])
    evening_star = gap & small_body & (next_['Close'] < prev['Open'])

    confidence = (body_next / body_prev).clip(upper=1)
    return morning_star, evening_star, confidence

# === Synthetic OHLCV Data ===
df = pd.DataFrame({
    'Date': pd.date_range(start='2025-01-01', periods=6, freq='D'),
    'Open':   [100, 101, 99, 100.5, 102, 103],
    'High':   [102, 103, 104, 105, 106, 104],
    'Low':    [98, 99.5, 98.5, 99.5, 100, 98],     # Extended lower shadows
    'Close':  [100, 101, 102.5, 101, 103.5, 102.5], # Small bodies
    'Volume': [1000, 1100, 1200, 1300, 1400, 1500]
})
df.set_index('Date', inplace=True)

# === Detect Patterns ===
doji, doji_conf = detect_doji(df)
bullish_engulf, bearish_engulf, engulf_conf = detect_engulfing(df)
hammer, hammer_conf, star, star_conf = detect_hammer_star(df)
morning_star, evening_star, star_seq_conf = detect_star_sequences(df)

# === Print Summary ===
print("\n=== Candlestick Pattern Detection Summary ===")
for i, flag in enumerate(doji):
    if flag:
        print(f"🔵 Doji detected at Candle {i} ({df.index[i].strftime('%b %d')})")
for i, flag in enumerate(bullish_engulf):
    if flag:
        print(f"🟢 Bullish Engulfing detected at Candle {i} ({df.index[i].strftime('%b %d')})")
for i, flag in enumerate(bearish_engulf):
    if flag:
        print(f"🔴 Bearish Engulfing detected at Candle {i} ({df.index[i].strftime('%b %d')})")
for i, flag in enumerate(hammer):
    if flag:
        print(f"🟠 Hammer detected at Candle {i} ({df.index[i].strftime('%b %d')})")
for i, flag in enumerate(star):
    if flag:
        print(f"🟣 Shooting Star detected at Candle {i} ({df.index[i].strftime('%b %d')})")
for i, flag in enumerate(morning_star):
    if flag:
        print(f"🌅 Morning Star sequence starts at Candle {i} ({df.index[i].strftime('%b %d')})")
for i, flag in enumerate(evening_star):
    if flag:
        print(f"🌇 Evening Star sequence starts at Candle {i} ({df.index[i].strftime('%b %d')})")

# === Plotter ===
def plot_candles(df, title="Candlestick Chart"):
    df = df.copy()
    df.index.name = 'Date'

    # Create overlays
    overlays = []

    def marker_series(df, i, value_col='Close'):
        s = pd.Series([np.nan]*len(df), index=df.index)
        s.iloc[i] = df[value_col].iloc[i]
        return s

    for i, flag in enumerate(doji):
        if flag:
            overlays.append(mpf.make_addplot(marker_series(df, i), type='scatter', marker='o', color='blue', markersize=50))
    for i, flag in enumerate(bullish_engulf):
        if flag:
            overlays.append(mpf.make_addplot(marker_series(df, i), type='scatter', marker='^', color='green', markersize=100))
    for i, flag in enumerate(bearish_engulf):
        if flag:
            overlays.append(mpf.make_addplot(marker_series(df, i), type='scatter', marker='v', color='red', markersize=100))
    for i, flag in enumerate(hammer):
        if flag:
            overlays.append(mpf.make_addplot(marker_series(df, i), type='scatter', marker='D', color='orange', markersize=80))
    for i, flag in enumerate(star):
        if flag:
            overlays.append(mpf.make_addplot(marker_series(df, i), type='scatter', marker='X', color='purple', markersize=80))
    for i, flag in enumerate(morning_star):
        if flag:
            overlays.append(mpf.make_addplot(marker_series(df, i), type='scatter', marker='^', color='cyan', markersize=100))
    for i, flag in enumerate(evening_star):
        if flag:
            overlays.append(mpf.make_addplot(marker_series(df, i), type='scatter', marker='v', color='magenta', markersize=100))

    # Plot
    mpf.plot(
        df,
        type='candle',
        style='charles',
        volume=True,
        title=title,
        addplot=overlays,
        figscale=2.0,
        figratio=(10, 6),
        tight_layout=True
    )

# === Run Plotter ===
plot_candles(df, title="Pattern Detection Showcase")
