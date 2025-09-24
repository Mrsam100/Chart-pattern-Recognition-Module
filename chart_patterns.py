import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Fetch data
def fetch_data(ticker):
    df = yf.download(ticker, period="1y", interval="1d", auto_adjust=True)
    df.dropna(inplace=True)
    return df

# Step 2: Cluster-Based Double Top/Bottom Detection
def detect_double_top_bottom(series, tolerance=0.05):
    peaks, troughs = [], []
    arr = series.values

    for i in range(1, len(arr) - 1):
        if arr[i] > arr[i - 1] and arr[i] > arr[i + 1]:
            peaks.append((i, arr[i]))
        elif arr[i] < arr[i - 1] and arr[i] < arr[i + 1]:
            troughs.append((i, arr[i]))

    def cluster(points):
        clusters = []
        for idx, val in points:
            found = False
            for c in clusters:
                if abs(val - c['center']) / c['center'] < tolerance:
                    c['points'].append((idx, val))
                    c['center'] = np.mean([v for _, v in c['points']])
                    found = True
                    break
            if not found:
                clusters.append({'center': val, 'points': [(idx, val)]})
        return clusters

    peak_clusters = cluster(peaks)
    trough_clusters = cluster(troughs)

    top_cluster = next((c for c in peak_clusters if len(c['points']) >= 2), None)
    bottom_cluster = next((c for c in trough_clusters if len(c['points']) >= 2), None)

    return {
        'double_top': top_cluster is not None,
        'double_bottom': bottom_cluster is not None,
        'top_zone': top_cluster,
        'bottom_zone': bottom_cluster,
        'peaks': peaks,
        'troughs': troughs
    }

# Step 3: Triangle Detection (unchanged)
def detect_triangle_zone(series, lookback=60, flat_tol=0.03, converge_tol=0.2):
    arr = series.values.astype(float)
    highs, lows = [], []

    for i in range(1, len(arr) - 1):
        if arr[i] > arr[i - 1] and arr[i] > arr[i + 1]:
            highs.append((i, arr[i]))
        elif arr[i] < arr[i - 1] and arr[i] < arr[i + 1]:
            lows.append((i, arr[i]))

    highs = [pt for pt in highs if pt[0] > len(arr) - lookback]
    lows = [pt for pt in lows if pt[0] > len(arr) - lookback]

    if len(highs) < 2 or len(lows) < 2:
        return 'No Triangle'

    high_vals = np.array([pt[1] for pt in highs])
    low_vals = np.array([pt[1] for pt in lows])

    upper_band = (np.max(high_vals), np.min(high_vals))
    lower_band = (np.max(low_vals), np.min(low_vals))

    spread_start = upper_band[0] - lower_band[1]
    spread_end = upper_band[1] - lower_band[0]
    converging = spread_end < spread_start * (1 - converge_tol)

    upper_flat = (upper_band[0] - upper_band[1]) / upper_band[0] < flat_tol
    lower_flat = (lower_band[0] - lower_band[1]) / lower_band[0] < flat_tol

    if upper_flat and not lower_flat:
        return 'Ascending Triangle'
    elif not upper_flat and lower_flat:
        return 'Descending Triangle'
    elif not upper_flat and not lower_flat and converging:
        return 'Symmetrical Triangle'
    else:
        return 'No Triangle'

# Step 4: Unified Plot Grid
def plot_all(ticker_data, tolerance=0.05):
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    axs = axs.flatten()

    for idx, (ticker, df, series, info, triangle) in enumerate(ticker_data):
        ax = axs[idx]
        ax.plot(df.index, series, label=f'{ticker} Close', color='black')

        for i, val in info['peaks']:
            ax.plot(df.index[i], val, 'r^', markersize=8)
        for i, val in info['troughs']:
            ax.plot(df.index[i], val, 'bv', markersize=8)

        if info['double_top'] and info['top_zone']:
            center = info['top_zone']['center']
            ax.axhspan(center * (1 - tolerance), center * (1 + tolerance), color='red', alpha=0.2)
            idx, val = info['top_zone']['points'][0]
            ax.annotate('Double Top Zone', xy=(df.index[idx], val), xytext=(df.index[idx], val + 50),
                        arrowprops=dict(facecolor='red'), fontsize=10, color='red')

        if info['double_bottom'] and info['bottom_zone']:
            center = info['bottom_zone']['center']
            ax.axhspan(center * (1 - tolerance), center * (1 + tolerance), color='blue', alpha=0.2)
            idx, val = info['bottom_zone']['points'][0]
            ax.annotate('Double Bottom Zone', xy=(df.index[idx], val), xytext=(df.index[idx], val - 50),
                        arrowprops=dict(facecolor='blue'), fontsize=10, color='blue')

        if triangle != 'No Triangle':
            mid_idx = len(series) // 2
            mid_val = series.iloc[mid_idx]
            ax.annotate(triangle, xy=(df.index[mid_idx], mid_val), xytext=(df.index[mid_idx], mid_val + 50),
                        arrowprops=dict(facecolor='green'), fontsize=10, color='green')

        ax.set_title(f'{ticker} Pattern Detection')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price')
        ax.grid(True)

    plt.tight_layout()
    plt.show()

# Step 5: Run for 4 tickers
if __name__ == "__main__":
    tickers = ["^FCHI", "TCS.NS", "INFY.NS", "HDFCLIFE.NS"]
    ticker_data = []

    for ticker in tickers:
        df = fetch_data(ticker)
        series = df['Close']
        info = detect_double_top_bottom(series)
        triangle = detect_triangle_zone(series)
        print(f"{ticker}: {triangle}")
        ticker_data.append((ticker, df, series, info, triangle))

    plot_all(ticker_data)
