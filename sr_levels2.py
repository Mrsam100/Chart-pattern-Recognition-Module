import pandas as pd
import plotly.graph_objects as go

# === Load and clean data ===
df = pd.read_csv("EURUSD_Candlestick_1_D_ASK_05.05.2003-30.06.2021.csv")
df = df[df['volume'] != 0]
df.reset_index(drop=True, inplace=True)

# === Support and resistance logic ===
def support(df1, l, n1, n2):
    if l - n1 < 0 or l + n2 >= len(df1):
        return 0
    for i in range(l - n1 + 1, l + 1):
        if df1['low'][i] > df1['low'][i - 1]:
            return 0
    for i in range(l + 1, l + n2 + 1):
        if df1['low'][i] < df1['low'][i - 1]:
            return 0
    return 1

def resistance(df1, l, n1, n2):
    if l - n1 < 0 or l + n2 >= len(df1):
        return 0
    for i in range(l - n1 + 1, l + 1):
        if df1['high'][i] < df1['high'][i - 1]:
            return 0
    for i in range(l + 1, l + n2 + 1):
        if df1['high'][i] > df1['high'][i - 1]:
            return 0
    return 1

# === Subset for plotting ===
dfpl = df[0:50].copy()
n1, n2 = 3, 3

# === Detect S/R levels ===
support_levels = [(i, dfpl['low'][i]) for i in range(n1, len(dfpl) - n2) if support(dfpl, i, n1, n2)]
resistance_levels = [(i, dfpl['high'][i]) for i in range(n1, len(dfpl) - n2) if resistance(dfpl, i, n1, n2)]

# === Plot candlestick chart ===
fig = go.Figure(data=[go.Candlestick(
    x=dfpl.index,
    open=dfpl['open'],
    high=dfpl['high'],
    low=dfpl['low'],
    close=dfpl['close']
)])

# === Overlay S/R levels ===
# Draw horizontal lines across the chart
for idx, level in support_levels:
    fig.add_shape(
        type="line",
        x0=dfpl.index[0],  # Start at the first index
        x1=dfpl.index[-1],  # End at the last index
        y0=level,
        y1=level,
        line=dict(color="green", width=2, dash="dash")
    )

for idx, level in resistance_levels:
    fig.add_shape(
        type="line",
        x0=dfpl.index[0],  # Start at the first index
        x1=dfpl.index[-1],  # End at the last index
        y0=level,
        y1=level,
        line=dict(color="red", width=2, dash="dash")
    )

# Update layout for better visualization
fig.update_layout(
    title="EURUSD Candlestick with Pivot-Based S/R Levels",
    xaxis_title="Index",
    yaxis_title="Price",
    xaxis_rangeslider_visible=False
)

fig.show()
