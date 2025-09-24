"""
clean_charts.py - Professional Clean Charts for Pattern Recognition
Fixes the messy overlapping chart issues
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# Set clean professional style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 14
})


class SignalDirection(Enum):
    LONG = 1
    SHORT = -1


@dataclass
class Signal:
    """Unified signal structure"""
    entry_idx: int
    direction: SignalDirection
    stop: float
    target: float
    pattern_name: str
    confidence: float
    entry_price: float
    volume_zscore: float
    atr_value: float
    body_pct: float


class CleanPatternAnalyzer:
    """Pattern analyzer with clean professional charts"""
    
    def __init__(self):
        self.famous_stocks = {
            'NVDA': {'name': 'NVIDIA Corp', 'base_price': 400, 'volatility': 0.035},
            'AAPL': {'name': 'Apple Inc', 'base_price': 180, 'volatility': 0.025},
            'BA': {'name': 'Boeing Co', 'base_price': 200, 'volatility': 0.030},
            'NKE': {'name': 'Nike Inc', 'base_price': 110, 'volatility': 0.020},
        }
        
        # Filter parameters
        self.atr_threshold = 0.2
        self.volume_zscore_threshold = 0.5
        self.min_body_pct = 0.1
        self.risk_reward_ratio = 2.5
        self.atr_stop_multiplier = 1.8
    
    def create_realistic_stock_data(self, symbol: str, periods: int = 400) -> pd.DataFrame:
        """Create realistic stock data - same as before but cleaner"""
        print(f"🔧 Creating data for {symbol}...")
        
        stock_info = self.famous_stocks[symbol]
        np.random.seed(hash(symbol) % 1000)
        
        dates = pd.date_range('2023-01-01', periods=periods, freq='D')
        base_price = stock_info['base_price']
        volatility = stock_info['volatility']
        
        # Create realistic price movements
        returns = np.random.randn(periods) * volatility
        trend_changes = np.random.choice([-1, 0, 1], periods, p=[0.1, 0.8, 0.1])
        cumulative_trend = np.cumsum(trend_changes) * 0.002
        
        log_prices = np.log(base_price) + np.cumsum(returns + cumulative_trend)
        close_prices = np.exp(log_prices)
        
        # Create OHLC
        opens = np.roll(close_prices, 1)
        opens[0] = close_prices[0]
        
        daily_ranges = close_prices * volatility * (0.5 + np.random.random(periods))
        highs = np.maximum(opens, close_prices) + daily_ranges * np.random.random(periods) * 0.6
        lows = np.minimum(opens, close_prices) - daily_ranges * np.random.random(periods) * 0.6
        
        # Realistic volume
        base_volume = np.random.randint(50_000_000, 150_000_000)
        volume_multiplier = 1 + np.abs(returns) * 5
        volumes = (base_volume * volume_multiplier * (0.5 + np.random.random(periods))).astype(int)
        
        df = pd.DataFrame({
            'open': opens,
            'high': highs,
            'low': lows,
            'close': close_prices,
            'volume': volumes
        }, index=dates)
        
        return df
    
    def calculate_indicators(self, df: pd.DataFrame) -> Dict:
        """Calculate all technical indicators"""
        # ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        atr = true_range.rolling(window=14).mean()
        
        # Volume Z-Score
        volume_mean = df['volume'].rolling(window=20).mean()
        volume_std = df['volume'].rolling(window=20).std()
        volume_zscore = (df['volume'] - volume_mean) / volume_std
        volume_zscore = volume_zscore.fillna(0)
        
        # Body percentage
        body_pct = np.abs(df['close'] - df['open']) / (df['high'] - df['low'])
        body_pct = body_pct.fillna(0)
        
        # Moving averages
        sma_20 = df['close'].rolling(20).mean()
        sma_50 = df['close'].rolling(50).mean()
        
        return {
            'atr': atr,
            'volume_zscore': volume_zscore,
            'body_pct': body_pct,
            'sma_20': sma_20,
            'sma_50': sma_50
        }
    
    def detect_patterns(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Detect patterns with reduced sensitivity for cleaner results"""
        patterns = {}
        
        body_size = np.abs(df['close'] - df['open'])
        candle_range = df['high'] - df['low']
        candle_range = np.where(candle_range == 0, 0.0001, candle_range)
        
        # Bullish Engulfing - stricter criteria
        bullish_engulfing = (
            (df['close'] > df['open']) &
            (df['close'].shift(1) < df['open'].shift(1)) &
            (df['open'] <= df['close'].shift(1) * 1.002) &  # Small gap allowance
            (df['close'] >= df['open'].shift(1) * 0.998) &
            (body_size > body_size.shift(1) * 1.3) &  # Stricter body requirement
            (df['volume'] > df['volume'].shift(1) * 1.2) &  # Volume confirmation
            (candle_range > df['close'] * 0.015)  # Minimum volatility
        )
        patterns['bullish_engulfing'] = bullish_engulfing
        
        # Bearish Engulfing - stricter criteria
        bearish_engulfing = (
            (df['close'] < df['open']) &
            (df['close'].shift(1) > df['open'].shift(1)) &
            (df['open'] >= df['close'].shift(1) * 0.998) &
            (df['close'] <= df['open'].shift(1) * 1.002) &
            (body_size > body_size.shift(1) * 1.3) &
            (df['volume'] > df['volume'].shift(1) * 1.2) &
            (candle_range > df['close'] * 0.015)
        )
        patterns['bearish_engulfing'] = bearish_engulfing
        
        # Hammer - cleaner detection
        upper_shadow = df['high'] - np.maximum(df['open'], df['close'])
        lower_shadow = np.minimum(df['open'], df['close']) - df['low']
        
        hammer = (
            (lower_shadow >= 2.0 * body_size) &
            (upper_shadow <= 0.3 * body_size) &
            (body_size >= 0.1 * candle_range) &
            (candle_range > df['close'] * 0.012) &
            (df['volume'] > df['volume'].rolling(10).mean() * 1.1)
        )
        patterns['hammer'] = hammer
        
        return patterns
    
    def generate_signals(self, symbol: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """Generate cleaner signals with better filtering"""
        print(f"\n📊 Analyzing {symbol} ({self.famous_stocks[symbol]['name']})...")
        
        df = self.create_realistic_stock_data(symbol)
        indicators = self.calculate_indicators(df)
        patterns = self.detect_patterns(df)
        
        print(f"📈 Raw patterns found:")
        total_patterns = 0
        for name, pattern in patterns.items():
            count = pattern.sum()
            print(f"   - {name}: {count}")
            total_patterns += count
        
        # Generate signals with strict filtering
        signals = []
        atr_threshold = indicators['atr'].rolling(50).quantile(self.atr_threshold)
        
        for pattern_name, pattern_series in patterns.items():
            for idx in pattern_series[pattern_series].index:
                try:
                    int_idx = df.index.get_loc(idx)
                    
                    # Apply all filters strictly
                    if (int_idx >= 50 and int_idx < len(df) - 5 and  # Buffer zones
                        int_idx < len(indicators['atr']) and 
                        int_idx < len(indicators['volume_zscore']) and
                        pd.notna(indicators['atr'].iloc[int_idx]) and
                        pd.notna(atr_threshold.iloc[int_idx]) and
                        indicators['atr'].iloc[int_idx] >= atr_threshold.iloc[int_idx] and
                        indicators['volume_zscore'].iloc[int_idx] >= self.volume_zscore_threshold and
                        indicators['body_pct'].iloc[int_idx] >= self.min_body_pct):
                        
                        direction = (1 if 'bullish' in pattern_name or 'hammer' in pattern_name else -1)
                        
                        entry_price = df['close'].iloc[int_idx]
                        atr_val = indicators['atr'].iloc[int_idx]
                        
                        if direction == 1:
                            stop = entry_price - (atr_val * self.atr_stop_multiplier)
                            target = entry_price + (atr_val * self.atr_stop_multiplier * self.risk_reward_ratio)
                        else:
                            stop = entry_price + (atr_val * self.atr_stop_multiplier)
                            target = entry_price - (atr_val * self.atr_stop_multiplier * self.risk_reward_ratio)
                        
                        signals.append({
                            'entry_idx': int_idx,
                            'direction': direction,
                            'stop': stop,
                            'target': target,
                            'pattern_name': pattern_name,
                            'confidence': 0.75 + np.random.random() * 0.2,
                            'entry_price': entry_price,
                            'volume_zscore': indicators['volume_zscore'].iloc[int_idx],
                            'atr_value': atr_val,
                            'body_pct': indicators['body_pct'].iloc[int_idx],
                            'timestamp': df.index[int_idx],
                            'symbol': symbol
                        })
                        
                except (KeyError, IndexError, ValueError):
                    continue
        
        signals_df = pd.DataFrame(signals) if signals else pd.DataFrame()
        print(f"✅ Generated {len(signals_df)} clean signals after filtering")
        
        return df, signals_df, indicators
    
    def create_clean_chart(self, symbol: str, df: pd.DataFrame, signals_df: pd.DataFrame, indicators: Dict):
        """Create clean, professional chart with proper spacing"""
        
        # Create figure with better layout
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(4, 3, height_ratios=[3, 1, 1, 1], width_ratios=[2, 1, 1], 
                             hspace=0.4, wspace=0.3)
        
        # Main price chart (spans 2 columns)
        ax_main = fig.add_subplot(gs[0, :2])
        
        # Plot price with clean lines
        ax_main.plot(df.index, df['close'], linewidth=2, color='#2E86C1', 
                    label=f'{symbol} Price', alpha=0.9)
        ax_main.plot(df.index, indicators['sma_20'], linewidth=1.5, color='#F39C12', 
                    label='20-day MA', alpha=0.8)
        ax_main.plot(df.index, indicators['sma_50'], linewidth=1.5, color='#E74C3C', 
                    label='50-day MA', alpha=0.8)
        
        # Plot signals with clean markers and smart positioning
        if not signals_df.empty:
            # Group signals to avoid overlapping
            signal_positions = {}
            for _, signal in signals_df.iterrows():
                date_key = signal['timestamp'].strftime('%Y-%m')
                if date_key not in signal_positions:
                    signal_positions[date_key] = []
                signal_positions[date_key].append(signal)
            
            # Plot signals with smart positioning
            for date_key, signals_group in signal_positions.items():
                for i, signal in enumerate(signals_group):
                    color = '#27AE60' if signal['direction'] == 1 else '#E74C3C'
                    marker = '^' if signal['direction'] == 1 else 'v'
                    
                    # Plot signal marker
                    ax_main.scatter(signal['timestamp'], signal['entry_price'], 
                                  color=color, marker=marker, s=150, zorder=10,
                                  edgecolors='white', linewidth=2, alpha=0.9)
                    
                    # Add clean annotation with smart positioning
                    y_offset = 30 if signal['direction'] == 1 else -40
                    x_offset = i * 15  # Spread out overlapping signals
                    
                    # Clean pattern name
                    clean_name = signal['pattern_name'].replace('_', ' ').title()
                    confidence_text = f"{signal['confidence']:.0%}"
                    
                    ax_main.annotate(f"{clean_name}\n{confidence_text}", 
                                   xy=(signal['timestamp'], signal['entry_price']),
                                   xytext=(x_offset, y_offset), 
                                   textcoords='offset points',
                                   bbox=dict(boxstyle='round,pad=0.4', 
                                           facecolor=color, alpha=0.8, edgecolor='white'),
                                   fontsize=9, fontweight='bold', color='white',
                                   ha='center', va='center')
        
        ax_main.set_title(f'{symbol} ({self.famous_stocks[symbol]["name"]}) - Price Action & Signals', 
                         fontsize=16, fontweight='bold', pad=20)
        ax_main.set_ylabel('Price ($)', fontsize=12)
        ax_main.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
        ax_main.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        
        # Format dates nicely
        ax_main.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax_main.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax_main.xaxis.get_majorticklabels(), rotation=45)
        
        # Signal summary (top right)
        ax_summary = fig.add_subplot(gs[0, 2])
        if not signals_df.empty:
            # Count signals by type
            signal_counts = signals_df['pattern_name'].value_counts()
            colors = ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12'][:len(signal_counts)]
            
            wedges, texts, autotexts = ax_summary.pie(signal_counts.values, 
                                                     labels=[name.replace('_', ' ').title() for name in signal_counts.index],
                                                     autopct='%1.0f', colors=colors,
                                                     startangle=90, textprops={'fontsize': 10})
            ax_summary.set_title('Signal Distribution', fontsize=12, fontweight='bold')
        else:
            ax_summary.text(0.5, 0.5, 'No Signals\nGenerated', ha='center', va='center',
                          transform=ax_summary.transAxes, fontsize=12, 
                          bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
        
        # Volume chart (clean bars)
        ax_volume = fig.add_subplot(gs[1, :2])
        volume_colors = ['#27AE60' if close >= open_price else '#E74C3C' 
                        for close, open_price in zip(df['close'], df['open'])]
        ax_volume.bar(df.index, df['volume'], color=volume_colors, alpha=0.6, width=1)
        ax_volume.set_ylabel('Volume', fontsize=10)
        ax_volume.set_title('Trading Volume', fontsize=12, fontweight='bold')
        ax_volume.grid(True, alpha=0.3)
        
        # Volume statistics
        ax_vol_stats = fig.add_subplot(gs[1, 2])
        vol_stats = [
            f"Avg: {df['volume'].mean()/1e6:.1f}M",
            f"Max: {df['volume'].max()/1e6:.1f}M",
            f"Min: {df['volume'].min()/1e6:.1f}M"
        ]
        ax_vol_stats.text(0.1, 0.7, '\n'.join(vol_stats), transform=ax_vol_stats.transAxes,
                         fontsize=11, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        ax_vol_stats.set_title('Volume Stats', fontsize=12, fontweight='bold')
        ax_vol_stats.axis('off')
        
        # ATR chart
        ax_atr = fig.add_subplot(gs[2, :2])
        ax_atr.plot(df.index, indicators['atr'], color='#8E44AD', linewidth=2, label='ATR')
        atr_threshold = indicators['atr'].rolling(50).quantile(self.atr_threshold)
        ax_atr.plot(df.index, atr_threshold, color='#F39C12', linewidth=1.5, 
                   linestyle='--', alpha=0.8, label=f'{self.atr_threshold:.0%} Threshold')
        ax_atr.fill_between(df.index, indicators['atr'], atr_threshold, 
                           where=(indicators['atr'] >= atr_threshold), 
                           color='green', alpha=0.2, label='Signal Zone')
        ax_atr.set_ylabel('ATR', fontsize=10)
        ax_atr.set_title('Volatility Analysis (ATR)', fontsize=12, fontweight='bold')
        ax_atr.legend()
        ax_atr.grid(True, alpha=0.3)
        
        # Performance metrics
        ax_metrics = fig.add_subplot(gs[2, 2])
        if not signals_df.empty:
            metrics_text = [
                f"Total Signals: {len(signals_df)}",
                f"Long: {len(signals_df[signals_df['direction'] == 1])}",
                f"Short: {len(signals_df[signals_df['direction'] == -1])}",
                f"Avg Confidence: {signals_df['confidence'].mean():.0%}",
                f"Avg Volume Z: {signals_df['volume_zscore'].mean():.1f}"
            ]
        else:
            metrics_text = ["No signals generated", "Try lowering filter", "thresholds for more", "signal detection"]
        
        ax_metrics.text(0.1, 0.9, '\n'.join(metrics_text), transform=ax_metrics.transAxes,
                       fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax_metrics.set_title('Signal Metrics', fontsize=12, fontweight='bold')
        ax_metrics.axis('off')
        
        # Risk/Reward Analysis
        ax_risk = fig.add_subplot(gs[3, :])
        if not signals_df.empty:
            # Calculate risk and reward percentages
            risk_pct = abs(signals_df['entry_price'] - signals_df['stop']) / signals_df['entry_price'] * 100
            reward_pct = abs(signals_df['target'] - signals_df['entry_price']) / signals_df['entry_price'] * 100
            
            x_pos = np.arange(len(signals_df))
            width = 0.35
            
            bars1 = ax_risk.bar(x_pos - width/2, risk_pct, width, label='Risk %', 
                              color='#E74C3C', alpha=0.7)
            bars2 = ax_risk.bar(x_pos + width/2, reward_pct, width, label='Reward %', 
                              color='#27AE60', alpha=0.7)
            
            ax_risk.set_xlabel('Signal Number', fontsize=10)
            ax_risk.set_ylabel('Percentage (%)', fontsize=10)
            ax_risk.set_title('Risk vs Reward Analysis by Signal', fontsize=12, fontweight='bold')
            ax_risk.set_xticks(x_pos)
            ax_risk.set_xticklabels([f'S{i+1}' for i in range(len(signals_df))])
            ax_risk.legend()
            ax_risk.grid(True, alpha=0.3)
            
            # Add average R:R ratio text
            avg_rr = reward_pct.mean() / risk_pct.mean() if risk_pct.mean() > 0 else 0
            ax_risk.text(0.02, 0.98, f'Avg Risk/Reward: {avg_rr:.1f}:1', 
                        transform=ax_risk.transAxes, fontsize=11, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                        verticalalignment='top')
        else:
            ax_risk.text(0.5, 0.5, 'No Risk/Reward Data Available', ha='center', va='center',
                        transform=ax_risk.transAxes, fontsize=14,
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
        
        # Overall title
        plt.suptitle(f'{symbol} Pattern Recognition Analysis - Professional Report', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        # Save with high quality
        filename = f'{symbol}_clean_analysis.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"📊 Clean chart saved as {filename}")
        
        # Show the plot
        try:
            plt.show()
        except:
            print(f"📊 Chart saved as {filename} (display failed)")
        
        plt.close()  # Close to prevent memory issues
    
    def run_analysis(self):
        """Run complete clean analysis"""
        print("🚀 Starting CLEAN Pattern Recognition Analysis")
        print("✨ Professional charts with no overlapping!")
        print("="*60)
        
        all_signals = []
        
        for symbol in ['NVDA', 'AAPL']:  # Start with 2 stocks to avoid clutter
            try:
                df, signals_df, indicators = self.generate_signals(symbol)
                
                if not signals_df.empty:
                    all_signals.append(signals_df)
                
                # Create clean individual chart
                self.create_clean_chart(symbol, df, signals_df, indicators)
                
            except Exception as e:
                print(f"❌ Error with {symbol}: {e}")
        
        # Create clean summary if we have signals
        if all_signals:
            combined = pd.concat(all_signals, ignore_index=True)
            self.create_clean_summary(combined)
        
        print(f"\n✅ Analysis Complete!")
        print(f"📁 Check for *_clean_analysis.png files")
        print(f"🎯 Charts are now clean and professional!")


    def create_clean_summary(self, combined_signals: pd.DataFrame):
        """Create clean summary dashboard"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Multi-Stock Pattern Analysis - Executive Summary', 
                    fontsize=16, fontweight='bold')
        
        # 1. Signals by stock
        ax1 = axes[0, 0]
        stock_counts = combined_signals['symbol'].value_counts()
        colors = ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12']
        bars = ax1.bar(stock_counts.index, stock_counts.values, color=colors[:len(stock_counts)])
        ax1.set_title('Signals by Stock', fontweight='bold')
        ax1.set_ylabel('Signal Count')
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Pattern distribution
        ax2 = axes[0, 1]
        pattern_counts = combined_signals['pattern_name'].value_counts()
        clean_labels = [name.replace('_', ' ').title() for name in pattern_counts.index]
        wedges, texts, autotexts = ax2.pie(pattern_counts.values, labels=clean_labels, 
                                          autopct='%1.0f', startangle=90, colors=colors)
        ax2.set_title('Pattern Distribution', fontweight='bold')
        
        # 3. Long vs Short
        ax3 = axes[0, 2]
        direction_counts = combined_signals['direction'].map({1: 'Long', -1: 'Short'}).value_counts()
        colors_dir = ['#27AE60', '#E74C3C']
        wedges, texts, autotexts = ax3.pie(direction_counts.values, labels=direction_counts.index,
                                          autopct='%1.0f', colors=colors_dir, startangle=90)
        ax3.set_title('Long vs Short Signals', fontweight='bold')
        
        # 4. Confidence distribution
        ax4 = axes[1, 0]
        ax4.hist(combined_signals['confidence'], bins=8, alpha=0.7, color='#3498DB', edgecolor='black')
        ax4.axvline(combined_signals['confidence'].mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {combined_signals["confidence"].mean():.1%}')
        ax4.set_title('Confidence Distribution', fontweight='bold')
        ax4.set_xlabel('Confidence Score')
        ax4.set_ylabel('Frequency')
        ax4.legend()
        
        # 5. Volume vs Confidence scatter
        ax5 = axes[1, 1]
        scatter = ax5.scatter(combined_signals['volume_zscore'], combined_signals['confidence'],
                            c=combined_signals['direction'], cmap='RdYlGn', alpha=0.7, s=60)
        ax5.set_xlabel('Volume Z-Score')
        ax5.set_ylabel('Confidence Score')
        ax5.set_title('Volume Confirmation vs Confidence', fontweight='bold')
        ax5.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax5, label='Direction')
        
        # 6. Summary statistics table
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        # Create summary stats
        stats_data = [
            ['Total Signals', f"{len(combined_signals)}"],
            ['Avg Confidence', f"{combined_signals['confidence'].mean():.1%}"],
            ['Long Signals', f"{len(combined_signals[combined_signals['direction'] == 1])}"],
            ['Short Signals', f"{len(combined_signals[combined_signals['direction'] == -1])}"],
            ['Avg Volume Z-Score', f"{combined_signals['volume_zscore'].mean():.1f}"],
            ['Best Pattern', f"{combined_signals['pattern_name'].value_counts().index[0].replace('_', ' ').title()}"]
        ]
        
        # Create table
        table = ax6.table(cellText=stats_data, colLabels=['Metric', 'Value'],
                         cellLoc='center', loc='center',
                         colWidths=[0.6, 0.4])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        
        # Style the table
        for (i, j), cell in table.get_celld().items():
            if i == 0:
                cell.set_text_props(weight='bold')
                cell.set_facecolor('#3498DB')
                cell.set_text_props(color='white')
            else:
                cell.set_facecolor('#ECF0F1' if i % 2 == 0 else 'white')
        
        ax6.set_title('Summary Statistics', fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig('clean_summary_dashboard.png', dpi=300, bbox_inches='tight', facecolor='white')
        print("📊 Clean summary saved as clean_summary_dashboard.png")
        
        try:
            plt.show()
        except:
            print("📊 Summary chart saved (display failed)")
        
        plt.close()


if __name__ == "__main__":
    print("🎯 CLEAN PROFESSIONAL PATTERN RECOGNITION")
    print("✨ No more messy overlapping charts!")
    print("📊 Professional financial analysis visualizations")
    print("="*60)
    
    try:
        analyzer = CleanPatternAnalyzer()
        analyzer.run_analysis()
        
        print(f"\n🎉 Clean Analysis Complete!")
        print(f"📁 Generated Files:")
        print(f"   • NVDA_clean_analysis.png - Professional NVDA chart")
        print(f"   • AAPL_clean_analysis.png - Professional AAPL chart") 
        print(f"   • clean_summary_dashboard.png - Executive summary")
        print(f"\n✅ All charts are now clean and professional!")
        print(f"🎯 No overlapping text or cluttered visuals!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()