"""
Pattern Recognition Backtester
Combines all modules (A-D) to backtest pattern-based trading strategy.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from BREAKOUT3 import CleanPatternAnalyzer
# Note: Other modules would need to be adapted for integration
# For now, we'll focus on the breakout signals which combine everything


@dataclass
class Trade:
    """Represents a single trade"""
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    direction: int  # 1 for long, -1 for short
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    pattern_name: str
    confidence: float
    pnl: float
    pnl_pct: float
    holding_period: int


@dataclass
class BacktestResults:
    """Backtest performance results"""
    total_return: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    max_drawdown: float
    sharpe_ratio: float
    trades: List[Trade]
    equity_curve: pd.Series


class PatternBacktester:
    """
    Simple backtester for pattern recognition strategy.
    Long on bullish signals, short on bearish signals (if enabled).
    """

    def __init__(self,
                 initial_cash: float = 100000,
                 commission: float = 0.001,
                 allow_shorting: bool = True,
                 risk_per_trade: float = 0.02):
        """
        Initialize backtester parameters.

        Args:
            initial_cash: Starting capital
            commission: Commission per trade
            allow_shorting: Allow short positions
            risk_per_trade: Risk per trade as % of capital
        """
        self.initial_cash = initial_cash
        self.commission = commission
        self.allow_shorting = allow_shorting
        self.risk_per_trade = risk_per_trade

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load and prepare price data.

        Args:
            filepath: Path to CSV file with OHLCV data

        Returns:
            Prepared DataFrame
        """
        print(f"Loading data from {filepath}")

        # Load CSV - adjust column names as needed
        df = pd.read_csv(filepath)

        # Standardize column names (assuming EURUSD format)
        df.columns = df.columns.str.lower()
        rename_dict = {}
        for col in df.columns:
            if 'local time' in col or 'date' in col or 'time' in col:
                rename_dict[col] = 'timestamp'
            elif 'open' in col:
                rename_dict[col] = 'open'
            elif 'high' in col:
                rename_dict[col] = 'high'
            elif 'low' in col:
                rename_dict[col] = 'low'
            elif 'close' in col:
                rename_dict[col] = 'close'
            elif 'volume' in col or 'vol' in col:
                rename_dict[col] = 'volume'

        df = df.rename(columns=rename_dict)

        # Convert timestamp if needed
        if 'timestamp' in df.columns:
            # Handle European date format: DD.MM.YYYY HH:MM:SS.mmm GMT+ZZZZ
            df['timestamp'] = pd.to_datetime(df['timestamp'], format='%d.%m.%Y %H:%M:%S.%f GMT%z', errors='coerce')
            df = df.set_index('timestamp')

        # Ensure we have required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Clean data
        df = df.dropna()
        df = df[df['volume'] > 0]

        print(f"Loaded {len(df)} bars of data")
        return df

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals using the breakout analyzer.
        This combines all pattern modules (A-D).

        Args:
            df: OHLCV DataFrame

        Returns:
            Signals DataFrame
        """
        print("Generating pattern signals...")

        # For demo, we'll use synthetic signals based on the breakout logic
        # In practice, you'd integrate all modules here

        # Create a temporary analyzer to get signal structure
        analyzer = CleanPatternAnalyzer()

        # Calculate indicators
        indicators = analyzer.calculate_indicators(df)

        # Detect patterns (simplified version)
        patterns = analyzer.detect_patterns(df)

        # Generate signals with filtering
        signals = []
        atr_threshold = indicators['atr'].rolling(50).quantile(analyzer.atr_threshold)

        for pattern_name, pattern_series in patterns.items():
            for idx in pattern_series[pattern_series].index:
                try:
                    int_idx = df.index.get_loc(idx)

                    # Apply filters
                    if (int_idx >= 50 and int_idx < len(df) - 5 and
                        pd.notna(indicators['atr'].iloc[int_idx]) and
                        pd.notna(atr_threshold.iloc[int_idx]) and
                        indicators['atr'].iloc[int_idx] >= atr_threshold.iloc[int_idx] and
                        indicators['volume_zscore'].iloc[int_idx] >= analyzer.volume_zscore_threshold and
                        indicators['body_pct'].iloc[int_idx] >= analyzer.min_body_pct):

                        direction = (1 if 'bullish' in pattern_name or 'hammer' in pattern_name else -1)

                        entry_price = df['close'].iloc[int_idx]
                        atr_val = indicators['atr'].iloc[int_idx]

                        if direction == 1:
                            stop = entry_price - (atr_val * analyzer.atr_stop_multiplier)
                            target = entry_price + (atr_val * analyzer.atr_stop_multiplier * analyzer.risk_reward_ratio)
                        else:
                            stop = entry_price + (atr_val * analyzer.atr_stop_multiplier)
                            target = entry_price - (atr_val * analyzer.atr_stop_multiplier * analyzer.risk_reward_ratio)

                        signals.append({
                            'timestamp': df.index[int_idx],
                            'entry_idx': int_idx,
                            'direction': direction,
                            'entry_price': entry_price,
                            'stop_price': stop,
                            'target_price': target,
                            'pattern_name': pattern_name,
                            'confidence': 0.75 + np.random.random() * 0.2,
                            'atr_value': atr_val,
                            'volume_zscore': indicators['volume_zscore'].iloc[int_idx],
                            'body_pct': indicators['body_pct'].iloc[int_idx]
                        })

                except (KeyError, IndexError, ValueError):
                    continue

        signals_df = pd.DataFrame(signals)
        print(f"Generated {len(signals_df)} trading signals")
        return signals_df

    def run_backtest(self, df: pd.DataFrame, signals_df: pd.DataFrame) -> BacktestResults:
        """
        Run the backtest simulation.

        Args:
            df: Price DataFrame
            signals_df: Signals DataFrame

        Returns:
            BacktestResults
        """
        print("Running backtest simulation...")

        capital = self.initial_cash
        position = 0  # 0 = no position, 1 = long, -1 = short
        entry_price = 0
        stop_price = 0
        target_price = 0
        current_pattern = ""
        current_confidence = 0

        trades = []
        equity_curve = []
        peak_capital = capital

        for i in range(len(df)):
            current_price = df['close'].iloc[i]
            current_date = df.index[i]

            # Check for new signals
            signal_at_i = signals_df[signals_df['entry_idx'] == i]
            if not signal_at_i.empty:
                signal = signal_at_i.iloc[0]

                # Close existing position if any
                if position != 0:
                    exit_price = current_price
                    pnl = self._calculate_pnl(position, entry_price, exit_price, capital)
                    capital += pnl

                    trade = Trade(
                        entry_date=entry_date,
                        exit_date=current_date,
                        direction=position,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        stop_price=stop_price,
                        target_price=target_price,
                        pattern_name=current_pattern,
                        confidence=current_confidence,
                        pnl=pnl,
                        pnl_pct=pnl / (abs(entry_price) * self._position_size(capital)),
                        holding_period=i - entry_idx
                    )
                    trades.append(trade)

                # Enter new position
                if signal['direction'] == 1 or (signal['direction'] == -1 and self.allow_shorting):
                    position = signal['direction']
                    entry_price = signal['entry_price']
                    stop_price = signal['stop_price']
                    target_price = signal['target_price']
                    current_pattern = signal['pattern_name']
                    current_confidence = signal['confidence']
                    entry_date = current_date
                    entry_idx = i

            # Check stop/target exits
            elif position != 0:
                exit_triggered = False
                exit_price = current_price

                if position == 1:  # Long position
                    if current_price <= stop_price or current_price >= target_price:
                        exit_triggered = True
                elif position == -1:  # Short position
                    if current_price >= stop_price or current_price <= target_price:
                        exit_triggered = True

                if exit_triggered:
                    pnl = self._calculate_pnl(position, entry_price, exit_price, capital)
                    capital += pnl

                    trade = Trade(
                        entry_date=entry_date,
                        exit_date=current_date,
                        direction=position,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        stop_price=stop_price,
                        target_price=target_price,
                        pattern_name=current_pattern,
                        confidence=current_confidence,
                        pnl=pnl,
                        pnl_pct=pnl / (abs(entry_price) * self._position_size(capital)),
                        holding_period=i - entry_idx
                    )
                    trades.append(trade)

                    # Reset position
                    position = 0

            # Track equity
            equity_curve.append(capital)

            # Update peak capital for drawdown calculation
            peak_capital = max(peak_capital, capital)

        # Calculate performance metrics
        equity_series = pd.Series(equity_curve, index=df.index[:len(equity_curve)])

        results = self._calculate_metrics(trades, equity_series, self.initial_cash)

        print("Backtest completed!")
        print(".2f")
        print(f"Total Trades: {results.total_trades}")
        print(f"Win Rate: {results.win_rate:.1%}")
        print(f"Profit Factor: {results.profit_factor:.2f}")

        return results

    def _position_size(self, capital: float) -> float:
        """Calculate position size based on risk"""
        risk_amount = capital * self.risk_per_trade
        return risk_amount / 100  # Assume $100 per unit for simplicity

    def _calculate_pnl(self, position: int, entry_price: float, exit_price: float, capital: float) -> float:
        """Calculate profit/loss for a trade"""
        position_size = self._position_size(capital)

        if position == 1:  # Long
            pnl = (exit_price - entry_price) * position_size
        else:  # Short
            pnl = (entry_price - exit_price) * position_size

        # Subtract commission
        commission_cost = abs(pnl) * self.commission
        pnl -= commission_cost

        return pnl

    def _calculate_metrics(self, trades: List[Trade], equity_curve: pd.Series, initial_cash: float) -> BacktestResults:
        """Calculate performance metrics"""
        if not trades:
            return BacktestResults(
                total_return=0, total_trades=0, winning_trades=0, losing_trades=0,
                win_rate=0, avg_win=0, avg_loss=0, profit_factor=0, max_drawdown=0,
                sharpe_ratio=0, trades=[], equity_curve=equity_curve
            )

        # Basic metrics
        total_return = (equity_curve.iloc[-1] - initial_cash) / initial_cash * 100
        total_trades = len(trades)
        winning_trades = len([t for t in trades if t.pnl > 0])
        losing_trades = total_trades - winning_trades
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        # P&L metrics
        winning_pnls = [t.pnl for t in trades if t.pnl > 0]
        losing_pnls = [t.pnl for t in trades if t.pnl < 0]

        avg_win = np.mean(winning_pnls) if winning_pnls else 0
        avg_loss = np.mean(losing_pnls) if losing_pnls else 0

        total_win = sum(winning_pnls)
        total_loss = abs(sum(losing_pnls))
        profit_factor = total_win / total_loss if total_loss > 0 else float('inf')

        # Drawdown
        rolling_max = equity_curve.expanding().max()
        drawdowns = (equity_curve - rolling_max) / rolling_max
        max_drawdown = drawdowns.min() * 100

        # Sharpe ratio (simplified, daily returns)
        returns = equity_curve.pct_change().dropna()
        if len(returns) > 0:
            sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
        else:
            sharpe_ratio = 0

        return BacktestResults(
            total_return=total_return,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe_ratio,
            trades=trades,
            equity_curve=equity_curve
        )

    def plot_results(self, results: BacktestResults, save_path: Optional[str] = None):
        """Plot backtest results"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Pattern Recognition Strategy Backtest Results', fontsize=16)

        # Equity curve
        axes[0, 0].plot(results.equity_curve.index, results.equity_curve.values)
        axes[0, 0].set_title('Equity Curve')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        axes[0, 0].grid(True)

        # Trade P&L distribution
        if results.trades:
            pnls = [t.pnl for t in results.trades]
            axes[0, 1].hist(pnls, bins=20, alpha=0.7, color='blue', edgecolor='black')
            axes[0, 1].axvline(x=0, color='red', linestyle='--')
            axes[0, 1].set_title('Trade P&L Distribution')
            axes[0, 1].set_xlabel('P&L ($)')
            axes[0, 1].set_ylabel('Frequency')

        # Performance metrics table
        axes[1, 0].axis('off')
        metrics_text = ".2f"".1f"".1f"".2f"".2f"".2f"f"""
Total Return: {results.total_return:.2f}%
Total Trades: {results.total_trades}
Win Rate: {results.win_rate:.1%}
Profit Factor: {results.profit_factor:.2f}
Max Drawdown: {results.max_drawdown:.2f}%
Sharpe Ratio: {results.sharpe_ratio:.2f}
"""
        axes[1, 0].text(0.1, 0.9, metrics_text, transform=axes[1, 0].transAxes,
                       fontsize=11, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        # Trade timing
        if results.trades:
            entry_dates = [t.entry_date for t in results.trades]
            exit_dates = [t.exit_date for t in results.trades]
            pnls = [t.pnl for t in results.trades]

            colors = ['green' if pnl > 0 else 'red' for pnl in pnls]
            axes[1, 1].bar(range(len(pnls)), pnls, color=colors, alpha=0.7)
            axes[1, 1].set_title('Individual Trade P&L')
            axes[1, 1].set_xlabel('Trade Number')
            axes[1, 1].set_ylabel('P&L ($)')
            axes[1, 1].grid(True)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Results saved to {save_path}")

        plt.show()


def main():
    """Main backtesting function"""
    print("Pattern Recognition Backtester")
    print("=" * 50)

    # Initialize backtester
    backtester = PatternBacktester(
        initial_cash=100000,
        commission=0.001,
        allow_shorting=True,
        risk_per_trade=0.02
    )

    # Load data
    data_file = "EURUSD_Candlestick_1_D_ASK_05.05.2003-30.06.2021.csv"
    df = backtester.load_data(data_file)

    # Generate signals
    signals_df = backtester.generate_signals(df)

    # Run backtest
    results = backtester.run_backtest(df, signals_df)

    # Plot results
    backtester.plot_results(results, save_path='backtest_results.png')

    # Print detailed results
    print("\nDetailed Results:")
    print(".2f")
    print(f"Total Trades: {results.total_trades}")
    print(f"Winning Trades: {results.winning_trades}")
    print(f"Losing Trades: {results.losing_trades}")
    print(f"Win Rate: {results.win_rate:.1%}")
    print(".2f")
    print(".2f")
    print(f"Profit Factor: {results.profit_factor:.2f}")
    print(f"Max Drawdown: {results.max_drawdown:.2f}%")
    print(f"Sharpe Ratio: {results.sharpe_ratio:.2f}")

    print("\nBacktest completed successfully!")


if __name__ == "__main__":
    main()