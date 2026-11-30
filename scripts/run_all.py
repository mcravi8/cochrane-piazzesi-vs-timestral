"""Main pipeline entry point.
Runs the Cochrane-Piazzesi replication and Timestral comparison on Fama-Bliss data.
"""

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
from src.data_loaders import load_yields, build_forward_rates, build_excess_returns
from src.cp_factor import construct_cp_factor, replication_checks
from src.oos_evaluation import expanding_window_oos, summarize_oos
from src.strategies import exponential_error_strategy, dual_ma_entry_exit, performance_stats
from src.stress import run_stress_comparison, named_shocks


def main():
    print("Loading Fama-Bliss yields...")
    yields = load_yields(source="fama_bliss")
    print(f"Yields shape: {yields.shape}")

    print("Building forwards and excess returns...")
    forwards = build_forward_rates(yields)
    rx = build_excess_returns(yields)
    print(f"Excess returns shape: {rx.shape}")

    print("Constructing CP factor (in-sample 1964-2003)...")
    factor, model = construct_cp_factor(forwards, rx)
    replication_checks(model)

    print("\nRunning expanding-window OOS (including Timestral 28M)...")
    oos = expanding_window_oos(
        forwards,
        rx,
        yields=yields,
        start_oos="1990-01-01",
        include_timestral=True,
        model_size="28M",
    )
    print(f"OOS periods: {len(oos)}")
    summary = summarize_oos(oos)
    print("OOS summary:", summary)
    out_dir = Path(__file__).parent.parent / "results"
    oos.to_csv(out_dir / "oos_forecasts_fb.csv")
    print("Saved OOS forecasts to results/oos_forecasts_fb.csv")

    print("\nDuration-timing strategy evaluation (main rule: 6-month EMA error scaling)...")
    rows = []
    for col in ["cp", "timestral", "hybrid"]:
        if col in oos.columns and oos[col].notna().sum() > 20:
            _, ret = exponential_error_strategy(oos, col, half_life=6, max_position=0.75)
            stats = performance_stats(ret)
            stats["forecast"] = col
            rows.append(stats)
            print(f"  {col}: Sharpe {stats.get('sharpe', 'n/a')}, Max DD {stats.get('max_dd', 'n/a')}")
    if rows:
        strat_df = pd.DataFrame(rows)
        print(strat_df.to_string(index=False))
        strat_df.to_csv(out_dir / "strategy_performance_ema_error.csv", index=False)

    print("\nAlternative rule (dual MA entry/exit)...")
    rows_alt = []
    for col in ["cp", "timestral", "hybrid"]:
        if col in oos.columns and oos[col].notna().sum() > 20:
            _, ret = dual_ma_entry_exit(oos, col)
            stats = performance_stats(ret)
            stats["forecast"] = col
            rows_alt.append(stats)
    if rows_alt:
        alt_df = pd.DataFrame(rows_alt)
        print(alt_df.to_string(index=False))
        alt_df.to_csv(out_dir / "strategy_performance_dual_ma.csv", index=False)

    print("\nStress testing...")
    stress = run_stress_comparison(oos, alpha=0.99)
    print("VaR/ES comparison:", stress)
    shocks = named_shocks(None, {"+200bp parallel": 200, "bear steepener": 150})
    print("Named shocks:", shocks)
    pd.DataFrame([stress]).to_csv(out_dir / "stress_results.csv", index=False)
    print("Saved stress results to results/stress_results.csv")


if __name__ == "__main__":
    main()
