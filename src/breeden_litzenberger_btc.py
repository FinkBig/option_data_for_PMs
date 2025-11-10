#!/usr/bin/env python3
"""
Bitcoin Options Probability Calculator using Breeden-Litzenberger Method

This script fetches Bitcoin options data from Deribit and calculates
risk-neutral probabilities for price ranges using the Breeden-Litzenberger methodology.

Generates three charts:
1. btc_derivatives.png - Option price derivatives (dC/dK and dP/dK)
2. btc_probabilities_bar.png - Bar chart of price range probabilities
3. btc_probabilities_cdf.png - Cumulative distribution function with price ranges

Usage:
    python -m src.breeden_litzenberger_btc

Requirements:
    pip install requests pandas numpy matplotlib scipy
"""

import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.interpolate import PchipInterpolator

# Configuration
DERIBIT_BASE_URL = "https://www.deribit.com/api/v2/public"
TICKER = "BTC"
TARGET_YEAR = 2025
TARGET_MONTH = 11
TARGET_DAY = 28
RISK_FREE_RATE = 0.0  # Set to 0 for crypto

# Price ranges for probability calculation
PRICE_RANGES = [
    ("Below $100k", None, 100_000),
    ("$100k - $120k", 100_000, 120_000),
    ("$120k - $140k", 120_000, 140_000),
    ("$140k - $160k", 140_000, 160_000),
    ("Above $160k", 160_000, None),
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def fetch_deribit_options(ticker: str, target_date: datetime) -> pd.DataFrame:
    """Fetch options data from Deribit API for a specific expiration date."""
    print(f"Fetching {ticker} options data from Deribit...")
    
    # Get all instruments
    params = {"currency": ticker.upper(), "kind": "option", "expired": "false"}
    response = requests.get(f"{DERIBIT_BASE_URL}/get_instruments", params=params, timeout=10)
    response.raise_for_status()
    instruments_data = response.json()
    instruments = instruments_data.get("result", [])
    
    # Filter by expiration date
    expiry_day = target_date.date()
    target_instruments = [
        inst for inst in instruments
        if datetime.fromtimestamp(inst["expiration_timestamp"] / 1000, tz=timezone.utc).date() == expiry_day
    ]
    
    if not target_instruments:
        print(f"❌ No options found for expiration {expiry_day}")
        return pd.DataFrame()
    
    print(f"✓ Found {len(target_instruments)} instruments for {expiry_day}")
    
    # Get book summaries
    summary_params = {"currency": ticker.upper(), "kind": "option"}
    response = requests.get(f"{DERIBIT_BASE_URL}/get_book_summary_by_currency", params=summary_params, timeout=10)
    response.raise_for_status()
    summaries_data = response.json()
    summaries = summaries_data.get("result", [])
    summary_map = {s["instrument_name"]: s for s in summaries}
    
    # Build DataFrame
    rows = []
    for inst in target_instruments:
        name = inst["instrument_name"]
        summ = summary_map.get(name, {})
        iv_pct = summ.get("mark_iv")
        iv_decimal = iv_pct / 100 if iv_pct is not None else None
        
        rows.append({
            "contractSymbol": name,
            "strike": inst["strike"],
            "lastPrice": summ.get("last"),
            "mark": summ.get("mark_price"),
            "bid": summ.get("bid_price"),
            "ask": summ.get("ask_price"),
            "volume": summ.get("volume", 0),
            "openInterest": summ.get("open_interest", 0),
            "impliedVolatility": iv_decimal,
            "underlyingPrice": summ.get("underlying_price"),
        })
    
    options_df = pd.DataFrame(rows)
    if not options_df.empty:
        # Add expiration date
        expiry_dt = datetime.fromtimestamp(target_instruments[0]["expiration_timestamp"] / 1000, tz=timezone.utc)
        options_df["expiration"] = expiry_dt.isoformat()
    
    return options_df.sort_values("strike").reset_index(drop=True)


def calculate_confidence(df):
    """Calculate confidence score based on bid-ask spread and open interest."""
    oi_reference = 1_000_000  # $1M reference
    spread_reference = 10  # 10% reference
    
    mid = (df["bid"] + df["ask"]) / 2
    mid = mid.replace(0, np.nan)
    spread_pct = ((df["ask"] - df["bid"]) / mid).abs() * 100
    spread_pct = spread_pct.fillna(100.0)
    
    oi_dollars = df["openInterest"] * df["underlyingPrice"]
    
    spread_component = np.exp(-spread_pct / spread_reference)
    oi_component = np.minimum(oi_dollars / oi_reference, 1.0)
    
    confidence = spread_component * oi_component
    return confidence.values


def monotone_spline(strikes, premiums, increasing):
    """Fit monotone spline to option prices."""
    strikes = np.array(strikes)
    premiums = np.array(premiums)
    
    # Ensure monotonicity
    if increasing:
        for i in range(1, len(premiums)):
            if premiums[i] < premiums[i - 1]:
                premiums[i] = premiums[i - 1]
    else:
        for i in range(1, len(premiums)):
            if premiums[i] > premiums[i - 1]:
                premiums[i] = premiums[i - 1]
    
    return PchipInterpolator(strikes, premiums, extrapolate=False)


def digital_from_calls(spline, K0, r, T, K_min, K_max):
    """Q*(S_T ≥ K0) from calls via −∂C/∂K"""
    if K0 < K_min or K0 > K_max:
        return np.nan
    dC_dK = spline.derivative()(K0)
    if np.isnan(dC_dK):
        return np.nan
    q_rn = math.exp(r * T) * (-dC_dK)
    return float(np.clip(q_rn, 0.0, 1.0))


def digital_from_puts(spline, K0, r, T, K_min, K_max):
    """Q*(S_T ≥ K0) from puts: Q*(S_T ≥ K) = 1 − e^{rT} ∂P/∂K"""
    if K0 < K_min or K0 > K_max:
        return np.nan
    dP_dK = spline.derivative()(K0)
    if np.isnan(dP_dK):
        return np.nan
    q_rn = 1.0 - math.exp(r * T) * dP_dK
    return float(np.clip(q_rn, 0.0, 1.0))


def build_global_splines(calls_df, puts_df, S0):
    """Build global splines using all liquid strikes.
    Filters by: mark_price > 0 OR mid_price > 0 (liquid options).
    Prefers mark_price over mid for less noise."""
    calls = calls_df.copy()
    puts = puts_df.copy()
    
    # Prefer mark_price over mid for less noise
    calls_price_btc = calls['mark'].fillna((calls['bid'] + calls['ask']) / 2)
    puts_price_btc = puts['mark'].fillna((puts['bid'] + puts['ask']) / 2)
    
    # Filter for liquid strikes: mark > 0 OR (bid > 0 AND ask > 0)
    calls_liquid = calls[
        (calls['mark'] > 0) | ((calls['bid'].fillna(0) > 0) & (calls['ask'].fillna(0) > 0))
    ].copy()
    puts_liquid = puts[
        (puts['mark'] > 0) | ((puts['bid'].fillna(0) > 0) & (puts['ask'].fillna(0) > 0))
    ].copy()
    
    # Calculate USD prices
    calls_liquid['prem_usd'] = calls_price_btc[calls_liquid.index] * calls_liquid['underlyingPrice'].astype(float)
    puts_liquid['prem_usd'] = puts_price_btc[puts_liquid.index] * puts_liquid['underlyingPrice'].astype(float)
    
    # Calculate confidence for filtering
    calls_liquid['confidence'] = calculate_confidence(calls_liquid)
    puts_liquid['confidence'] = calculate_confidence(puts_liquid)
    
    # Filter by minimum confidence (use lower threshold for global splines)
    min_confidence = 0.05
    calls_filtered = calls_liquid[calls_liquid['confidence'] > min_confidence].copy()
    puts_filtered = puts_liquid[puts_liquid['confidence'] > min_confidence].copy()
    
    # If not enough strikes, lower threshold
    if len(calls_filtered) < 5 or len(puts_filtered) < 5:
        min_confidence = 0.01
        calls_filtered = calls_liquid[calls_liquid['confidence'] > min_confidence].copy()
        puts_filtered = puts_liquid[puts_liquid['confidence'] > min_confidence].copy()
    
    if calls_filtered.empty or puts_filtered.empty or len(calls_filtered) < 3 or len(puts_filtered) < 3:
        raise ValueError("Not enough liquid strikes to build global splines")
    
    # Fit global splines on all liquid strikes
    call_spline = monotone_spline(calls_filtered['strike'].values, 
                                  calls_filtered['prem_usd'].values, increasing=False)
    put_spline = monotone_spline(puts_filtered['strike'].values, 
                                 puts_filtered['prem_usd'].values, increasing=True)
    
    call_K_min, call_K_max = calls_filtered['strike'].min(), calls_filtered['strike'].max()
    put_K_min, put_K_max = puts_filtered['strike'].min(), puts_filtered['strike'].max()
    
    return (call_spline, put_spline, call_K_min, call_K_max, put_K_min, put_K_max,
            calls_filtered, puts_filtered)


def calculate_probabilities_unified(calls_df, puts_df, target_prices, S0, r, T):
    """Calculate probabilities for multiple target prices using global splines.
    This ensures consistency and monotonicity across all calculations."""
    # Build global splines once using all liquid strikes
    (call_spline, put_spline, call_K_min, call_K_max, put_K_min, put_K_max,
     calls_filtered, puts_filtered) = build_global_splines(calls_df, puts_df, S0)
    
    # Calculate probabilities for all targets using the same global splines
    results = {}
    for target in target_prices:
        if target is None:
            continue
        
        # Ensure target is within range, use boundary if needed
        target_call = max(call_K_min, min(target, call_K_max))
        target_put = max(put_K_min, min(target, put_K_max))
        
        q_call = digital_from_calls(call_spline, target_call, r, T, call_K_min, call_K_max)
        q_put = digital_from_puts(put_spline, target_put, r, T, put_K_min, put_K_max)
        
        # Handle NaN
        if np.isnan(q_call):
            q_call = 1.0 if target < call_K_min else (0.0 if target > call_K_max else 0.5)
        if np.isnan(q_put):
            q_put = 1.0 if target < put_K_min else (0.0 if target > put_K_max else 0.5)
        
        # Weight by liquidity (from global filtered dataset)
        call_spread_mean = (calls_filtered['ask'] - calls_filtered['bid']).mean()
        call_oi_sum = calls_filtered['openInterest'].sum()
        w_call = call_oi_sum / max(call_spread_mean, 1e-8)
        
        put_spread_mean = (puts_filtered['ask'] - puts_filtered['bid']).mean()
        put_oi_sum = puts_filtered['openInterest'].sum()
        w_put = put_oi_sum / max(put_spread_mean, 1e-8)
        
        weight_call = w_call / (w_call + w_put) if (w_call + w_put) > 0 else 0.5
        
        q_blend = weight_call * q_call + (1.0 - weight_call) * q_put
        results[target] = q_blend
    
    return results


def calculate_range_probability(calls_df, puts_df, lower_bound, upper_bound, S0, r, T):
    """Calculate probability of price being in a range [lower, upper)
    Uses unified calculation for consistency."""
    if lower_bound is None and upper_bound is None:
        return 1.0
    
    # Collect all target prices we need
    target_prices = []
    if lower_bound is not None:
        target_prices.append(lower_bound)
    if upper_bound is not None:
        target_prices.append(upper_bound)
    
    try:
        # Calculate all probabilities using unified approach
        probs = calculate_probabilities_unified(calls_df, puts_df, target_prices, S0, r, T)
        
        if lower_bound is None:
            prob_above_upper = probs.get(upper_bound, np.nan)
            if np.isnan(prob_above_upper):
                return np.nan
            return 1.0 - prob_above_upper
        elif upper_bound is None:
            prob_above_lower = probs.get(lower_bound, np.nan)
            return prob_above_lower if not np.isnan(prob_above_lower) else np.nan
        else:
            prob_above_lower = probs.get(lower_bound, np.nan)
            prob_above_upper = probs.get(upper_bound, np.nan)
            if np.isnan(prob_above_lower) or np.isnan(prob_above_upper):
                return np.nan
            
            # Ensure monotonicity
            if prob_above_lower < prob_above_upper:
                result = 0.0
            else:
                result = prob_above_lower - prob_above_upper
            
            return max(0.0, min(1.0, result))
    except (ValueError, Exception):
        return np.nan


def main():
    print("=" * 80)
    print("Bitcoin Options Probability Calculator - Breeden-Litzenberger Method")
    print("=" * 80)
    print()
    
    # Set target date
    target_date = datetime(TARGET_YEAR, TARGET_MONTH, TARGET_DAY, tzinfo=timezone.utc)
    print(f"Target expiration date: {target_date.date()}")
    
    # Fetch options data
    options_df = fetch_deribit_options(TICKER, target_date)
    
    if options_df.empty:
        print("❌ Could not fetch options data. Exiting.")
        return
    
    # Split into calls and puts
    calls_mask = options_df["contractSymbol"].apply(lambda x: x.split("-")[-1] == "C")
    calls_df = options_df[calls_mask].copy()
    puts_df = options_df[~calls_mask].copy()
    
    # Get current price
    S0 = calls_df['underlyingPrice'].iloc[0] if len(calls_df) > 0 else None
    if S0 is None:
        S0 = puts_df['underlyingPrice'].iloc[0] if len(puts_df) > 0 else None
    
    if S0 is None:
        print("❌ Could not determine current Bitcoin price. Exiting.")
        return
    
    # Calculate time to expiration
    now = datetime.now(timezone.utc)
    expiry_dt = datetime.fromisoformat(options_df['expiration'].iloc[0]).replace(tzinfo=timezone.utc)
    days_to_exp = (expiry_dt - now).total_seconds() / 86400
    T = days_to_exp / 365
    
    r = RISK_FREE_RATE
    
    print(f"✓ Current Bitcoin price: ${S0:,.2f}")
    print(f"✓ Expiration: {expiry_dt.date()}")
    print(f"✓ Days to expiration: {days_to_exp:.1f}")
    print(f"✓ Risk-free rate: {r*100:.2f}%")
    print(f"✓ Number of call strikes: {len(calls_df)}")
    print(f"✓ Number of put strikes: {len(puts_df)}")
    print()
    
    # Calculate probabilities for each price range
    print("=" * 80)
    print("BITCOIN PRICE RANGE PROBABILITIES")
    print("=" * 80)
    print()
    
    range_results = []
    for range_name, lower, upper in PRICE_RANGES:
        try:
            prob = calculate_range_probability(calls_df, puts_df, lower, upper, S0, r, T)
            range_results.append((range_name, lower, upper, prob))
            if not np.isnan(prob):
                print(f"{range_name:20s}: {prob:>6.2%}")
            else:
                print(f"{range_name:20s}:   nan%")
        except Exception as e:
            print(f"{range_name:20s}: ERROR - {e}")
            range_results.append((range_name, lower, upper, None))
    
    print()
    
    # Verify probabilities sum to ~1.0
    valid_probs = [r[3] for r in range_results if r[3] is not None and not np.isnan(r[3])]
    if valid_probs:
        total_prob = sum(valid_probs)
        print(f"Sum of probabilities: {total_prob:.4f}")
        print()
    
    # Build global splines for plotting
    print("Building global splines from all liquid strikes...")
    try:
        (call_spline_global, put_spline_global, call_K_min_global, call_K_max_global,
         put_K_min_global, put_K_max_global, calls_filtered_global, puts_filtered_global) = \
            build_global_splines(calls_df, puts_df, S0)
        print(f"✓ Global splines built: Calls [{call_K_min_global:,.0f}, {call_K_max_global:,.0f}], "
              f"Puts [{put_K_min_global:,.0f}, {put_K_max_global:,.0f}]")
    except Exception as e:
        print(f"❌ Could not build global splines: {e}")
        print("Cannot generate charts without splines. Exiting.")
        return
    
    # Generate charts
    print()
    print("Generating charts...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Derivatives plot
    call_derivative = call_spline_global.derivative()
    put_derivative = put_spline_global.derivative()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    K_fine_call = np.linspace(call_K_min_global, call_K_max_global, 200)
    ax1.plot(K_fine_call, call_derivative(K_fine_call), 'b-', linewidth=2, label='dC/dK')
    ax1.axvline(S0, color='green', linestyle='--', alpha=0.5, label='Spot Price')
    ax1.axhline(0, color='black', linestyle='-', alpha=0.3)
    ax1.set_xlabel('Strike Price')
    ax1.set_ylabel('Derivative')
    ax1.set_title('Call Price Derivative (dC/dK)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    K_fine_put = np.linspace(put_K_min_global, put_K_max_global, 200)
    ax2.plot(K_fine_put, put_derivative(K_fine_put), 'r-', linewidth=2, label='dP/dK')
    ax2.axvline(S0, color='green', linestyle='--', alpha=0.5, label='Spot Price')
    ax2.axhline(0, color='black', linestyle='-', alpha=0.3)
    ax2.set_xlabel('Strike Price')
    ax2.set_ylabel('Derivative')
    ax2.set_title('Put Price Derivative (dP/dK)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    chart_path = OUTPUT_DIR / 'btc_derivatives.png'
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {chart_path}")
    plt.close()
    
    # 2. Bar chart of probabilities
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    range_names = [r[0] for r in range_results if r[3] is not None and not np.isnan(r[3])]
    probs = [r[3] for r in range_results if r[3] is not None and not np.isnan(r[3])]
    colors = plt.cm.viridis(np.linspace(0, 1, len(probs)))
    
    ax.barh(range_names, probs, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
    ax.set_title('Bitcoin Price Range Probabilities\nNov 28, 2025 Expiration', 
                      fontsize=14, fontweight='bold')
    ax.set_xlim(0, max(probs) * 1.1 if probs else 1.0)
    ax.grid(True, alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    for i, (name, prob) in enumerate(zip(range_names, probs)):
        ax.text(prob + 0.01, i, f'{prob:.1%}', va='center', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    chart_path = OUTPUT_DIR / 'btc_probabilities_bar.png'
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {chart_path}")
    plt.close()
    
    # 3. CDF plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    
    # Create price range for CDF
    price_range = np.linspace(max(20_000, 0.3 * S0), min(250_000, 2.5 * S0), 500)
    
    prob_calls = []
    prob_puts = []
    for K in price_range:
        if K < call_K_min_global:
            prob_calls.append(1.0)
        elif K > call_K_max_global:
            prob_calls.append(0.0)
        else:
            p = digital_from_calls(call_spline_global, K, r, T, call_K_min_global, call_K_max_global)
            prob_calls.append(1.0 if np.isnan(p) and K < call_K_min_global else (0.0 if np.isnan(p) else p))
        
        if K < put_K_min_global:
            prob_puts.append(1.0)
        elif K > put_K_max_global:
            prob_puts.append(0.0)
        else:
            p = digital_from_puts(put_spline_global, K, r, T, put_K_min_global, put_K_max_global)
            prob_puts.append(1.0 if np.isnan(p) and K < put_K_min_global else (0.0 if np.isnan(p) else p))
    
    prob_calls = np.array(prob_calls)
    prob_puts = np.array(prob_puts)
    
    # Plot CDF
    ax.plot(price_range, prob_calls, 'b-', linewidth=2, label='From Calls', alpha=0.7)
    ax.plot(price_range, prob_puts, 'r-', linewidth=2, label='From Puts', alpha=0.7)
    ax.axvline(S0, color='green', linestyle='--', linewidth=2, alpha=0.5, label=f'Current: ${S0:,.0f}')
    
    # Highlight price ranges
    for i, (range_name, lower, upper, prob) in enumerate(range_results):
        if prob is not None and not np.isnan(prob) and prob > 0:
            color = colors[i] if i < len(colors) else 'gray'
            if lower is None:
                mask = price_range < upper
            elif upper is None:
                mask = price_range >= lower
            else:
                mask = (price_range >= lower) & (price_range < upper)
            
            if np.any(mask):
                valid_prices = price_range[mask]
                if len(valid_prices) > 0:
                    ax.axvspan(valid_prices.min(), valid_prices.max(),
                                   alpha=0.2, color=color, label=range_name)
    
    ax.set_xlabel('Bitcoin Price at Expiration (USD)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Probability (S_T ≥ Price)', fontsize=12, fontweight='bold')
    ax.set_title('Risk-Neutral CDF with Price Ranges', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    chart_path = OUTPUT_DIR / 'btc_probabilities_cdf.png'
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {chart_path}")
    plt.close()
    
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for range_name, lower, upper, prob in range_results:
        if prob is not None and not np.isnan(prob):
            print(f"  {range_name:20s}: {prob:>6.2%}")
    print("=" * 80)
    print()
    print(f"✓ Analysis complete! Charts saved in: {OUTPUT_DIR.resolve()}")
    print(f"  • {(OUTPUT_DIR / 'btc_derivatives.png').name}")
    print(f"  • {(OUTPUT_DIR / 'btc_probabilities_bar.png').name}")
    print(f"  • {(OUTPUT_DIR / 'btc_probabilities_cdf.png').name}")


if __name__ == "__main__":
    main()
