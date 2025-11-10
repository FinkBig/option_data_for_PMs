# Bitcoin Options Probability Calculator

A standalone Python script that fetches Bitcoin options data from Deribit and calculates risk-neutral probabilities for price ranges using the Breeden-Litzenberger methodology. Clone the repo, install the dependencies, and run one command to reproduce the analysis and export the charts.

Project layout:

```
.
├── outputs/                   # Generated charts (overwritten each run)
├── src/
│   ├── __init__.py
│   └── breeden_litzenberger_btc.py
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Features

- Fetches real-time Bitcoin options data from Deribit API
- Calculates market-implied probabilities for Bitcoin price ranges
- Generates three visualization charts (saved in `outputs/`):
  - `outputs/btc_derivatives.png` - Option price derivatives (dC/dK and dP/dK)
  - `outputs/btc_probabilities_bar.png` - Bar chart of price range probabilities
  - `outputs/btc_probabilities_cdf.png` - Cumulative distribution function with price ranges

## Installation

1. Install Python 3.9 or higher (tested on macOS 15.1 with Python 3.12)
2. Install required packages:

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install requests pandas numpy matplotlib scipy
```

## Usage

From the project root:

```bash
git clone https://github.com/FinkBig/option_data_for_PMs.git
cd option_data_for_PMs
python3 -m src.breeden_litzenberger_btc
```

If `python3` is not available, substitute `python`.

**Note:** The script can be run directly without a virtual environment. If you prefer to use a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 -m src.breeden_litzenberger_btc
```

The script will:
1. Fetch Bitcoin options data from the Deribit public API (no credentials needed)
2. Calculate probabilities for the following price ranges:
   - Below $100k
   - $100k - $120k
   - $120k - $140k
   - $140k - $160k
   - Above $160k
3. Generate three PNG charts inside `outputs/`
4. Display the calculated probabilities in the terminal

## Configuration

You can modify the following constants near the top of `breeden_litzenberger_btc.py`:

- `TARGET_YEAR`, `TARGET_MONTH`, `TARGET_DAY` – Expiration date in UTC
- `RISK_FREE_RATE` – Continuously compounded rate (defaults to `0.0`)
- `PRICE_RANGES` – List of tuples in the form `(label, lower_bound, upper_bound)`

Lower bounds are inclusive and upper bounds are exclusive. Use `None` to indicate open-ended ranges.

## Output

The script generates three PNG files inside `outputs/` (overwritten on each run):
- `outputs/btc_derivatives.png` - Shows the first derivatives of call and put option prices
- `outputs/btc_probabilities_bar.png` - Bar chart showing probabilities for each price range
- `outputs/btc_probabilities_cdf.png` - Cumulative distribution function with highlighted price ranges

## Sample Output

```
Below $100k         : 24.22%
$100k - $120k       : 69.07%
$120k - $140k       :  6.60%
$140k - $160k       :  0.02%
Above $160k         :  0.10%

Sum of probabilities: 1.0000
```

Generated 17 November 2025 using the Deribit BTC option chain expiring 28 November 2025. Values will change with market data.

## Troubleshooting

- Ensure you have internet access; Deribit public endpoints are required.
- Deribit may rate-limit rapid repeated requests. Wait a few seconds and retry if a run fails.
- Delete any stale PNG files if you want a clean output directory; they will be overwritten on the next run.

## License

Released under the MIT License. See `LICENSE` for details.
