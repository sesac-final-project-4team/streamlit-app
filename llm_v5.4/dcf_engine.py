import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# =========================================================
# UI / app config
# =========================================================
RANGE_WIDTHS = {
    "growth": 1.50,     # +/- 1.50 %p
    "margin": 0.75,     # +/- 0.75 %p
    "wacc": 0.25,       # +/- 0.25 %p
    "terminal": 0.25,   # +/- 0.25 %p
}

DEFAULT_WIDTHS_PP = RANGE_WIDTHS.copy()

STEPS = {
    "growth": 0.50,
    "margin": 0.10,
    "wacc": 0.10,
    "terminal": 0.10,
}


# =========================================================
# Path helpers
# =========================================================
def _to_path(value: str | Path) -> Path:
    return value if isinstance(value, Path) else Path(value)


def resolve_data_dir(data_dir: str | Path, kind: str) -> Path:
    """
    Resolve either a project-style directory such as:
      data/dcf, data/stock_price
    or a flat working directory that contains the JSON files directly.
    """
    data_dir = _to_path(data_dir)

    candidates = [
        data_dir,
        Path.cwd() / data_dir,
        Path(__file__).resolve().parent / data_dir,
        Path(__file__).resolve().parent,
        Path.cwd(),
        Path("/mnt/data"),
    ]

    for candidate in candidates:
        candidate = candidate.resolve() if candidate.exists() else candidate
        if kind == "dcf":
            if candidate.exists() and any(p.name.endswith(".json") and not p.name.endswith("_stock_price.json") for p in candidate.glob("*.json")):
                return candidate
        elif kind == "price":
            if candidate.exists() and any(p.name.endswith("_stock_price.json") for p in candidate.glob("*.json")):
                return candidate

    return data_dir


def resolve_dcf_json_path(ticker: str, data_dir: str | Path) -> Path:
    dcf_dir = resolve_data_dir(data_dir, "dcf")
    candidates = [
        dcf_dir / f"{ticker}.json",
        Path(__file__).resolve().parent / f"{ticker}.json",
        Path("/mnt/data") / f"{ticker}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def resolve_price_json_path(ticker: str, data_dir: str | Path) -> Path:
    price_dir = resolve_data_dir(data_dir, "price")
    candidates = [
        price_dir / f"{ticker}_stock_price.json",
        Path(__file__).resolve().parent / f"{ticker}_stock_price.json",
        Path("/mnt/data") / f"{ticker}_stock_price.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


# =========================================================
# Loaders / normalizers
# =========================================================
def load_financial_json(json_path: str | Path) -> pd.DataFrame:
    json_path = _to_path(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data).copy()
    if df.empty:
        return df

    df["year"] = df["year"].astype(int)

    numeric_cols = [
        "revenue",
        "revenuePercentage",
        "ebit",
        "ebitPercentage",
        "depreciation",
        "depreciationPercentage",
        "receivables",
        "receivablesPercentage",
        "inventories",
        "inventoriesPercentage",
        "payable",
        "payablePercentage",
        "capitalExpenditure",
        "capitalExpenditurePercentage",
        "taxRate",
        "ufcf",
        "wacc",
        "longTermGrowthRate",
        "netDebt",
        "dilutedSharesOutstanding",
        "freeCashFlowT1",
        "price",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.sort_values("year").reset_index(drop=True)


def load_financial_data(json_path: str | Path) -> pd.DataFrame:
    return load_financial_json(json_path)


def load_dcf_json(ticker: str, data_dir: str | Path) -> pd.DataFrame:
    return load_financial_json(resolve_dcf_json_path(ticker, data_dir))


def normalize_dcf_inputs(raw_data: pd.DataFrame | Sequence[dict] | str | Path) -> pd.DataFrame:
    if isinstance(raw_data, pd.DataFrame):
        df = raw_data.copy()
    elif isinstance(raw_data, (str, Path)):
        df = load_financial_json(raw_data)
    else:
        df = pd.DataFrame(raw_data).copy()

    if df.empty:
        return df

    rename_map = {
        "revenuePercentage": "rev_growth",
        "ebitPercentage": "op_margin",
        "longTermGrowthRate": "terminal_g",
    }
    out = df.rename(columns=rename_map).copy()

    required = ["year", "rev_growth", "op_margin", "wacc", "terminal_g", "price"]
    for col in required:
        if col not in out.columns:
            out[col] = np.nan

    out["year"] = out["year"].astype(int)
    return out.sort_values("year").reset_index(drop=True)


def load_price_history(ticker: str, data_dir: str | Path) -> pd.DataFrame:
    path = resolve_price_json_path(ticker, data_dir)
    if not path.exists():
        return pd.DataFrame(columns=["Date", "Close"])

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    if df.empty:
        return pd.DataFrame(columns=["Date", "Close"])

    df["Date"] = pd.to_datetime(df["date"])
    df["Close"] = pd.to_numeric(df["price"], errors="coerce")
    return df[["Date", "Close"]].sort_values("Date").reset_index(drop=True)


def load_current_price(ticker: str, data_dir: str | Path) -> Optional[float]:
    price_df = load_price_history(ticker, data_dir)
    if not price_df.empty:
        return float(price_df["Close"].iloc[-1])

    dcf_path = resolve_dcf_json_path(ticker, Path("/mnt/data"))
    if dcf_path.exists():
        dcf_df = load_financial_json(dcf_path)
        if not dcf_df.empty and "price" in dcf_df.columns:
            return float(dcf_df["price"].dropna().iloc[-1])
    return None


def get_available_tickers(data_dir: str | Path) -> list[str]:
    dcf_dir = resolve_data_dir(data_dir, "dcf")
    if not dcf_dir.exists():
        return []

    tickers = sorted(
        p.stem for p in dcf_dir.glob("*.json") if not p.name.endswith("_stock_price.json")
    )
    return tickers


# =========================================================
# Core helpers
# =========================================================
def get_base_row(df: pd.DataFrame, base_year: int) -> pd.Series:
    base_candidates = df[df["year"] <= base_year]
    if not base_candidates.empty:
        return base_candidates.sort_values("year").iloc[-1]
    return df.sort_values("year").iloc[0]


def build_year_map(df: pd.DataFrame) -> Dict[int, pd.Series]:
    return {int(row["year"]): row for _, row in df.iterrows()}


def sample_pert(minimum: float, mode: float, maximum: float, lamb: float = 4.0, rng=None) -> float:
    if rng is None:
        rng = np.random.default_rng()

    if maximum <= minimum:
        return float(mode)

    mode = min(max(mode, minimum), maximum)
    alpha = 1.0 + lamb * (mode - minimum) / (maximum - minimum)
    beta = 1.0 + lamb * (maximum - mode) / (maximum - minimum)
    return float(minimum + rng.beta(alpha, beta) * (maximum - minimum))


def pert_around_mode_pp(mode_pp: float, width_pp: float, rng, floor_pp=None, ceil_pp=None) -> float:
    lo = mode_pp - width_pp
    hi = mode_pp + width_pp

    if floor_pp is not None:
        lo = max(lo, floor_pp)
    if ceil_pp is not None:
        hi = min(hi, ceil_pp)

    if hi < lo:
        lo, hi = hi, lo

    return sample_pert(lo, mode_pp, hi, rng=rng)


def get_assumption_shift_map(anchor_row: Dict[str, Any] | pd.Series, user_inputs: Dict[str, float]) -> Dict[str, float]:
    return {
        "growth": float(user_inputs["g"]) - float(anchor_row["rev_growth"]),
        "margin": float(user_inputs["m"]) - float(anchor_row["op_margin"]),
        "wacc": float(user_inputs["w"]) - float(anchor_row["wacc"]),
        "terminal": float(user_inputs["t"]) - float(anchor_row["terminal_g"]),
    }


def get_explicit_horizon(df: pd.DataFrame, base_year: int, max_horizon: int = 5) -> int:
    max_json_year = int(df["year"].max())
    remaining = max(1, max_json_year - base_year)
    return int(min(max_horizon, remaining))


# =========================================================
# Deterministic DCF path
# =========================================================
def build_roll_forward_path(
    df: pd.DataFrame,
    base_year: int,
    explicit_horizon: int = 5,
    assumption_shifts_pp: Optional[Dict[str, float]] = None,
    sampled_inputs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    assumption_shifts_pp = assumption_shifts_pp or {
        "growth": 0.0,
        "margin": 0.0,
        "wacc": 0.0,
        "terminal": 0.0,
    }

    base_row = get_base_row(df, base_year)
    year_map = build_year_map(df)
    max_json_year = int(df["year"].max())

    explicit_years = list(range(base_year + 1, base_year + explicit_horizon + 1))

    shares = float(base_row["dilutedSharesOutstanding"])
    net_debt = float(base_row["netDebt"])
    prev_revenue = float(base_row["revenue"])
    prev_fcff = float(base_row["ufcf"])
    prev_nwc = float(base_row["receivables"] + base_row["inventories"] - base_row["payable"])

    if sampled_inputs is None:
        wacc = (float(base_row["wacc"]) + assumption_shifts_pp["wacc"]) / 100.0
        terminal_g = (float(base_row["longTermGrowthRate"]) + assumption_shifts_pp["terminal"]) / 100.0
    else:
        wacc = float(sampled_inputs["wacc"])
        terminal_g = float(sampled_inputs["terminal_g"])

    if terminal_g >= wacc:
        terminal_g = wacc - 0.005
    if terminal_g <= -0.99:
        terminal_g = -0.99

    rows = []
    pv_sum = 0.0

    for t, year in enumerate(explicit_years, start=1):
        if year <= max_json_year:
            row = year_map[year]
            if sampled_inputs is None:
                growth = (float(row["revenuePercentage"]) + assumption_shifts_pp["growth"]) / 100.0
                margin = (float(row["ebitPercentage"]) + assumption_shifts_pp["margin"]) / 100.0
            else:
                growth = float(sampled_inputs["growth_by_year"].get(year, sampled_inputs.get("fallback_growth", 0.0)))
                margin = float(sampled_inputs["margin_by_year"].get(year, sampled_inputs.get("fallback_margin", 0.0)))

            tax_rate = float(row["taxRate"]) / 100.0
            dep_pct = float(row["depreciationPercentage"]) / 100.0
            capex_pct = abs(float(row["capitalExpenditurePercentage"])) / 100.0
            nwc_ratio = (
                float(row["receivablesPercentage"])
                + float(row["inventoriesPercentage"])
                - float(row["payablePercentage"])
            ) / 100.0

            revenue = prev_revenue * (1.0 + growth)
            ebit = revenue * margin
            ebiat = ebit * (1.0 - tax_rate)
            depreciation = revenue * dep_pct
            capex = revenue * capex_pct
            nwc = revenue * nwc_ratio
            delta_nwc = nwc - prev_nwc
            fcff = ebiat + depreciation - capex - delta_nwc

            prev_revenue = revenue
            prev_nwc = nwc
            prev_fcff = fcff

            rows.append(
                {
                    "year": year,
                    "period": t,
                    "revenue": revenue,
                    "growth": growth,
                    "margin": margin,
                    "fcff": fcff,
                    "source": "explicit_rebuilt_from_json",
                }
            )
        else:
            fcff = prev_fcff * (1.0 + terminal_g)
            prev_fcff = fcff
            rows.append(
                {
                    "year": year,
                    "period": t,
                    "revenue": np.nan,
                    "growth": np.nan,
                    "margin": np.nan,
                    "fcff": fcff,
                    "source": "bridge_fcff",
                }
            )

        pv_fcff = rows[-1]["fcff"] / ((1.0 + wacc) ** t)
        rows[-1]["discount_factor"] = (1.0 + wacc) ** t
        rows[-1]["pv_fcff"] = pv_fcff
        pv_sum += pv_fcff

    terminal_next_fcf = prev_fcff * (1.0 + terminal_g)
    terminal_year = explicit_years[-1]
    terminal_value = terminal_next_fcf / (wacc - terminal_g)
    pv_terminal = terminal_value / ((1.0 + wacc) ** explicit_horizon)

    enterprise_value = pv_sum + pv_terminal
    equity_value = enterprise_value - net_debt
    fair_value_per_share = equity_value / shares

    return {
        "base_year": base_year,
        "explicit_years": explicit_years,
        "terminal_year": terminal_year,
        "terminal_next_year_fcf": terminal_next_fcf,
        "wacc": wacc,
        "terminal_g": terminal_g,
        "pv_explicit_fcff": pv_sum,
        "terminal_value": terminal_value,
        "pv_terminal": pv_terminal,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "fair_value_per_share": fair_value_per_share,
        "schedule": pd.DataFrame(rows),
    }


# =========================================================
# Monte Carlo assumption sampler
# =========================================================
def sample_mc_inputs(
    df: pd.DataFrame,
    base_year: int,
    explicit_horizon: int,
    rng,
    widths_pp: Optional[Dict[str, float]] = None,
    assumption_shifts_pp: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    widths_pp = widths_pp or DEFAULT_WIDTHS_PP
    assumption_shifts_pp = assumption_shifts_pp or {
        "growth": 0.0,
        "margin": 0.0,
        "wacc": 0.0,
        "terminal": 0.0,
    }

    base_row = get_base_row(df, base_year)
    year_map = build_year_map(df)
    max_json_year = int(df["year"].max())
    explicit_years = list(range(base_year + 1, base_year + explicit_horizon + 1))

    wacc_mode_pp = float(base_row["wacc"]) + assumption_shifts_pp["wacc"]
    terminal_mode_pp = float(base_row["longTermGrowthRate"]) + assumption_shifts_pp["terminal"]

    sampled_wacc_pp = pert_around_mode_pp(
        mode_pp=wacc_mode_pp,
        width_pp=widths_pp["wacc"],
        rng=rng,
        floor_pp=0.01,
    )
    sampled_terminal_pp = pert_around_mode_pp(
        mode_pp=terminal_mode_pp,
        width_pp=widths_pp["terminal"],
        rng=rng,
        floor_pp=-5.0,
    )

    sampled_wacc = sampled_wacc_pp / 100.0
    sampled_terminal_g = sampled_terminal_pp / 100.0
    if sampled_terminal_g >= sampled_wacc - 0.005:
        sampled_terminal_g = sampled_wacc - 0.005

    growth_by_year: Dict[int, float] = {}
    margin_by_year: Dict[int, float] = {}

    fallback_growth = (float(base_row["revenuePercentage"]) + assumption_shifts_pp["growth"]) / 100.0
    fallback_margin = (float(base_row["ebitPercentage"]) + assumption_shifts_pp["margin"]) / 100.0

    for year in explicit_years:
        if year <= max_json_year:
            row = year_map[year]
            growth_mode_pp = float(row["revenuePercentage"]) + assumption_shifts_pp["growth"]
            margin_mode_pp = float(row["ebitPercentage"]) + assumption_shifts_pp["margin"]

            growth_by_year[year] = pert_around_mode_pp(
                mode_pp=growth_mode_pp,
                width_pp=widths_pp["growth"],
                rng=rng,
                floor_pp=-50.0,
            ) / 100.0
            margin_by_year[year] = pert_around_mode_pp(
                mode_pp=margin_mode_pp,
                width_pp=widths_pp["margin"],
                rng=rng,
                floor_pp=-50.0,
            ) / 100.0

    return {
        "wacc": sampled_wacc,
        "terminal_g": sampled_terminal_g,
        "growth_by_year": growth_by_year,
        "margin_by_year": margin_by_year,
        "fallback_growth": fallback_growth,
        "fallback_margin": fallback_margin,
    }


# =========================================================
# Monte Carlo DCF engine
# =========================================================
def run_monte_carlo_dcf(
    df: pd.DataFrame,
    base_year: int,
    explicit_horizon: int = 5,
    n_sims: int = 10000,
    seed: int = 42,
    widths_pp: Optional[Dict[str, float]] = None,
    assumption_shifts_pp: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    widths_pp = widths_pp or DEFAULT_WIDTHS_PP
    assumption_shifts_pp = assumption_shifts_pp or {
        "growth": 0.0,
        "margin": 0.0,
        "wacc": 0.0,
        "terminal": 0.0,
    }

    rng = np.random.default_rng(seed)
    samples = np.empty(n_sims, dtype=float)

    for i in range(n_sims):
        sampled_inputs = sample_mc_inputs(
            df=df,
            base_year=base_year,
            explicit_horizon=explicit_horizon,
            rng=rng,
            widths_pp=widths_pp,
            assumption_shifts_pp=assumption_shifts_pp,
        )
        result_i = build_roll_forward_path(
            df=df,
            base_year=base_year,
            explicit_horizon=explicit_horizon,
            assumption_shifts_pp=assumption_shifts_pp,
            sampled_inputs=sampled_inputs,
        )
        samples[i] = result_i["fair_value_per_share"]

    mode_path = build_roll_forward_path(
        df=df,
        base_year=base_year,
        explicit_horizon=explicit_horizon,
        assumption_shifts_pp=assumption_shifts_pp,
        sampled_inputs=None,
    )

    return {
        "samples": samples,
        "mean": float(np.mean(samples)),
        "median": float(np.median(samples)),
        "std": float(np.std(samples)),
        "p05": float(np.percentile(samples, 5)),
        "p10": float(np.percentile(samples, 10)),
        "p25": float(np.percentile(samples, 25)),
        "p50": float(np.percentile(samples, 50)),
        "p75": float(np.percentile(samples, 75)),
        "p90": float(np.percentile(samples, 90)),
        "p95": float(np.percentile(samples, 95)),
        "mode_path": mode_path,
    }


# =========================================================
# Chart helper for time-series fan chart
# =========================================================
def run_mc_matrix(
    g: float,
    m: float,
    w: float,
    tg: float,
    n: int,
    seed: int,
    price_anchor: float,
    start_year: int = 2025,
    end_year: int = 2030,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthetic chart helper.
    Produces a smooth valuation-path matrix anchored on the DCF median.

    Inputs g/m/w/tg are decimals (e.g. 0.0587).
    """
    years = np.arange(int(start_year), int(end_year) + 1)
    horizon = len(years)
    rng = np.random.default_rng(seed)

    # Central drift: growth & terminal growth help, WACC hurts, margin helps modestly.
    central_drift = 0.55 * g + 0.25 * m + 0.20 * tg - 0.60 * w
    central_drift = float(np.clip(central_drift, -0.20, 0.20))
    vol = max(0.015, abs(w) * 0.10)

    shocks = rng.normal(loc=central_drift, scale=vol, size=(n, horizon))
    shocks[:, 0] = rng.normal(loc=0.0, scale=vol * 0.35, size=n)

    matrix = np.empty((n, horizon), dtype=float)
    matrix[:, 0] = np.maximum(0.01, price_anchor * (1.0 + shocks[:, 0]))

    for j in range(1, horizon):
        matrix[:, j] = np.maximum(0.01, matrix[:, j - 1] * (1.0 + shocks[:, j]))

    return years, matrix


# =========================================================
# Pretty printers
# =========================================================
def print_dcf_result(result: Dict[str, Any]) -> None:
    print("=" * 90)
    print(f"DCF Roll-Forward | Base Year: {result['base_year']}")
    print("=" * 90)
    print(f"Explicit Years      : {result['explicit_years']}")
    print(f"Terminal Year       : {result['terminal_year']}")
    print(f"Terminal Next FCF   : {result['terminal_next_year_fcf']:,.0f}")
    print(f"WACC                : {result['wacc']:.4%}")
    print(f"Terminal Growth     : {result['terminal_g']:.4%}")
    print(f"PV Explicit FCFF    : {result['pv_explicit_fcff']:,.0f}")
    print(f"PV Terminal Value   : {result['pv_terminal']:,.0f}")
    print(f"Enterprise Value    : {result['enterprise_value']:,.0f}")
    print(f"Equity Value        : {result['equity_value']:,.0f}")
    print(f"Fair Value / Share  : {result['fair_value_per_share']:.2f}")
    print()

    cols = ["year", "period", "revenue", "growth", "margin", "fcff", "pv_fcff", "source"]
    print(result["schedule"][cols].to_string(index=False))
    print()


def print_mc_summary(mc_result: Dict[str, Any]) -> None:
    print("=" * 90)
    print("Monte Carlo DCF Summary")
    print("=" * 90)
    print(f"Mean   : {mc_result['mean']:.2f}")
    print(f"Median : {mc_result['median']:.2f}")
    print(f"P05    : {mc_result['p05']:.2f}")
    print(f"P10    : {mc_result['p10']:.2f}")
    print(f"P25    : {mc_result['p25']:.2f}")
    print(f"P50    : {mc_result['p50']:.2f}")
    print(f"P75    : {mc_result['p75']:.2f}")
    print(f"P90    : {mc_result['p90']:.2f}")
    print(f"P95    : {mc_result['p95']:.2f}")
    print(f"STD    : {mc_result['std']:.2f}")
    print()


# =========================================================
# Example run
# =========================================================
if __name__ == "__main__":
    df = load_financial_json(resolve_dcf_json_path("AAPL", Path("/mnt/data/data/dcf")))

    det_2025 = build_roll_forward_path(
        df=df,
        base_year=2025,
        explicit_horizon=5,
        assumption_shifts_pp={"growth": 0.0, "margin": 0.0, "wacc": 0.0, "terminal": 0.0},
    )
    print_dcf_result(det_2025)

    mc_2025 = run_monte_carlo_dcf(
        df=df,
        base_year=2025,
        explicit_horizon=5,
        n_sims=10000,
        seed=42,
        widths_pp=DEFAULT_WIDTHS_PP,
        assumption_shifts_pp={"growth": 0.0, "margin": 0.0, "wacc": 0.0, "terminal": 0.0},
    )
    print_mc_summary(mc_2025)
