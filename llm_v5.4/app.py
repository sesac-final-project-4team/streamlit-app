import json
import os
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from langchain_core.runnables import RunnableLambda

import dcf_engine as engine


# ═══════════════════════════════════════════════════════════════
# PAGE CONFIG & CSS
# ═══════════════════════════════════════════════════════════════
st.set_page_config(page_title="Valuation Copilot v5.3", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
    .kpi-card {
        background-color: #151B23;
        border: 1px solid #30363D;
        border-radius: 8px;
        padding: 15px;
        min-height: 140px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #8B949E;
        margin-bottom: 8px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #E6EDF3;
        margin-bottom: 10px;
    }
    .kpi-subtitle {
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 12px;
        background-color: rgba(139, 148, 158, 0.15);
        color: #8B949E;
        display: inline-block;
        width: fit-content;
    }
    .kpi-subtitle-positive {
        background-color: rgba(0, 255, 157, 0.15);
        color: #00FF9D;
    }
    .kpi-subtitle-negative {
        background-color: rgba(255, 75, 75, 0.15);
        color: #FF4B4B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(label, value, subtitle, status=None):
    status_class = ""
    if status == "positive":
        status_class = "kpi-subtitle-positive"
    elif status == "negative":
        status_class = "kpi-subtitle-negative"

    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-subtitle {status_class}">{subtitle}</div>
    </div>
    """


# ═══════════════════════════════════════════════════════════════
# DATA LOADING HELPERS
# ═══════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).parent
DATA_DIR_DCF = engine.resolve_data_dir(BASE_DIR / "data" / "dcf", "dcf")
DATA_DIR_PRICE = engine.resolve_data_dir(BASE_DIR / "data" / "stock_price", "price")

TICKERS = engine.get_available_tickers(DATA_DIR_DCF)
if not TICKERS:
    TICKERS = ["AAPL"]


def _make_history(ticker: str) -> pd.DataFrame:
    file_path = engine.resolve_dcf_json_path(ticker, DATA_DIR_DCF)
    if not file_path.exists():
        return pd.DataFrame()

    df = engine.load_financial_data(file_path)
    if df.empty:
        return df

    mapping = {
        "revenuePercentage": "rev_growth_actual",
        "ebitPercentage": "op_margin_actual",
        "wacc": "wacc_actual",
        "longTermGrowthRate": "terminal_g_actual",
        "price": "price_actual",
    }
    df = df.rename(columns=mapping).copy()
    df["year"] = df["year"].astype(int)

    for col in ["rev_growth_actual", "op_margin_actual", "wacc_actual", "terminal_g_actual"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
            df[f"{col.replace('_actual', '')}_est_low"] = df[col] - 0.02
            df[f"{col.replace('_actual', '')}_est_mid"] = df[col]
            df[f"{col.replace('_actual', '')}_est_high"] = df[col] + 0.03

    return df.sort_values("year").reset_index(drop=True)


def _make_price_history(ticker: str) -> pd.DataFrame:
    try:
        return engine.load_price_history(ticker, DATA_DIR_PRICE)
    except Exception as e:
        st.error(f"Error loading price history: {e}")
        return pd.DataFrame(columns=["Date", "Close"])


# ═══════════════════════════════════════════════════════════════
# CHART HELPERS
# ═══════════════════════════════════════════════════════════════
def mini_band(sl_lo, sl_hi, rec_lo, rec_hi, val, key):
    fig = go.Figure()
    fig.add_shape(
        type="rect",
        x0=sl_lo,
        x1=sl_hi,
        y0=0.3,
        y1=0.7,
        fillcolor="rgba(255,255,255,0.08)",
        line=dict(width=0),
    )
    fig.add_shape(
        type="rect",
        x0=rec_lo,
        x1=rec_hi,
        y0=0.2,
        y1=0.8,
        fillcolor="rgba(255,80,100,0.35)",
        line=dict(color="rgba(255,80,100,0.6)", width=1),
    )
    fig.add_trace(
        go.Scatter(
            x=[val],
            y=[0.5],
            mode="markers",
            marker=dict(size=10, color="#00FF9D", symbol="diamond"),
            hovertemplate=f"{val:.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        height=40,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(range=[sl_lo, sl_hi], showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, key=f"band_{key}", config={"displayModeBar": False})


def get_bands(mat: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "p10": np.percentile(mat, 10, axis=0),
        "p25": np.percentile(mat, 25, axis=0),
        "p50": np.percentile(mat, 50, axis=0),
        "p75": np.percentile(mat, 75, axis=0),
        "p90": np.percentile(mat, 90, axis=0),
    }


# ═══════════════════════════════════════════════════════════════
# MOCK CHAINS (kept for chat UI)
# ═══════════════════════════════════════════════════════════════
def _router_fn(inputs: dict) -> dict:
    mode = inputs.get("mode", "Auto")
    question = inputs.get("question", "").lower()
    has_text = inputs.get("has_uploaded_text", False)

    if mode != "Auto":
        route_map = {"Estimate Explain": "estimate", "DCF Explain": "dcf", "Filing/News Classifier": "classifier"}
        return {"route": route_map.get(mode, "estimate"), "reason": "User selected mode directly."}

    est_kw = ["왜 추정", "근거", "왜 8", "왜 9", "왜 wacc", "왜 이렇게", "추천 밴드", "recommended", "confidence", "how estimated", "why this", "estimate", "assumption"]
    dcf_kw = ["그래프", "밴드", "median", "p05", "p95", "spread", "margin of safety", "valuation", "chart", "distribution", "monte carlo", "implied", "uncertainty", "gauge"]
    cls_kw = ["공시", "뉴스", "기사", "분류", "상승", "하락", "중립", "classify", "filing", "news", "article", "document", "붙여넣", "4변수", "signal"]

    est_score = sum(1 for k in est_kw if k in question)
    dcf_score = sum(1 for k in dcf_kw if k in question)
    cls_score = sum(1 for k in cls_kw if k in question)
    if has_text:
        cls_score += 3

    scores = {"estimate": est_score, "dcf": dcf_score, "classifier": cls_score}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        best = "dcf"

    reasons = {
        "estimate": "질문이 추정치 설명을 요청함",
        "dcf": "질문이 현재 valuation/그래프 해석을 요청함",
        "classifier": "질문이 문서/뉴스 기반 변수 분류를 요청함",
    }
    return {"route": best, "reason": reasons[best]}


router_chain = RunnableLambda(_router_fn)


def _estimate_engine_fn(inputs: dict) -> dict:
    q = inputs.get("question", "")
    state = inputs.get("estimate_state", {})
    evidence = inputs.get("estimate_evidence", [])
    focus = inputs.get("focus_assumption", "Revenue Growth")
    var_name = focus
    for v in ["WACC", "Terminal Growth", "Operating Margin", "Revenue Growth"]:
        if v.lower() in q.lower():
            var_name = v
            break

    val = state.get(var_name, {})
    current = val.get("current", 0.085)
    band = val.get("band", (0.07, 0.10))
    conf = val.get("confidence", "Medium")
    ev_text = "\n".join([f"  - {e}" for e in evidence[:3]]) if evidence else "  - 로드된 JSON 데이터 기반"

    answer = textwrap.dedent(
        f"""\
### {var_name} 추정치 설명

**결론:** 현재 {var_name}은 {current:.1%}로 설정되어 있으며, 추천 밴드 {band[0]:.1%}–{band[1]:.1%} 내에 위치합니다.

**핵심 근거:**
1. **선택된 연도 데이터 기준:** 현재 슬라이더 기준값은 선택한 시나리오 연도의 JSON 값입니다.
2. **PERT 분포:** 최소/최대 폭은 고정, 사용자가 중앙값만 이동시킵니다.
3. **Monte Carlo 반영:** 분포의 중앙 이동이 전체 공정가치 분포에 반영됩니다.

**근거 문단:**
{ev_text}

**신뢰도:** {conf}

**한계/주의점:**
- 투자판단용 확정값이 아니라 분포 기반 시뮬레이션입니다.
- WACC와 Terminal Growth의 작은 변화도 가치에 큰 영향을 줄 수 있습니다."""
    )
    return {"answer": answer}


estimate_chain = RunnableLambda(_estimate_engine_fn)


def _dcf_engine_fn(inputs: dict) -> dict:
    s = inputs.get("dcf_state", {})
    ticker = s.get("ticker", "AAPL")
    mkt = s.get("current_price", 178.0)
    med = s.get("median", 178.0)
    p05 = s.get("p05", 140.0)
    p95 = s.get("p95", 220.0)
    spread = s.get("spread", 80.0)
    mos = s.get("mos", 0.0)
    g = s.get("g", 0.085)
    m = s.get("m", 0.22)
    w = s.get("w", 0.085)
    t = s.get("t", 0.025)

    val_call = "저평가" if mos > 5 else ("고평가" if mos < -5 else "적정 가치")
    answer = textwrap.dedent(
        f"""\
### Monte Carlo DCF 시뮬레이션 해석

**현재 상태:** {ticker}은 시뮬레이션 기준 **{val_call}** 상태입니다.

| 항목 | 값 |
|---|---|
| 현재 주가 | ${mkt:.2f} |
| 내재가치 (Median) | ${med:.2f} |
| P05 (하한) | ${p05:.2f} |
| P95 (상한) | ${p95:.2f} |
| Uncertainty Spread | ${spread:.2f} |
| Margin of Safety | {mos:.1f}% |

**가정값:** Growth {g:.2%} · Margin {m:.2%} · WACC {w:.2%} · Terminal {t:.2%}

**해석 포인트:**
- 중앙값은 가장 대표적인 공정가치입니다.
- P05~P95 구간이 넓을수록 불확실성이 큽니다.
- 현재 주가가 중앙값보다 높으면 보수적으로는 고평가로 볼 수 있습니다.

⚠️ *이 결과는 JSON 기반 Monte Carlo DCF 데모입니다.*"""
    )
    return {"answer": answer}


dcf_chain = RunnableLambda(_dcf_engine_fn)


def _classifier_engine_fn(inputs: dict) -> dict:
    texts = inputs.get("texts", [])
    if not texts:
        return {"answer": None, "structured": None}

    var_rules = {
        "Revenue Growth": {
            "up": ["growth", "demand", "backlog", "guidance raise", "revenue increase", "8% to 10%", "expansion", "yoy"],
            "down": ["decline", "slowdown", "headwind", "saturation", "reduce"],
        },
        "Operating Margin": {
            "up": ["margin expansion", "efficiency", "services margin", "improved", "leverage"],
            "down": ["margin pressure", "cost increase", "dip", "restructuring", "input costs", "r&d costs increased"],
        },
        "WACC": {
            "up": ["rate hike", "risk premium", "refinancing", "elevated", "restrictive", "interest rate"],
            "down": ["rate cut", "low cost of debt", "credit upgrade", "strong credit"],
        },
        "Terminal Growth": {
            "up": ["tam expansion", "structural growth", "penetration", "durable"],
            "down": ["saturation", "regulatory", "maturity"],
        },
    }

    full_text = " ".join(texts).lower()
    results = {}
    for var, rules in var_rules.items():
        up = sum(1 for k in rules["up"] if k.lower() in full_text)
        dn = sum(1 for k in rules["down"] if k.lower() in full_text)
        direction = "Up" if up > dn else ("Down" if dn > up else "Neutral")

        reason = "No clear signal"
        evidence = []
        for t in texts:
            for sent in t.split(". "):
                sl = sent.lower()
                if any(k.lower() in sl for k in rules["up"] + rules["down"]):
                    evidence.append(sent.strip()[:150])
                    if reason == "No clear signal":
                        reason = sent.strip()[:50]
        results[var] = {"direction": direction, "reason": reason, "evidence": evidence[:3]}

    return {"answer": None, "structured": results}


classifier_chain = RunnableLambda(_classifier_engine_fn)


def format_response(route: str, reason: str, raw_answer, mode: str) -> str:
    engine_names = {"estimate": "Estimate Explain", "dcf": "DCF Explain", "classifier": "Filing/News Classifier"}
    engine_label = engine_names.get(route, route)
    header = f"**🔧 Engine: {engine_label}**"
    if mode == "Auto":
        header += f"\nRouting Reason: _{reason}_"
    if raw_answer:
        return f"{header}\n\n---\n\n{raw_answer}"
    return header


# ═══════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ═══════════════════════════════════════════════════════════════
defaults = {
    "messages": [],
    "focus_assumption": "Revenue Growth",
    "run_id": 0,
    "last_route": None,
    "last_route_reason": None,
    "last_engine": None,
    "chat_mode": "Auto",
    "classifier_cards": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🎛️ Valuation Control")
    ticker = st.selectbox("Ticker", TICKERS)

    hist = _make_history(ticker)
    if hist.empty:
        st.error(f"No data found for {ticker}")
        st.stop()

    raw_data = engine.load_dcf_json(ticker, DATA_DIR_DCF)
    norm_data = engine.normalize_dcf_inputs(raw_data)
    all_years = sorted(hist["year"].astype(int).unique().tolist())
    if len(all_years) < 2:
        st.error("At least two years of DCF data are required.")
        st.stop()

    year_range = st.select_slider("Period", all_years, value=(all_years[0], all_years[-1]))

    baseline_options = all_years[:-1]
    baseline_default = baseline_options.index(2025) if 2025 in baseline_options else max(0, len(baseline_options) - 2)
    baseline_year = st.selectbox(
        "Baseline Year (Actuals)",
        baseline_options,
        index=baseline_default,
        help="Base year used for explicit forecast roll-forward.",
    )

    scenario_options = [y for y in all_years if y >= baseline_year + 1]
    if not scenario_options:
        scenario_options = [all_years[-1]]
    scenario_default = scenario_options.index(2026) if 2026 in scenario_options else 0
    scenario_year = st.selectbox(
        "Scenario Year (Projections)",
        scenario_options,
        index=scenario_default,
        help="First forecast year used as the central assumption row.",
    )
    scenario = st.radio("Scenario", ["Bear", "Base", "Bull"], horizontal=True, index=1)

    price_hist = _make_price_history(ticker)
    mkt_price = price_hist["Close"].iloc[-1] if not price_hist.empty else (engine.load_current_price(ticker, DATA_DIR_PRICE) or 150.0)

    scen_row = norm_data[norm_data["year"] == scenario_year].iloc[0]
    base_vals = {
        "g": float(scen_row["rev_growth"]),
        "m": float(scen_row["op_margin"]),
        "w": float(scen_row["wacc"]),
        "t": float(scen_row["terminal_g"]),
    }

    g_range = (base_vals["g"] - engine.RANGE_WIDTHS["growth"], base_vals["g"] + engine.RANGE_WIDTHS["growth"])
    m_range = (base_vals["m"] - engine.RANGE_WIDTHS["margin"], base_vals["m"] + engine.RANGE_WIDTHS["margin"])
    w_range = (base_vals["w"] - engine.RANGE_WIDTHS["wacc"], base_vals["w"] + engine.RANGE_WIDTHS["wacc"])
    t_range = (base_vals["t"] - engine.RANGE_WIDTHS["terminal"], base_vals["t"] + engine.RANGE_WIDTHS["terminal"])

    st.divider()

    def assumption_slider(label, val_range, base_val, step, key):
        lo, hi = val_range
        c1, c2 = st.columns([4, 1])
        val = c1.slider(label, float(lo), float(hi), float(base_val), step, key=f"sl_{key}", format="%.2f%%")
        if c2.button("🔍", key=f"ev_{key}", help="Show evidence"):
            st.session_state["focus_assumption"] = label
        st.caption(f"Range: {lo:.2f}% ~ {hi:.2f}% | base: {base_val:.2f}% | step: {step}")
        mini_band(lo / 100, hi / 100, lo / 100, hi / 100, val / 100, key)
        return val

    g_val = assumption_slider("Revenue Growth", g_range, base_vals["g"], engine.STEPS["growth"], "g")
    m_val = assumption_slider("Operating Margin", m_range, base_vals["m"], engine.STEPS["margin"], "m")
    w_val = assumption_slider("WACC", w_range, base_vals["w"], engine.STEPS["wacc"], "w")
    t_val = assumption_slider("Terminal Growth", t_range, base_vals["t"], engine.STEPS["terminal"], "t")
    n_sim = st.select_slider("Simulations N", [2000, 5000, 10000], value=10000)
    req_return = st.slider("Required Return (%)", 0.0, 15.0, 8.0, 0.5) / 100.0

    if st.button("🚀 Recompute", use_container_width=True, type="primary"):
        st.session_state["run_id"] += 1


# ═══════════════════════════════════════════════════════════════
# COMPUTE MC
# ═══════════════════════════════════════════════════════════════
user_seed = hash(f"{ticker}{g_val}{m_val}{w_val}{t_val}{st.session_state['run_id']}") % 10**8
baseline_seed = hash(f"{ticker}_baseline_{baseline_year}") % 10**8

scenario_anchor = norm_data[norm_data["year"] == scenario_year].iloc[0]
user_inputs = {"g": g_val, "m": m_val, "w": w_val, "t": t_val}
user_shifts = engine.get_assumption_shift_map(scenario_anchor, user_inputs)

user_base_year = scenario_year - 1
user_horizon = engine.get_explicit_horizon(raw_data, user_base_year)
mc_results = engine.run_monte_carlo_dcf(
    df=raw_data,
    base_year=user_base_year,
    explicit_horizon=user_horizon,
    n_sims=n_sim,
    seed=user_seed,
    widths_pp=engine.RANGE_WIDTHS,
    assumption_shifts_pp=user_shifts,
)

years_mc, matrix_user = engine.run_mc_matrix(
    g_val / 100,
    m_val / 100,
    w_val / 100,
    t_val / 100,
    n_sim,
    user_seed,
    mc_results["median"],
    start_year=user_base_year + 1,
    end_year=int(raw_data["year"].max()),
)

baseline_base_year = baseline_year
baseline_horizon = engine.get_explicit_horizon(raw_data, baseline_base_year)
baseline_results = engine.run_monte_carlo_dcf(
    df=raw_data,
    base_year=baseline_base_year,
    explicit_horizon=baseline_horizon,
    n_sims=n_sim,
    seed=baseline_seed,
    widths_pp=engine.RANGE_WIDTHS,
    assumption_shifts_pp={"growth": 0.0, "margin": 0.0, "wacc": 0.0, "terminal": 0.0},
)

baseline_projection_year = min(baseline_year + 1, int(norm_data["year"].max()))
baseline_anchor = norm_data[norm_data["year"] == baseline_projection_year].iloc[0]
_, matrix_base = engine.run_mc_matrix(
    float(baseline_anchor["rev_growth"]) / 100,
    float(baseline_anchor["op_margin"]) / 100,
    float(baseline_anchor["wacc"]) / 100,
    float(baseline_anchor["terminal_g"]) / 100,
    n_sim,
    baseline_seed,
    baseline_results["median"],
    start_year=baseline_base_year + 1,
    end_year=int(raw_data["year"].max()),
)

b_user = get_bands(matrix_user)
b_base = get_bands(matrix_base)

med_user = mc_results["median"]
med_base = baseline_results["median"]
p05_user = mc_results["p05"]
p10_user = mc_results["p10"]
p25_user = mc_results["p25"]
p75_user = mc_results["p75"]
p90_user = mc_results["p90"]
p95_user = mc_results["p95"]
mos_pct = (med_user - mkt_price) / mkt_price * 100.0
prob_under = float(np.mean(mc_results["samples"] > mkt_price) * 100.0)
price_path = mkt_price * (1 + req_return) ** (years_mc - years_mc[0])

estimate_state = {
    "Revenue Growth": {"current": g_val / 100, "band": (g_range[0] / 100, g_range[1] / 100), "confidence": "High"},
    "Operating Margin": {"current": m_val / 100, "band": (m_range[0] / 100, m_range[1] / 100), "confidence": "High"},
    "WACC": {"current": w_val / 100, "band": (w_range[0] / 100, w_range[1] / 100), "confidence": "High"},
    "Terminal Growth": {"current": t_val / 100, "band": (t_range[0] / 100, t_range[1] / 100), "confidence": "High"},
}

dcf_state = {
    "ticker": ticker,
    "current_price": float(mkt_price),
    "median": med_user,
    "p05": p05_user,
    "p95": p95_user,
    "spread": p90_user - p10_user,
    "mos": mos_pct,
    "g": g_val / 100,
    "m": m_val / 100,
    "w": w_val / 100,
    "t": t_val / 100,
}


# ═══════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════
tabs = st.tabs(["Dashboard", "Stock Price", "Sensitivity", "Forecast Timeline", "Copilot Chat"])

with tabs[0]:
    st.caption(f"Monte Carlo DCF | {n_sim:,} sims | User scenario ({scenario_year}) vs baseline ({baseline_year})")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.markdown(render_kpi_card("Market Price", f"${mkt_price:.2f}", "Live"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card("Fair Value", f"${med_user:.2f}", "P50"), unsafe_allow_html=True)
    with k3:
        mos_status = "positive" if mos_pct > 0 else "negative"
        st.markdown(render_kpi_card("Margin of Safety", f"{mos_pct:+.1f}%", "vs Market", status=mos_status), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("Prob. Undervalued", f"{prob_under:.1f}%", f"{n_sim:,} sims"), unsafe_allow_html=True)
    with k5:
        st.markdown(render_kpi_card("Uncertainty Spread", f"${p90_user - p10_user:.2f}", "P90 - P10"), unsafe_allow_html=True)
    with k6:
        vs_base_val = med_user - med_base
        vs_base_pct = (med_user - med_base) / med_base * 100.0 if med_base else 0.0
        vs_base_status = "positive" if vs_base_val > 0 else "negative"
        sign = "+" if vs_base_val > 0 else ("-" if vs_base_val < 0 else "")
        st.markdown(render_kpi_card("vs Baseline", f"{sign}${abs(vs_base_val):.2f}", f"{vs_base_pct:+.1f}%", status=vs_base_status), unsafe_allow_html=True)

    st.divider()

    h1, h2 = st.columns([1, 1])
    with h1:
        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=baseline_results["samples"],
                nbinsx=100,
                name=f"{baseline_year} Baseline",
                marker=dict(color="rgba(180,180,180,0.4)", line=dict(color="#888888", width=0.5)),
                opacity=0.6,
            )
        )
        fig.add_trace(
            go.Histogram(
                x=mc_results["samples"],
                nbinsx=100,
                name="Your Assumption",
                marker=dict(color="rgba(0,255,157,0.35)", line=dict(color="#00FFAA", width=1)),
                opacity=0.65,
            )
        )
        fig.add_vline(x=med_base, line_width=2, line_dash="dot", line_color="rgba(255,255,255,0.5)", annotation_text=f"Base ${med_base:.0f}", annotation_position="top left")
        fig.add_vline(x=med_user, line_width=3, line_color="#00FF9D", annotation_text=f"You ${med_user:.0f}", annotation_position="top right")
        fig.add_vrect(x0=p10_user, x1=p90_user, fillcolor="rgba(0,255,157,0.03)", line_width=0)
        fig.add_vline(x=mkt_price, line_dash="dash", line_color="#FF4B4B", line_width=2, annotation_text=f"Market ${mkt_price:.0f}", annotation_position="bottom right")

        x_min = min(med_base, med_user, mkt_price) * 0.7
        x_max = max(med_base, med_user, mkt_price) * 1.3
        fig.update_layout(
            title=f"Price Distribution: baseline {baseline_year} vs scenario {scenario_year}",
            height=440,
            margin=dict(l=0, r=0, t=40, b=20),
            template="plotly_dark",
            barmode="overlay",
            xaxis_title="Implied Price ($)",
            yaxis_title="Frequency",
            xaxis=dict(range=[x_min, x_max]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

    with h2:
        fig_fan = go.Figure()
        fig_fan.add_trace(go.Scatter(x=years_mc, y=b_user["p90"], mode="lines", line=dict(width=0), showlegend=False))
        fig_fan.add_trace(go.Scatter(x=years_mc, y=b_user["p10"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0, 255, 157, 0.1)", name="P10-P90"))
        fig_fan.add_trace(go.Scatter(x=years_mc, y=b_user["p75"], mode="lines", line=dict(width=0), showlegend=False))
        fig_fan.add_trace(go.Scatter(x=years_mc, y=b_user["p25"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0, 255, 157, 0.2)", name="P25-P75"))
        fig_fan.add_trace(go.Scatter(x=years_mc, y=b_user["p50"], mode="lines+markers", line=dict(color="#00FF9D", width=3), name="P50 (Fair Value)"))
        fig_fan.add_trace(go.Scatter(x=years_mc, y=[mkt_price] * len(years_mc), mode="lines", line=dict(color="#FF4B4B", dash="dash"), name="Market Anchor"))
        fig_fan.add_trace(go.Scatter(x=years_mc, y=price_path, mode="lines", line=dict(color="#FFD700", dash="dot"), name=f"Required Target ({req_return:.1%})"))
        fig_fan.update_layout(title="Valuation Fan Chart", height=440, template="plotly_dark", margin=dict(l=0, r=0, t=40, b=0), yaxis_title="Price ($)", legend=dict(orientation="h", y=1.12, xanchor="right", x=1))
        st.plotly_chart(fig_fan, use_container_width=True)

    st.divider()
    ca, cb = st.columns([1, 2])
    with ca:
        st.info("💡 **Real Data Driven**\n\nThe Monte Carlo core uses the loaded 2021-2030 JSON inputs.")
    with cb:
        st.write("Central values come from the selected scenario year, while the app applies fixed PERT widths around that center for Monte Carlo simulation.")

with tabs[1]:
    st.subheader(f"📈 {ticker} Stock Price vs Valuation Bands")
    df_price = _make_price_history(ticker)
    if df_price.empty:
        st.warning("No price history data available.")
    else:
        pc1, pc2 = st.columns([4, 1])
        with pc1:
            fig_stock = go.Figure()
            fig_stock.add_hrect(y0=p10_user, y1=p90_user, fillcolor="rgba(0, 255, 157, 0.05)", line_width=0, annotation_text="P10-P90", annotation_position="top left")
            fig_stock.add_hrect(y0=p25_user, y1=p75_user, fillcolor="rgba(0, 255, 157, 0.12)", line_width=0, annotation_text="P25-P75", annotation_position="top left")
            fig_stock.add_hline(y=med_user, line=dict(color="#00FF9D", dash="dash", width=2), annotation_text=f"Fair Value ${med_user:.1f}", annotation_position="bottom left")
            fig_stock.add_trace(go.Scatter(x=df_price["Date"], y=df_price["Close"], mode="lines", line=dict(color="#E6EDF3", width=2), name="Close Price"))
            latest_date = df_price["Date"].iloc[-1]
            latest_price = float(df_price["Close"].iloc[-1])
            fig_stock.add_trace(go.Scatter(x=[latest_date], y=[latest_price], mode="markers+text", marker=dict(size=10, color="#FF4B4B", symbol="diamond"), text=[f"${latest_price:.1f}"], textposition="top right", showlegend=False))
            fig_stock.update_layout(height=580, margin=dict(l=0, r=0, t=40, b=0), template="plotly_dark", xaxis_title="Date", yaxis_title="Price ($)", hovermode="x unified", yaxis=dict(range=[min(df_price["Close"].min(), p10_user) * 0.9, max(df_price["Close"].max(), p90_user) * 1.1]))
            st.plotly_chart(fig_stock, use_container_width=True, key="stock_price_chart")

        with pc2:
            st.markdown(render_kpi_card("Current Price", f"${latest_price:.1f}", "Latest Close"), unsafe_allow_html=True)
            st.markdown(render_kpi_card("Fair Value (P50)", f"${med_user:.1f}", "Monte Carlo Median"), unsafe_allow_html=True)
            st.markdown(render_kpi_card("Valuation Zone", f"${p25_user:.0f} – ${p75_user:.0f}", "P25 – P75 Band"), unsafe_allow_html=True)
            gap = (med_user - latest_price) / latest_price * 100.0
            gap_status = "positive" if gap > 0 else "negative"
            st.markdown(render_kpi_card("Gap vs Fair Value", f"{gap:+.1f}%", f"${med_user - latest_price:+.1f} vs P50", status=gap_status), unsafe_allow_html=True)
            signal = "Underpriced" if latest_price < p25_user else ("Overpriced" if latest_price > p75_user else "Fairly Priced")
            interp = "Price is below the central band." if latest_price < p25_user else ("Price is within the fair value range." if latest_price <= p75_user else "Price is above the central band.")
            st.markdown(render_kpi_card("Market Signal", signal, interp), unsafe_allow_html=True)

with tabs[2]:
    st.subheader("🌡️ Sensitivity Analysis")
    wg = np.linspace(w_val - engine.RANGE_WIDTHS["wacc"], w_val + engine.RANGE_WIDTHS["wacc"], 9)
    tg_grid = np.linspace(t_val - engine.RANGE_WIDTHS["terminal"], t_val + engine.RANGE_WIDTHS["terminal"], 9)
    z = [[round(med_user * (1 + (ti - t_val) * 0.08 - (wi - w_val) * 0.12), 1) for ti in tg_grid] for wi in wg]
    fig_s = go.Figure(go.Heatmap(z=z, x=[f"{v:.2f}%" for v in tg_grid], y=[f"{v:.2f}%" for v in wg], colorscale="Viridis", texttemplate="%{z:.1f}"))
    fig_s.update_layout(xaxis_title="Terminal Growth", yaxis_title="WACC", height=450, template="plotly_dark")
    st.plotly_chart(fig_s, use_container_width=True)

with tabs[3]:
    st.subheader("Forecast Timeline — All Variables")
    h_filt = hist[(hist["year"] >= year_range[0]) & (hist["year"] <= year_range[1])]
    tc1, tc2 = st.columns(2)

    all_vars = [
        ("Revenue Growth", "rev_growth_actual", "rev_growth_est_low", "rev_growth_est_mid", "rev_growth_est_high", g_val),
        ("Operating Margin", "op_margin_actual", "op_margin_est_low", "op_margin_est_mid", "op_margin_est_high", m_val),
        ("WACC", "wacc_actual", "wacc_est_low", "wacc_est_mid", "wacc_est_high", w_val),
        ("Terminal Growth", "terminal_g_actual", "terminal_g_est_low", "terminal_g_est_mid", "terminal_g_est_high", t_val),
    ]

    for idx, (vn, ac, lo, mi, hi, sv) in enumerate(all_vars):
        col = tc1 if idx % 2 == 0 else tc2
        with col:
            hp = h_filt[h_filt[ac].notna()]
            ft = go.Figure()
            if len(hp):
                ft.add_trace(go.Bar(x=hp["year"], y=hp[ac], name="Loaded", marker_color="#00FF9D", opacity=0.8))
            ft.add_hline(y=sv / 100, line_dash="dot", line_color="#FF4B4B", annotation_text=f"Current: {sv / 100:.1%}")
            ft.update_layout(title=vn, height=280, template="plotly_dark", margin=dict(l=0, r=0, t=40, b=0), showlegend=False, yaxis_tickformat=".1%")
            st.plotly_chart(ft, use_container_width=True)

with tabs[4]:
    st.subheader("💬 Valuation Copilot Chat")

    st.radio("Engine Mode", ["Auto", "Estimate Explain", "DCF Explain", "Filing/News Classifier"], horizontal=True, key="chat_mode_radio")

    qc1, qc2, qc3 = st.columns(3)
    quick_q = None
    if qc1.button("🔍 왜 이렇게 추정됐나요?", use_container_width=True):
        quick_q = "현재 추정치가 왜 이렇게 설정되었는지 설명해주세요."
    if qc2.button("📊 현재 DCF 그래프 설명해줘", use_container_width=True):
        quick_q = "현재 Monte Carlo DCF 그래프가 무엇을 의미하는지 설명해주세요."
    if qc3.button("📰 공시/뉴스 4변수 분류해줘", use_container_width=True):
        quick_q = "제공된 문서를 바탕으로 4개 변수의 방향성을 분류해주세요."

    with st.expander("📎 Document Input (for Classifier)", expanded=False):
        st.text_area("Paste disclosure / news / memo:", height=100, placeholder="e.g. CEO confirms growth guidance of 8-10%. R&D expense increase pressuring margins.", key="paste_area")

    if st.session_state.get("classifier_cards"):
        cc = st.session_state["classifier_cards"]
        card = st.container(border=True)
        card.subheader("Assumption Impact Breakdown")
        cols = card.columns(4)
        icons = {"Up": "⬆", "Down": "⬇", "Neutral": ""}
        short_names = {"Revenue Growth": "Growth", "Operating Margin": "Margin", "WACC": "WACC", "Terminal Growth": "Terminal"}
        for i, (var, info) in enumerate(cc.items()):
            d = info["direction"]
            icon = icons.get(d, "")
            cols[i].metric(short_names[var], f"{d} {icon}", info["reason"][:35])

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    def process_question(question: str):
        mode = st.session_state.get("chat_mode_radio", "Auto")
        doc_texts = []
        if st.session_state.get("paste_area", "").strip():
            doc_texts.append(st.session_state["paste_area"].strip())

        route_result = router_chain.invoke({"mode": mode, "question": question, "has_uploaded_text": bool(doc_texts)})
        route = route_result["route"]
        reason = route_result["reason"]

        if route == "estimate":
            focus = st.session_state.get("focus_assumption", "Revenue Growth")
            raw = estimate_chain.invoke({"question": question, "estimate_state": estimate_state, "estimate_evidence": [], "focus_assumption": focus})
            answer = format_response(route, reason, raw["answer"], mode)
            st.session_state["classifier_cards"] = None
        elif route == "dcf":
            raw = dcf_chain.invoke({"question": question, "dcf_state": dcf_state})
            answer = format_response(route, reason, raw["answer"], mode)
            st.session_state["classifier_cards"] = None
        else:
            raw = classifier_chain.invoke({"question": question, "texts": doc_texts})
            if raw.get("structured"):
                st.session_state["classifier_cards"] = raw["structured"]
                lines = []
                for var, info in raw["structured"].items():
                    lines.append(f"**{var}: {info['direction']}**")
                    for e in info.get("evidence", []):
                        lines.append(f"> {e}…")
                    lines.append("")
                lines.append("⚠️ *규칙 기반 분류 결과입니다.*")
                answer = format_response(route, reason, "\n".join(lines), mode)
            else:
                answer = format_response(route, reason, "분류할 문서가 없습니다. 텍스트를 붙여넣어 주세요.", mode)

        st.session_state["last_route"] = route
        st.session_state["last_route_reason"] = reason
        st.session_state["last_engine"] = {"estimate": "Estimate Explain", "dcf": "DCF Explain", "classifier": "Filing/News Classifier"}[route]
        return answer

    if quick_q:
        st.session_state["messages"].append({"role": "user", "content": quick_q})
        answer = process_question(quick_q)
        st.session_state["messages"].append({"role": "assistant", "content": answer})
        st.rerun()

    user_input = st.chat_input("Ask about valuation, estimates, or paste a document…")
    if user_input:
        st.session_state["messages"].append({"role": "user", "content": user_input})
        answer = process_question(user_input)
        st.session_state["messages"].append({"role": "assistant", "content": answer})
        st.rerun()

    st.divider()
    st.subheader("🛠️ Chat Architecture Debug")
    st.write(f"**Last Route:** `{st.session_state.get('last_route', '—')}`")
    st.write(f"**Last Reason:** {st.session_state.get('last_route_reason', '—')}")
    st.write(f"**Last Engine:** `{st.session_state.get('last_engine', '—')}`")
    st.code("User Input → Router Chain → { estimate_chain | dcf_chain | classifier_chain } → Response Formatter → Chat Output")

st.divider()
st.caption("© 2025 Valuation Copilot v5.3 | JSON-backed Monte Carlo DCF Demo | Not for Investment Decisions")
