from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orange_score import EngineConfig, score_prices
from orange_score.data import fetch_yahoo_prices
from orange_score.plotting import price_fan, regime_probabilities, state_space_3d

st.set_page_config(page_title="Orange Score", page_icon="🟠", layout="wide")

st.markdown(
    """
    <style>
      .orange-score {font-size: 4rem; font-weight: 800; color: #ff8a24; line-height: 1;}
      .orange-label {font-size: 1.25rem; font-weight: 700; margin-top: .25rem;}
      .small-muted {color: #6b7280; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Run analysis")
    ticker = st.text_input("Ticker", "AAPL").upper().strip()
    start = st.text_input("History starts", "2010-01-01")
    fast = st.checkbox("Fast calibration grid", value=True)
    allow_reversal = st.checkbox("Allow terminal trend reversal", value=False)
    run = st.button("Calculate Orange Score", type="primary", use_container_width=True)

st.title("The Orange Score")
st.caption("Open, versioned market-health score · RDE + Zeta–Möbius · research alpha")

if run:
    try:
        with st.status(f"Analyzing {ticker}…", expanded=True) as status:
            st.write("Downloading adjusted prices")
            prices = fetch_yahoo_prices(ticker, start=start)
            config = EngineConfig().fast() if fast else EngineConfig()
            config.require_terminal_trend_consistency = not allow_reversal
            st.write("Fitting current-conditioned RDE specifications")
            score, engine = score_prices(prices, config)
            status.update(label="Analysis complete", state="complete", expanded=False)

        left, right = st.columns([1, 2])
        with left:
            st.markdown(f'<div class="orange-score">{score.score:.0f}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="orange-label">{score.label}</div>', unsafe_allow_html=True)
            st.caption(f"Orange Score Specification {score.specification_version}")
            dominant = engine.clustering.table.iloc[0]
            st.metric("Most likely regime", dominant.display_name)
            st.metric("Scenario probability", f"{dominant.probability:.1%}")
            st.metric("Forecast confidence", engine.disagreement["confidence"])
            manifold_detail = (
                "Unavailable"
                if engine.manifold.percentile is None
                else f"{100*engine.manifold.percentile:.1f}th percentile"
            )
            st.metric("Distance from manifold", manifold_detail)

        with right:
            st.subheader("Score components")
            for name, value in score.components.items():
                label = name.replace("_", " ").title()
                st.progress(int(round(value)), text=f"{label}: {value:.1f}")

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(regime_probabilities(engine), use_container_width=True)
        with col2:
            st.plotly_chart(price_fan(engine), use_container_width=True)

        st.plotly_chart(state_space_3d(engine), use_container_width=True)

        st.subheader("Forecast by horizon")
        cols = [
            "horizon",
            "expected_return",
            "probability_positive",
            "return_q10",
            "expected_shortfall_10",
            "expected_volatility",
            "expected_zeta_mobius",
        ]
        st.dataframe(engine.path_summary[cols], use_container_width=True, hide_index=True)

        st.subheader("Methodology diagnostics")
        st.json(score.as_dict())
    except Exception as exc:
        st.exception(exc)
else:
    st.info("Enter a ticker and calculate the score. The fast grid is recommended for the public demo.")
