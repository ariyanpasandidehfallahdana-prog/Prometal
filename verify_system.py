# -*- coding: utf-8 -*-
"""
verify_system.py
تست خودکار یکپارچگی تمام ۹ ماژول MetalsPro Quant v10 (بدون نیاز به اینترنت).
اجرا: python verify_system.py
"""

from __future__ import annotations

import py_compile
import sys
import time
import types
from datetime import date

import numpy as np
import pandas as pd


def _install_streamlit_stub_if_missing() -> None:
    """در محیط‌های تست بدون Streamlit (مانند CI مینیمال)، شبیه‌ساز سبک تزریق می‌کند."""
    try:
        import streamlit  # noqa: F401
        return
    except ImportError:
        pass

    st_mod = types.ModuleType("streamlit")
    st_mod.session_state = {}

    def _cache_data(*args, **kwargs):
        def _deco(fn):
            fn.clear = lambda: None
            return fn
        if args and callable(args[0]):
            args[0].clear = lambda: None
            return args[0]
        return _deco

    class _DummyCtx:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    st_mod.cache_data = _cache_data
    st_mod.set_page_config = lambda **kw: None
    st_mod.markdown = lambda *a, **kw: None
    st_mod.plotly_chart = lambda *a, **kw: None
    st_mod.dataframe = lambda *a, **kw: None
    st_mod.error = lambda *a, **kw: None
    st_mod.warning = lambda *a, **kw: None
    st_mod.button = lambda *a, **kw: False
    st_mod.download_button = lambda *a, **kw: False
    st_mod.checkbox = lambda *a, **kw: False
    st_mod.radio = lambda label, options, **kw: options[0]
    st_mod.number_input = lambda *a, **kw: kw.get("value", 1.0)
    st_mod.columns = lambda spec: [_DummyCtx() for _ in (range(spec) if isinstance(spec, int) else spec)]
    st_mod.tabs = lambda labels: [_DummyCtx() for _ in labels]
    st_mod.expander = lambda *a, **kw: _DummyCtx()
    st_mod.popover = lambda *a, **kw: _DummyCtx()
    st_mod.container = lambda *a, **kw: _DummyCtx()
    st_mod.spinner = lambda *a, **kw: _DummyCtx()
    st_mod.rerun = lambda: None
    sys.modules["streamlit"] = st_mod


def make_synthetic_master_data(n_days: int = 1200) -> dict:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-18"), periods=n_days)

    def _gen_ohlcv(start_px: float, drift: float, vol: float) -> pd.DataFrame:
        rets = rng.normal(drift, vol, size=n_days)
        close = start_px * np.exp(np.cumsum(rets))
        open_p = close * np.exp(rng.normal(0.0, vol * 0.35, size=n_days))
        spread = np.abs(rng.normal(0.0, vol * 0.8, size=n_days)) + 0.002
        high = np.maximum(open_p, close) * (1.0 + spread)
        low = np.minimum(open_p, close) * (1.0 - spread)
        volume = rng.integers(50_000, 250_000, size=n_days).astype(float)
        return pd.DataFrame(
            {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=dates,
        )

    ohlcv = {
        "xau": _gen_ohlcv(1850.0, 0.0004, 0.0095),
        "xag": _gen_ohlcv(22.0, 0.0003, 0.0170),
        "cu": _gen_ohlcv(3.80, 0.0002, 0.0135),
        "dxy": _gen_ohlcv(101.0, 0.00005, 0.0040),
        "vix": _gen_ohlcv(18.0, 0.0, 0.0450),
        "usdcnh": _gen_ohlcv(7.15, 0.00002, 0.0025),
    }
    closes = pd.DataFrame({k: df["Close"] for k, df in ohlcv.items()}, index=dates)
    closes["tips"] = np.clip(1.8 + np.cumsum(rng.normal(0.0, 0.025, size=n_days)), -0.5, 3.5)
    closes["t10yie"] = np.clip(2.3 + np.cumsum(rng.normal(0.0, 0.015, size=n_days)), 1.0, 3.5)
    closes["t10y2y"] = np.clip(0.1 + np.cumsum(rng.normal(0.0, 0.020, size=n_days)), -1.2, 2.0)

    return {
        "ohlcv": ohlcv,
        "closes": closes,
        "tips_raw": closes["tips"].copy(),
        "fred_raw": {
            "tips": closes["tips"].copy(),
            "t10yie": closes["t10yie"].copy(),
            "t10y2y": closes["t10y2y"].copy(),
        },
        "sources": {k: "Synthetic-Test" for k in list(ohlcv.keys()) + ["tips", "t10yie", "t10y2y"]},
    }


def main() -> None:
    t0 = time.perf_counter()
    py_files = [
        "jalali_utils.py",
        "storage_journal.py",
        "data_pipeline.py",
        "decision_engine.py",
        "market_extensions.py",
        "quant_engine.py",
        "charts.py",
        "app.py",
    ]
    for fn in py_files:
        py_compile.compile(fn, doraise=True)
    print("[OK] 1/8 Syntax check passed for all 8 Python modules.")

    _install_streamlit_stub_if_missing()

    import storage_journal as sj
    sj.configure_storage(":memory:")

    import quant_engine as qe
    import decision_engine as de
    import market_extensions as me
    import charts as ch
    import app as app_mod
    from jalali_utils import date_to_jalali_str, live_date_labels

    # Disable network calls during offline unit test
    qe.compute_etf_flow_series = lambda metal, idx: pd.Series(0.08, index=idx, name="etf_flow_20d")
    qe.compute_comex_lme_spread_series = lambda cu_c, idx: pd.Series(0.25, index=idx, name="comex_lme_spread")

    master_data = make_synthetic_master_data(1200)
    quotes = {}
    for k in ("xau", "xag", "cu", "dxy", "vix", "usdcnh"):
        s = master_data["ohlcv"][k]["Close"]
        quotes[k] = {
            "price": float(s.iloc[-1]),
            "prev_close": float(s.iloc[-2]),
            "day_chg": float((s.iloc[-1] / s.iloc[-2] - 1.0) * 100.0),
            "source": "Synthetic-Test",
            "spot_ref": None,
        }
    quotes["tips"] = {"price": float(master_data["tips_raw"].iloc[-1]), "prev_close": 1.8, "day_chg": 0.01}

    # 2. Storage cache roundtrip
    sj.save_ohlcv_cache("xau", master_data["ohlcv"]["xau"].tail(30))
    cached = sj.load_ohlcv_cache("xau")
    assert len(cached) == 30, f"Expected 30 cached rows, got {len(cached)}"
    print("[OK] 2/8 SQLite differential OHLCV cache verified.")

    # 3. Quant engine v10 for all 3 metals
    t_q = time.perf_counter()
    evals = {}
    for m in ("xau", "xag", "cu"):
        core = qe.compute_daily_quant_core(m, master_data)
        assert "error" not in core, f"Core error for {m}: {core.get('error')}"
        res = qe.attach_live_quote_projection(core, master_data, quotes)
        assert "q10_price" in res["projection"], f"Missing q10_price in {m}"
        assert "reward_risk_ratio" in res["projection"], f"Missing reward_risk_ratio in {m}"
        assert "net_cum_return_pct" in res["model"], f"Missing net_cum_return_pct in {m}"
        assert "equity" in res["model"]["audit_df"].columns, f"Missing equity col in {m}"
        evals[m] = res
    q_elapsed = time.perf_counter() - t_q
    print(f"[OK] 3/8 Quant Engine v10 (3 metals Walk-Forward + Quantiles + Backtest) passed in {q_elapsed:.2f}s.")

    # 4. Decision engine integration
    ranked = de.rank_today_opportunities(evals)
    assert len(ranked["ranked"]) == 3
    for m in ("xau", "xag", "cu"):
        ev = ranked["evaluations"][m]
        assert abs(ev["p_up"] - evals[m]["model"]["p_up_live"]) < 1e-3, "decision_engine did not read model.p_up_live!"
        assert abs(ev["invalidation"] - evals[m]["projection"]["levels"]["invalidation"]) < 1e-4, "Invalidation mismatch!"
        assert ev["q10"] > 0 and ev["q90"] > ev["q10"], "Quantile prices invalid in decision_engine!"
    print("[OK] 4/8 Decision Engine 4-Gate & Opportunity Ranking wired 100% accurately.")

    # 5. Market extensions integration
    for m in ("xau", "xag", "cu"):
        q10, q50, q90, src = me._extract_global_quantiles_pct(evals[m])
        assert "چندک" in src, f"Expected direct quantiles, got fallback: {src}"
        ref_px, inv_px, inv_src = me._extract_invalidation_level(evals[m])
        assert abs(inv_px - evals[m]["projection"]["levels"]["invalidation"]) < 1e-4, f"Wrong invalidation source: {inv_src}"
        ps = me.compute_iran_position_sizing(
            total_capital_million_toman=500.0,
            max_risk_pct=1.5,
            ref_price=ref_px,
            invalidation_price=inv_px,
            rt_cost_pct=0.24,
            local_unit_price_toman=6_000_000.0,
        )
        assert ps["valid"] and ps["used_engine"], f"Position sizing failed to connect to decision_engine for {m}!"
        assert ps["portfolio_pct"] <= 40.01, "40% allocation cap was not applied!"
        sens = me.compute_sensitivity_matrix_2w(q10, q50, q90, 4.0, 2.0, 0.24, 6_000_000.0)
        assert len(sens["rows"]) == 3 and len(sens["rows"][0]["cells"]) == 3
    print("[OK] 5/8 Market Extensions (3D Sensitivity + Position Sizing via decision_engine) verified.")

    # 6. Storage journal T+10 evaluation & macro calendar
    past_dt = master_data["ohlcv"]["xau"].index[-20].date()
    past_px = float(master_data["ohlcv"]["xau"]["Close"].iloc[-20])
    inserted = sj.log_daily_forecast(
        metal="xau",
        as_of_date=past_dt,
        jalali_date=date_to_jalali_str(past_dt),
        ref_price=past_px,
        p_up=0.62,
        q10_pct=-2.5,
        q50_pct=1.4,
        q90_pct=5.2,
        action_code="buy",
        invalidation_price=past_px * 0.96,
    )
    assert inserted is True
    j_df, j_sum = sj.get_evaluated_journal(master_data["ohlcv"], horizon_days=10)
    assert len(j_df) == 1 and j_sum["evaluated_count"] == 1
    ev_pack = sj.get_upcoming_macro_events(date(2026, 12, 18), window_days=14)
    assert "event_risk_level" in ev_pack and "cone_multiplier" in ev_pack
    print("[OK] 6/8 Storage Journal (log_daily_forecast + T+10 evaluation + Macro Guard) verified.")

    # 7. All 8 Plotly charts
    r_xau = evals["xau"]
    figs = [
        ch.chart_price_and_cone(r_xau),
        ch.chart_simple_price_bar(r_xau),
        ch.chart_analog_overlay(r_xau),
        ch.chart_seasonality_15y(r_xau),
        ch.chart_walk_forward_brier(r_xau["model"]["audit_df"], "طلا", "#f59e0b"),
        ch.chart_walk_forward_equity(r_xau["model"]["audit_df"], "طلا", "#f59e0b"),
        ch.chart_calibration_reliability(r_xau["model"]["calibration_df"], "#f59e0b"),
        ch.chart_feature_weights(r_xau["model"]["feature_weights"]),
    ]
    assert all(fig is not None and len(fig.data) > 0 for fig in figs)
    print("[OK] 7/8 All 8 Plotly charts generated cleanly.")

    # 8. App.py integration checks (decisions, auto journal logging, backtest consistency, exports, renderers)
    dec_bundle = app_mod.evaluate_today_decisions(evals, master_data, quotes)
    assert len(dec_bundle["ranked"]) == 3
    for m in ("xau", "xag", "cu"):
        d_app = dec_bundle["by_metal"][m]
        d_eng = ranked["evaluations"][m]
        assert d_app["action_code"] == d_eng["action_code"], f"Action mismatch for {m}"
        assert abs(d_app["score"] - d_eng["score_0_100"]) < 1e-3, f"Score mismatch for {m}"
        assert abs(d_app["rr_ratio"] - evals[m]["projection"]["reward_risk_ratio"]) < 1e-3, f"RR mismatch for {m}"
        econ = app_mod.extract_economic_backtest(evals[m]["model"])
        assert abs(econ["net_return_pct"] - evals[m]["model"]["net_cum_return_pct"]) < 1e-3, "Backtest net return mismatch!"

    daily_key = app_mod.build_daily_cache_key(master_data)
    app_mod.auto_log_daily_journal(evals, dec_bundle, daily_key)
    j_df2, _ = sj.get_evaluated_journal(master_data["ohlcv"], horizon_days=10)
    assert len(j_df2) >= 4, f"Expected >=4 logged forecasts after auto_log_daily_journal, got {len(j_df2)}"

    up_ev = app_mod.get_upcoming_macro_events_14d(dec_bundle, evals, master_data)
    assert isinstance(up_ev, list)
    dt_lbl = live_date_labels()
    md_rep, csv_rep, _ = app_mod.build_daily_snapshot_exports(master_data, quotes, evals, dec_bundle, dt_lbl)
    assert len(md_rep) > 100 and len(csv_rep) > 100

    # Smoke-test UI renderers
    app_mod.render_top_section(master_data, quotes, evals, dec_bundle, up_ev)
    app_mod.render_simple_forecast_tab(evals["xau"], dec_bundle["by_metal"]["xau"])
    app_mod.render_pro_forecast_tab(evals["xau"])
    app_mod.render_audit_tab(master_data, quotes, evals)
    print(f"[OK] 8/8 App.py end-to-end integration & renderers passed. Total time: {time.perf_counter() - t0:.2f}s.")
    print("\nALL 8 INTEGRATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
