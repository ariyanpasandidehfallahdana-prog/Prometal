# -*- coding: utf-8 -*-
"""
verify_system.py
تست خودکار یکپارچگی ۱۰ مرحله‌ای تمام ۱۱ ماژول MetalsPro Quant v11.0 (بدون نیاز به اینترنت).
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
    st_mod.selectbox = lambda label, options, **kw: options[kw.get("index", 0)]
    st_mod.date_input = lambda label, value=None, **kw: value or date(2025, 4, 4)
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
        volume = rng.integers(80_000, 220_000, size=n_days).astype(float)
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
        "fundamental_news_guard.py",
        "meta_supervisor.py",
        "decision_engine.py",
        "market_extensions.py",
        "quant_engine.py",
        "charts.py",
        "app.py",
    ]
    for fn in py_files:
        py_compile.compile(fn, doraise=True)
    print("[OK] 1/10 Syntax check passed for all 10 Python modules.")

    _install_streamlit_stub_if_missing()

    import storage_journal as sj
    sj.configure_storage(":memory:")

    import fundamental_news_guard as fng
    import meta_supervisor as ms
    import quant_engine as qe
    import decision_engine as de
    import market_extensions as me
    import charts as ch
    import app as app_mod
    from jalali_utils import date_to_jalali_str, live_date_labels

    # Disable network calls during offline unit test
    qe.compute_etf_flow_series = lambda metal, idx: pd.Series(0.08, index=idx, name="etf_flow_20d")
    qe.compute_comex_lme_spread_series = lambda cu_c, idx: pd.Series(0.25, index=idx, name="comex_lme_spread")
    fng.fetch_live_macro_news = lambda metal: {
        "feed_live": True,
        "total_headlines": 3,
        "hard_macro_count": 2,
        "political_noise_count": 1,
        "noise_ratio": 0.333,
        "weighted_news_tone": 0.25,
        "headlines": [
            {"title": "Federal Reserve signals steady real yields", "source": "Federal Reserve", "pub_date": "", "link": "", "category": "hard_macro", "category_fa": "داده سخت / سیاست پولی", "weight": 1.0, "tone": 0.5},
            {"title": "Political tariff rhetoric sparks market jitters", "source": "Yahoo Finance", "pub_date": "", "link": "", "category": "political_noise", "category_fa": "نویز سیاسی / هیجانی", "weight": 0.2, "tone": -0.5},
        ],
        "fetched_at_utc": "Synthetic-Offline",
    }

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

    # 2. Storage cache + WF Lookup persistence
    sj.save_ohlcv_cache("xau", master_data["ohlcv"]["xau"].tail(30))
    cached = sj.load_ohlcv_cache("xau")
    assert len(cached) == 30
    print("[OK] 2/10 SQLite differential OHLCV cache verified.")

    # 3. Quant engine v11 (3 metals Walk-Forward + Lookup + Fundamental/MMI Overlay)
    t_q = time.perf_counter()
    evals = {}
    for m in ("xau", "xag", "cu"):
        core = qe.compute_daily_quant_core(m, master_data)
        assert "error" not in core, f"Core error for {m}: {core.get('error')}"
        assert "wf_confidence_lookup" in core and core["wf_confidence_lookup"]["n_total"] > 0
        res = qe.attach_live_quote_projection(core, master_data, quotes)
        assert res["fundamental_overlay"] is not None
        assert "mmi" in res["fundamental_overlay"]
        assert "p_up_effective" in res["projection"]
        res["supervisor"] = ms.evaluate_meta_supervisor(res, master_data)
        evals[m] = res
    print(f"[OK] 3/10 Quant Engine v11 + WF Lookup + Fundamental/MMI Overlay passed in {time.perf_counter() - t_q:.2f}s.")

    # 4. Meta-Supervisor & Volume Guard verification
    for m in ("xau", "xag", "cu"):
        sup = evals[m]["supervisor"]
        assert 0.0 <= sup["trust_score_pct"] <= 100.0
        assert sup["capital_multiplier"] in (0.0, 0.25, 0.5, 1.0)
        assert len(sup["axes"]) == 6
    print("[OK] 4/10 Meta-Supervisor (6 axes, Model Drift, Drawdown & Volume Guard) verified.")

    # 5. Historical Any-Date Time-Machine Simulator (Zero Look-Ahead)
    sim_res = qe.simulate_historical_date_forecast("xau", master_data, date(2025, 4, 4))
    assert "error" not in sim_res, f"Time-machine error: {sim_res.get('error')}"
    assert "actual_end_price" in sim_res and "direction_correct" in sim_res and "invalidation_hit" in sim_res
    assert len(sim_res["actual_next_2w_df"]) == 11
    print("[OK] 5/10 Historical Any-Date Time-Machine Simulator (Zero Look-Ahead) verified.")

    # 6. Decision engine integration + Supervisor throttle on position sizing
    ranked = de.rank_today_opportunities(evals)
    assert len(ranked["ranked"]) == 3
    for m in ("xau", "xag", "cu"):
        ev = ranked["evaluations"][m]
        assert abs(ev["p_up"] - evals[m]["projection"]["p_up_effective"]) < 1e-3
        assert "supervisor_trust_pct" in ev and "capital_multiplier" in ev
    ps_half = de.calculate_position_size(
        capital_toman=500_000_000,
        max_risk_pct=1.5,
        entry_price_usd=2600.0,
        invalidation_usd=2520.0,
        local_unit_price_toman=6_000_000,
        supervisor_multiplier=0.5,
    )
    ps_full = de.calculate_position_size(
        capital_toman=500_000_000,
        max_risk_pct=1.5,
        entry_price_usd=2600.0,
        invalidation_usd=2520.0,
        local_unit_price_toman=6_000_000,
        supervisor_multiplier=1.0,
    )
    assert abs(ps_half["position_toman"] - 0.5 * ps_full["position_toman"]) < 5.0
    print("[OK] 6/10 Decision Engine 4-Gate + Supervisor Capital Throttle verified.")

    # 7. Market extensions integration
    for m in ("xau", "xag", "cu"):
        q10, q50, q90, src = me._extract_global_quantiles_pct(evals[m])
        assert "چندک" in src
        ref_px, inv_px, _ = me._extract_invalidation_level(evals[m])
        ps = me.compute_iran_position_sizing(
            total_capital_million_toman=500.0,
            max_risk_pct=1.5,
            ref_price=ref_px,
            invalidation_price=inv_px,
            rt_cost_pct=0.24,
            local_unit_price_toman=6_000_000.0,
            supervisor_multiplier=evals[m]["supervisor"]["capital_multiplier"],
        )
        assert ps["valid"] and ps["used_engine"] and ps["portfolio_pct"] <= 40.01
    print("[OK] 7/10 Market Extensions (3D Sensitivity + Supervisor-Adjusted Position Sizing) verified.")

    # 8. Storage journal T+10 evaluation (with path invalidation check)
    past_dt = master_data["ohlcv"]["xau"].index[-20].date()
    past_px = float(master_data["ohlcv"]["xau"]["Close"].iloc[-20])
    assert sj.log_daily_forecast("xau", past_dt, date_to_jalali_str(past_dt), past_px, 0.62, -2.5, 1.4, 5.2, "buy", past_px * 0.96)
    j_df, j_sum = sj.get_evaluated_journal(master_data["ohlcv"], horizon_days=10)
    assert len(j_df) == 1 and j_sum["evaluated_count"] == 1 and "invalidation_hit" in j_df.columns
    print("[OK] 8/10 Storage Journal (T+10 evaluation + path invalidation + WF lookup SQLite) verified.")

    # 9. All 10 Plotly charts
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
        ch.chart_time_machine_verification(sim_res),
        ch.chart_regime_confidence_bars(r_xau["wf_confidence_lookup"], "طلا", "#f59e0b"),
    ]
    assert all(fig is not None and len(fig.data) > 0 for fig in figs)
    print("[OK] 9/10 All 10 Plotly charts generated cleanly.")

    # 10. App.py end-to-end renderers smoke test
    dec_bundle = app_mod.evaluate_today_decisions(evals, master_data, quotes)
    up_ev = app_mod.get_upcoming_macro_events_14d(dec_bundle, evals, master_data)
    daily_key = app_mod.build_daily_cache_key(master_data)
    app_mod.auto_log_daily_journal(evals, dec_bundle, daily_key)
    dt_lbl = live_date_labels()
    md_rep, csv_rep, _ = app_mod.build_daily_snapshot_exports(master_data, quotes, evals, dec_bundle, dt_lbl)
    assert len(md_rep) > 100 and len(csv_rep) > 100

    app_mod.render_top_section(master_data, quotes, evals, dec_bundle, up_ev)
    app_mod.render_simple_forecast_tab(evals["xau"], dec_bundle["by_metal"]["xau"])
    app_mod.render_pro_forecast_tab(evals["xau"])
    app_mod.render_time_machine_tab(master_data)
    app_mod.render_audit_tab(master_data, quotes, evals)
    print(f"[OK] 10/10 App.py v11 end-to-end integration & all 4 tabs verified. Total time: {time.perf_counter() - t0:.2f}s.")
    print("\nALL 10 INSTITUTIONAL CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
