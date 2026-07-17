"""End-to-end system check — imports, sample pipeline, config integrity."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _ok(msg: str) -> None:
    print(f"  OK  {msg}")


def _fail(msg: str) -> None:
    print(f"  FAIL  {msg}")


def check_imports() -> bool:
    print("\n[1] Imports")
    mods = [
        "config",
        "src.features",
        "src.models",
        "src.data_loader",
        "src.regime_filter",
        "src.pipeline",
        "src.live_predict",
        "src.kite_client",
        "src.kite_options",
        "src.kite_stream",
        "src.kite_orders",
        "src.strike_selector",
        "src.micro_exit",
        "src.paper_auto",
        "src.paper_trader",
        "src.alerts",
    ]
    ok = True
    for m in mods:
        try:
            __import__(m)
            _ok(m)
        except Exception as exc:
            _fail(f"{m}: {exc}")
            ok = False
    return ok


def check_config() -> bool:
    print("\n[2] Config")
    from config import (
        LIVE_CORE_SYMBOLS,
        LIVE_ORDERS,
        LIVE_SYMBOLS,
        MICRO_EXIT,
        OPTION_SYMBOLS,
        PAPER_AUTO,
        PRIMARY_BANK_SYMBOLS,
        STRIKE_SELECT,
        TARGET_SYMBOL,
        TRADING,
    )

    assert TARGET_SYMBOL == "BANKNIFTY_FUT"
    assert len(PRIMARY_BANK_SYMBOLS) == 8
    assert OPTION_SYMBOLS == ["BANKNIFTY_ATM_CE", "BANKNIFTY_ATM_PE"]
    assert TARGET_SYMBOL in LIVE_CORE_SYMBOLS
    assert all(s in LIVE_SYMBOLS for s in OPTION_SYMBOLS)
    assert MICRO_EXIT["enabled"] is True
    assert STRIKE_SELECT["enabled"] is True
    assert TRADING["lot_size"] == 15
    assert PAPER_AUTO.get("mode") == "option"
    assert LIVE_ORDERS.get("enabled") is False
    _ok(f"LIVE_CORE={len(LIVE_CORE_SYMBOLS)} LIVE_FULL={len(LIVE_SYMBOLS)}")
    _ok(f"strike balance Rs {STRIKE_SELECT['balance_inr']}")
    _ok(f"paper mode={PAPER_AUTO['mode']} SL premium {PAPER_AUTO['stop_loss_premium_pct']:.0%}")
    _ok(f"micro exit {MICRO_EXIT['min_banks_against']}/8 + premium bleed {MICRO_EXIT['premium_drop_pct']:.0%}")
    _ok(f"LIVE_ORDERS.enabled={LIVE_ORDERS['enabled']} (must stay False until ready)")
    return True


def check_sample_pipeline() -> bool:
    print("\n[3] Sample data + features + train (tiny)")
    import pandas as pd

    from scripts.generate_sample_data import generate_sample_data
    from src.data_loader import build_aligned_panel, load_fno_csv
    from src.features import add_features, feature_columns, training_label_column
    from src.models import generate_signals, train_models
    from src.regime_filter import apply_regime_filter

    sample_dir = Path("data") / "sample"
    generate_sample_data(days=5, output_dir=sample_dir)
    raw = load_fno_csv(sample_dir / "combined_fno_1min.csv")
    symbols = sorted(raw["symbol"].unique())
    _ok(f"sample symbols: {len(symbols)} incl CE/PE={('BANKNIFTY_ATM_CE' in symbols)}")

    panel = build_aligned_panel(raw)
    featured = add_features(panel)
    featured = featured.dropna(subset=["ret_1m", "ret_5m", "label_up"])
    feats = feature_columns(featured)
    label = training_label_column(featured)
    _ok(f"rows={len(featured):,} features={len(feats)} label={label}")

    # option-ish features present when CE/PE in sample
    opt_feats = [f for f in feats if "CE" in f or "PE" in f or f in ("pcr", "atm_iv", "straddle_chg_5m")]
    _ok(f"option-related features: {len(opt_feats)}")

    if len(featured) < 200:
        _fail("too few sample rows for train smoke")
        return False

    # use last 80% train / 20% test for smoke
    cut = int(len(featured) * 0.8)
    train_df = featured.iloc[:cut]
    test_df = featured.iloc[cut:]
    bundle = train_models(train_df, feats, label_col=label)
    _ok(f"PE dual model: {bundle.has_pe_model}")
    probs = bundle.predict_proba(test_df[feats])
    assert "pe_ensemble" in probs.columns and "ce_ensemble" in probs.columns
    regime = apply_regime_filter(test_df)
    signals = generate_signals(probs, regime)
    n_trades = int((signals["take_trade"]).sum())
    _ok(f"smoke train OK — test bars={len(test_df)} strong_signals={n_trades}")

    # paper option open/close smoke
    from src.live_predict import LiveSignal
    from src.paper_auto import force_close, has_open_position, try_open_position

    sig = LiveSignal(
        timestamp=pd.Timestamp.now(),
        bar_time_ist="10:00",
        direction="UP",
        pred_up=1,
        confidence=0.9,
        take_trade=True,
        regime_ok=True,
        models_agree=True,
        lgbm_prob=0.9,
        logit_prob=0.9,
        banknifty_close=58000,
        data_as_of="now",
        note="test",
        lean_action="BUY",
        strength="STRONG",
        recommended_option="TESTCE",
        option_ltp=200.0,
        option_cost_inr=3000.0,
    )
    opened = try_open_position(sig)
    assert opened and opened["mode"] == "option"
    assert has_open_position()
    closed = force_close(220.0, "test_exit")
    assert closed and closed[0]["points"] == 20.0
    _ok(f"paper option P&L smoke: +{closed[0]['points']} prem -> net {closed[0]['net_pnl_inr']:.0f}")
    return True


def check_scripts_exist() -> bool:
    print("\n[4] Scripts present")
    root = Path(__file__).resolve().parents[1]
    needed = [
        "scripts/live_monitor.py",
        "scripts/kite_login.py",
        "scripts/train_kite_model.py",
        "scripts/fetch_kite_history.py",
        "scripts/fetch_kite_options_history.py",
        "scripts/kite_option_quote.py",
        "scripts/kite_pick_strike.py",
        "scripts/predict_live.py",
        "main.py",
    ]
    ok = True
    for rel in needed:
        p = root / rel
        if p.exists():
            _ok(rel)
        else:
            _fail(f"missing {rel}")
            ok = False
    return ok


def check_kite_optional() -> bool:
    print("\n[5] Kite (optional — skip if not logged in)")
    from src.kite_client import kite_configured

    if not kite_configured():
        _ok("Kite not configured (expected if no daily login) — Yahoo path still works")
        return True
    try:
        from src.kite_client import find_banknifty_fut_token, get_kite

        kite = get_kite()
        sym, tok = find_banknifty_fut_token(kite)
        _ok(f"Kite live: {sym} token={tok}")
        return True
    except Exception as exc:
        _fail(f"Kite configured but API failed: {exc}")
        return False


def main() -> None:
    print("=" * 60)
    print("BANK NIFTY FNO PREDICTOR — SYSTEM CHECK")
    print("=" * 60)
    results = []
    for name, fn in [
        ("imports", check_imports),
        ("config", check_config),
        ("sample_pipeline", check_sample_pipeline),
        ("scripts", check_scripts_exist),
        ("kite", check_kite_optional),
    ]:
        try:
            results.append((name, fn()))
        except Exception:
            traceback.print_exc()
            results.append((name, False))

    print("\n" + "=" * 60)
    passed = sum(1 for _, r in results if r)
    for name, r in results:
        print(f"  {'PASS' if r else 'FAIL'}  {name}")
    print(f"\n{passed}/{len(results)} checks passed")
    print("=" * 60)
    sys.exit(0 if all(r for _, r in results) else 1)


if __name__ == "__main__":
    main()
