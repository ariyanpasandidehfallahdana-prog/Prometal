"""
MetalsPro Quant v10 — Storage, Live Forecast Journal & Macro Event Guard.

This module provides a self-contained, Streamlit Community Cloud-safe persistence
and risk-calendar layer using only Python's standard library (sqlite3, json,
datetime, etc.) and pandas:

1. Differential Market Data Cache (`save_ohlcv_cache`, `load_ohlcv_cache`):
   Row-level SQLite upsert cache for OHLCV and macro time series so the app
   gracefully falls back to cached data if Yahoo Finance or FRED is unavailable.

2. Live Forecast Track Record (`log_daily_forecast`, `get_evaluated_journal`):
   Idempotent daily logging ("چه گفتیم / چه شد") into the `forecasts` table with
   a unique `(metal, as_of_date)` constraint and automated T+N trading-day
   post-mortem evaluation.

3. Macro Event Guard (`get_upcoming_macro_events`):
   Structured FOMC schedule (2025–2027) combined with deterministic rules for
   estimated US NFP (first Friday of each month) and US CPI (mid-month) releases
   to compute event risk levels and volatility cone multipliers.
"""

from __future__ import annotations

import calendar
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

__all__ = [
    "FOMC_MEETING_DATES",
    "configure_storage",
    "get_storage_status",
    "save_ohlcv_cache",
    "load_ohlcv_cache",
    "get_cache_last_date",
    "log_daily_forecast",
    "get_evaluated_journal",
    "get_upcoming_macro_events",
    "save_wf_lookup_cache",
    "load_wf_lookup_cache",
]


# =============================================================================
# 0. Streamlit-Safe SQLite Connection & Storage Fallback Layer
# =============================================================================

DEFAULT_DB_FILENAME = "metalspro_quant_v10.db"
_DB_LOCK = threading.RLock()
_ACTIVE_DB_PATH: Optional[str] = None
_STORAGE_MODE: str = "uninitialized"  # "local" | "temp" | "memory"
_MEMORY_CONN: Optional[sqlite3.Connection] = None
_CUSTOM_DB_PATH: Optional[str] = None


def _is_writable_sqlite_path(candidate: Path) -> bool:
    """Verify that `candidate` directory and SQLite file are genuinely writable."""
    try:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(candidate), timeout=5.0)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS _healthcheck (id INTEGER PRIMARY KEY)")
            conn.execute("INSERT OR REPLACE INTO _healthcheck (id) VALUES (1)")
            conn.commit()
            conn.execute("DROP TABLE IF EXISTS _healthcheck")
            conn.commit()
        finally:
            conn.close()
        return True
    except Exception:
        return False


def _init_schema(conn: sqlite3.Connection) -> None:
    """Create all required tables and indices idempotently."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS market_data_cache (
            symbol_key   TEXT NOT NULL,
            obs_date     TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            updated_at   TEXT NOT NULL,
            PRIMARY KEY (symbol_key, obs_date)
        );

        CREATE INDEX IF NOT EXISTS idx_market_data_symbol_date
            ON market_data_cache (symbol_key, obs_date);

        CREATE TABLE IF NOT EXISTS market_data_meta (
            symbol_key    TEXT PRIMARY KEY,
            columns_json  TEXT NOT NULL,
            index_name    TEXT,
            last_obs_date TEXT,
            row_count     INTEGER NOT NULL DEFAULT 0,
            updated_at    TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS forecasts (
            metal              TEXT NOT NULL,
            as_of_date         TEXT NOT NULL,
            jalali_date        TEXT NOT NULL,
            ref_price          REAL NOT NULL,
            p_up               REAL NOT NULL,
            q10_pct            REAL NOT NULL,
            q50_pct            REAL NOT NULL,
            q90_pct            REAL NOT NULL,
            action_code        TEXT NOT NULL,
            invalidation_price REAL,
            created_at         TEXT NOT NULL,
            PRIMARY KEY (metal, as_of_date),
            UNIQUE (metal, as_of_date)
        );

        CREATE INDEX IF NOT EXISTS idx_forecasts_date_metal
            ON forecasts (as_of_date, metal);

        CREATE TABLE IF NOT EXISTS wf_confidence_cache (
            metal        TEXT NOT NULL,
            cache_key    TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            updated_at   TEXT NOT NULL,
            PRIMARY KEY (metal, cache_key)
        );
        """
    )
    conn.commit()


def _configure_connection(conn: sqlite3.Connection, is_memory: bool) -> None:
    """Apply safe SQLite pragmas suitable for Streamlit reruns."""
    conn.row_factory = sqlite3.Row
    if not is_memory:
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
        except sqlite3.DatabaseError:
            # Some ephemeral / network filesystems do not support WAL.
            try:
                conn.execute("PRAGMA journal_mode=DELETE;")
            except sqlite3.DatabaseError:
                pass
        try:
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=15000;")
        except sqlite3.DatabaseError:
            pass


def _resolve_storage_locked() -> None:
    """Resolve the safest writable SQLite backend with 3-tier fallback.

    Tier 1: Configured path / `./data/metalspro_quant_v10.db` (or CWD)
    Tier 2: System temporary directory (`tempfile.gettempdir()`)
    Tier 3: Persistent in-memory SQLite database (`:memory:`)
    """
    global _ACTIVE_DB_PATH, _STORAGE_MODE, _MEMORY_CONN

    if _ACTIVE_DB_PATH is not None:
        return

    env_path = _CUSTOM_DB_PATH or os.environ.get("METALSPRO_DB_PATH")
    candidates: List[Tuple[str, Path]] = []

    if env_path:
        if env_path == ":memory:":
            _MEMORY_CONN = sqlite3.connect(":memory:", check_same_thread=False)
            _configure_connection(_MEMORY_CONN, is_memory=True)
            _init_schema(_MEMORY_CONN)
            _ACTIVE_DB_PATH = ":memory:"
            _STORAGE_MODE = "memory"
            return
        candidates.append(("local", Path(env_path)))
    else:
        cwd = Path.cwd()
        candidates.append(("local", cwd / "data" / DEFAULT_DB_FILENAME))
        candidates.append(("local", cwd / DEFAULT_DB_FILENAME))

    temp_candidate = Path(tempfile.gettempdir()) / "metalspro_quant_v10" / DEFAULT_DB_FILENAME
    candidates.append(("temp", temp_candidate))

    for mode, path_obj in candidates:
        if _is_writable_sqlite_path(path_obj):
            conn = sqlite3.connect(str(path_obj), timeout=15.0)
            try:
                _configure_connection(conn, is_memory=False)
                _init_schema(conn)
            finally:
                conn.close()
            _ACTIVE_DB_PATH = str(path_obj)
            _STORAGE_MODE = mode
            return

    # Final fallback: process-wide in-memory SQLite (never crashes)
    _MEMORY_CONN = sqlite3.connect(":memory:", check_same_thread=False)
    _configure_connection(_MEMORY_CONN, is_memory=True)
    _init_schema(_MEMORY_CONN)
    _ACTIVE_DB_PATH = ":memory:"
    _STORAGE_MODE = "memory"


def configure_storage(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Explicitly configure or reset the SQLite storage target.

    Pass `db_path=":memory:"` to force in-memory mode, a custom filesystem path
    for a dedicated DB file, or `None` to re-run automatic 3-tier resolution.
    """
    global _ACTIVE_DB_PATH, _STORAGE_MODE, _MEMORY_CONN, _CUSTOM_DB_PATH
    with _DB_LOCK:
        if _MEMORY_CONN is not None:
            try:
                _MEMORY_CONN.close()
            except Exception:
                pass
            _MEMORY_CONN = None
        _ACTIVE_DB_PATH = None
        _STORAGE_MODE = "uninitialized"
        _CUSTOM_DB_PATH = db_path
        _resolve_storage_locked()
        return get_storage_status()


def get_storage_status() -> Dict[str, Any]:
    """Return active storage backend diagnostics for UI status badges."""
    with _DB_LOCK:
        _resolve_storage_locked()
        return {
            "mode": _STORAGE_MODE,
            "db_path": _ACTIVE_DB_PATH,
            "is_persistent": _STORAGE_MODE in ("local", "temp"),
            "is_in_memory": _STORAGE_MODE == "memory",
        }


def _open_connection_locked() -> Tuple[sqlite3.Connection, bool]:
    """Return `(connection, should_close)` under `_DB_LOCK`."""
    global _ACTIVE_DB_PATH, _STORAGE_MODE, _MEMORY_CONN
    _resolve_storage_locked()
    if _STORAGE_MODE == "memory":
        assert _MEMORY_CONN is not None
        return _MEMORY_CONN, False

    assert _ACTIVE_DB_PATH is not None
    try:
        conn = sqlite3.connect(_ACTIVE_DB_PATH, timeout=15.0)
        _configure_connection(conn, is_memory=False)
        return conn, True
    except Exception:
        # Runtime fallback to memory if the disk becomes read-only mid-session.
        _MEMORY_CONN = sqlite3.connect(":memory:", check_same_thread=False)
        _configure_connection(_MEMORY_CONN, is_memory=True)
        _init_schema(_MEMORY_CONN)
        _ACTIVE_DB_PATH = ":memory:"
        _STORAGE_MODE = "memory"
        return _MEMORY_CONN, False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_date(value: Union[date, datetime, str, pd.Timestamp]) -> date:
    """Convert supported date-like objects into a `datetime.date`."""
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        # Handle ISO strings with time or timezone suffix
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            parsed = pd.to_datetime(text, errors="raise")
            return parsed.date()
    raise TypeError(f"Unsupported date type: {type(value).__name__}")


def _safe_float(value: Any) -> Optional[float]:
    """Convert scalar to finite Python float or None."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def _clean_symbol_key(symbol_key: str) -> str:
    key = str(symbol_key or "").strip()
    if not key:
        raise ValueError("symbol_key must be a non-empty string.")
    return key


# =============================================================================
# 1. Differential Market Data Cache (OHLCV / Macro)
# =============================================================================

def _prepare_dataframe_for_cache(df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[str]]:
    """Normalize index & columns for reliable JSON serialization in SQLite."""
    work = df.copy()

    # Flatten MultiIndex columns (e.g., newer yfinance outputs) safely.
    if isinstance(work.columns, pd.MultiIndex):
        flattened: List[str] = []
        for col_tuple in work.columns:
            parts = [str(p).strip() for p in col_tuple if str(p).strip() not in ("", "None")]
            flattened.append(parts[0] if len(parts) == 1 else "_".join(parts))
        work.columns = flattened
    else:
        work.columns = [str(c) for c in work.columns]

    # Ensure DatetimeIndex; support common date column fallbacks.
    index_name = str(work.index.name) if work.index.name is not None else "Date"
    if not isinstance(work.index, pd.DatetimeIndex):
        date_col = None
        for candidate in ("Date", "date", "Datetime", "datetime", "timestamp", "Timestamp"):
            if candidate in work.columns:
                date_col = candidate
                break
        if date_col is not None:
            idx = pd.to_datetime(work[date_col], errors="coerce")
            work = work.drop(columns=[date_col])
            work.index = idx
            index_name = date_col
        else:
            work.index = pd.to_datetime(work.index, errors="coerce")

    # Drop invalid timestamps, normalize timezone to naive UTC, sort & deduplicate.
    valid_mask = ~work.index.isna()
    work = work.loc[valid_mask]
    if work.empty:
        return work, index_name

    if work.index.tz is not None:
        work.index = work.index.tz_convert("UTC").tz_localize(None)

    work = work[~work.index.duplicated(keep="last")].sort_index()
    return work, index_name


def _format_index_timestamp(ts: pd.Timestamp) -> str:
    """Serialize timestamp as YYYY-MM-DD for daily bars, or full ISO for intraday."""
    if ts.hour == 0 and ts.minute == 0 and ts.second == 0 and ts.microsecond == 0:
        return ts.strftime("%Y-%m-%d")
    return ts.isoformat()


def _serialize_row_value(val: Any) -> Any:
    """Convert pandas/Python cell values to JSON-safe primitives."""
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        return float(val)
    if isinstance(val, (datetime, date, pd.Timestamp)):
        return val.isoformat()
    # Handle pandas/numpy scalar types without importing numpy directly
    if hasattr(val, "item") and callable(val.item):
        try:
            native = val.item()
            if isinstance(native, float) and (math.isnan(native) or math.isinf(native)):
                return None
            return native
        except Exception:
            pass
    return str(val)


def save_ohlcv_cache(symbol_key: str, df: pd.DataFrame) -> None:
    """Differentially upsert OHLCV or Macro time-series rows into SQLite.

    New timestamps are appended and overlapping timestamps are updated in-place,
    preserving earlier cached history so partial/incremental refreshes work
    seamlessly and the application stays resilient to Yahoo Finance/FRED outages.

    Parameters
    ----------
    symbol_key : str
        Unique cache identifier (e.g. ``"GC=F"``, ``"SI=F"``, ``"FRED:DGS10"``).
    df : pd.DataFrame
        Time-series DataFrame indexed by date/datetime (or containing a Date column).
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return

    key = _clean_symbol_key(symbol_key)
    prepared, index_name = _prepare_dataframe_for_cache(df)
    if prepared.empty:
        return

    now_iso = _utc_now_iso()
    columns = list(prepared.columns)

    rows_to_upsert: List[Tuple[str, str, str, str]] = []
    for ts, row in prepared.iterrows():
        obs_date = _format_index_timestamp(pd.Timestamp(ts))
        payload = {col: _serialize_row_value(row[col]) for col in columns}
        rows_to_upsert.append((key, obs_date, json.dumps(payload, ensure_ascii=False), now_iso))

    with _DB_LOCK:
        conn, should_close = _open_connection_locked()
        try:
            # Merge column metadata so incremental updates preserve existing column order.
            meta_row = conn.execute(
                "SELECT columns_json FROM market_data_meta WHERE symbol_key = ?",
                (key,),
            ).fetchone()
            merged_columns: List[str] = []
            if meta_row and meta_row["columns_json"]:
                try:
                    existing_cols = json.loads(meta_row["columns_json"])
                    if isinstance(existing_cols, list):
                        merged_columns.extend(str(c) for c in existing_cols)
                except json.JSONDecodeError:
                    pass
            for col in columns:
                if col not in merged_columns:
                    merged_columns.append(col)

            conn.executemany(
                """
                INSERT INTO market_data_cache (symbol_key, obs_date, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(symbol_key, obs_date) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at   = excluded.updated_at
                """,
                rows_to_upsert,
            )

            stats_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, MAX(obs_date) AS max_date
                FROM market_data_cache
                WHERE symbol_key = ?
                """,
                (key,),
            ).fetchone()

            row_count = int(stats_row["cnt"]) if stats_row else len(rows_to_upsert)
            last_obs_date = stats_row["max_date"] if stats_row else rows_to_upsert[-1][1]

            conn.execute(
                """
                INSERT INTO market_data_meta (
                    symbol_key, columns_json, index_name, last_obs_date, row_count, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol_key) DO UPDATE SET
                    columns_json  = excluded.columns_json,
                    index_name    = excluded.index_name,
                    last_obs_date = excluded.last_obs_date,
                    row_count     = excluded.row_count,
                    updated_at    = excluded.updated_at
                """,
                (
                    key,
                    json.dumps(merged_columns, ensure_ascii=False),
                    index_name,
                    last_obs_date,
                    row_count,
                    now_iso,
                ),
            )
            conn.commit()
        finally:
            if should_close:
                conn.close()


def load_ohlcv_cache(symbol_key: str) -> pd.DataFrame:
    """Load cached OHLCV or Macro history for `symbol_key` from SQLite.

    Returns an empty ``pd.DataFrame`` (never raises on missing keys) so callers
    can safely check ``df.empty``.
    """
    if not symbol_key or not str(symbol_key).strip():
        return pd.DataFrame()

    key = str(symbol_key).strip()
    with _DB_LOCK:
        conn, should_close = _open_connection_locked()
        try:
            meta_row = conn.execute(
                "SELECT columns_json, index_name FROM market_data_meta WHERE symbol_key = ?",
                (key,),
            ).fetchone()

            data_rows = conn.execute(
                """
                SELECT obs_date, payload_json
                FROM market_data_cache
                WHERE symbol_key = ?
                ORDER BY obs_date ASC
                """,
                (key,),
            ).fetchall()
        except Exception:
            return pd.DataFrame()
        finally:
            if should_close:
                conn.close()

    if not data_rows:
        return pd.DataFrame()

    records: List[Dict[str, Any]] = []
    dates: List[str] = []
    for row in data_rows:
        try:
            payload = json.loads(row["payload_json"])
            if isinstance(payload, dict):
                dates.append(row["obs_date"])
                records.append(payload)
        except json.JSONDecodeError:
            continue

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame.from_records(records)
    df.index = pd.to_datetime(dates, errors="coerce")
    df = df.loc[~df.index.isna()].sort_index()

    # Restore original column order if stored in metadata.
    if meta_row and meta_row["columns_json"]:
        try:
            saved_cols = json.loads(meta_row["columns_json"])
            ordered = [c for c in saved_cols if c in df.columns]
            extras = [c for c in df.columns if c not in ordered]
            if ordered:
                df = df[ordered + extras]
        except json.JSONDecodeError:
            pass

    # Restore numeric dtypes for OHLCV / macro numeric columns cleanly.
    for col in df.columns:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        if non_null.map(lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)).all():
            df[col] = pd.to_numeric(df[col], errors="coerce")

    index_name = meta_row["index_name"] if (meta_row and meta_row["index_name"]) else "Date"
    df.index.name = index_name
    return df


def get_cache_last_date(symbol_key: str) -> Optional[date]:
    """Return the most recent cached observation date for differential fetching."""
    if not symbol_key or not str(symbol_key).strip():
        return None
    key = str(symbol_key).strip()
    with _DB_LOCK:
        conn, should_close = _open_connection_locked()
        try:
            row = conn.execute(
                "SELECT last_obs_date FROM market_data_meta WHERE symbol_key = ?",
                (key,),
            ).fetchone()
            if row and row["last_obs_date"]:
                return _normalize_date(row["last_obs_date"])
            return None
        except Exception:
            return None
        finally:
            if should_close:
                conn.close()


# =============================================================================
# 2. Live Forecast Track Record («چه گفتیم / چه شد»)
# =============================================================================

def log_daily_forecast(
    metal: str,
    as_of_date: Union[date, datetime, str],
    jalali_date: str,
    ref_price: float,
    p_up: float,
    q10_pct: float,
    q50_pct: float,
    q90_pct: float,
    action_code: str,
    invalidation_price: Optional[float] = None,
    created_at: Optional[Union[datetime, str]] = None,
    overwrite: bool = False,
) -> bool:
    """Record a metal's daily forecast in the `forecasts` SQLite table.

    Enforces a unique `(metal, as_of_date)` constraint so repeated Streamlit
    reruns on the same trading day never create duplicate entries.

    Parameters
    ----------
    metal : str
        Metal identifier (e.g. ``"Gold"``, ``"Silver"``, ``"GC=F"``).
    as_of_date : date | datetime | str
        Forecast reference date (normalized to ``YYYY-MM-DD``).
    jalali_date : str
        Persian/Jalali calendar date label (e.g. ``"1405/09/27"``).
    ref_price : float
        Reference spot/futures price at forecast time.
    p_up : float
        Probability of positive return over the horizon (``0.0`` to ``1.0``).
    q10_pct, q50_pct, q90_pct : float
        Forecast return quantiles in percentage points (e.g. ``-2.5``, ``1.8``, ``6.2``).
    action_code : str
        Model action code (e.g. ``"LONG"``, ``"SHORT"``, ``"NEUTRAL"``, ``"WAIT"``).
    invalidation_price : float | None, optional
        Technical/risk invalidation price level.
    created_at : datetime | str | None, optional
        Creation timestamp (defaults to current UTC ISO-8601 timestamp).
    overwrite : bool, default False
        If False (default), preserves the first live forecast logged for
        `(metal, as_of_date)` via ``INSERT OR IGNORE``.

    Returns
    -------
    bool
        ``True`` if a row was inserted (or updated when ``overwrite=True``),
        ``False`` if an entry for `(metal, as_of_date)` already existed.
    """
    metal_clean = str(metal or "").strip()
    if not metal_clean:
        raise ValueError("metal must be a non-empty string.")

    as_of_iso = _normalize_date(as_of_date).isoformat()
    jalali_clean = str(jalali_date or "").strip()
    action_clean = str(action_code or "").strip()

    ref_p = _safe_float(ref_price)
    p_up_f = _safe_float(p_up)
    q10_f = _safe_float(q10_pct)
    q50_f = _safe_float(q50_pct)
    q90_f = _safe_float(q90_pct)
    inv_f = _safe_float(invalidation_price)

    if ref_p is None or ref_p <= 0:
        raise ValueError("ref_price must be a positive finite number.")
    if p_up_f is None or q10_f is None or q50_f is None or q90_f is None:
        raise ValueError("p_up, q10_pct, q50_pct, and q90_pct must be finite numbers.")

    if created_at is None:
        created_iso = _utc_now_iso()
    elif isinstance(created_at, datetime):
        created_iso = created_at.replace(microsecond=0).isoformat()
    else:
        created_iso = str(created_at).strip() or _utc_now_iso()

    params = (
        metal_clean,
        as_of_iso,
        jalali_clean,
        ref_p,
        p_up_f,
        q10_f,
        q50_f,
        q90_f,
        action_clean,
        inv_f,
        created_iso,
    )

    if overwrite:
        sql = """
            INSERT INTO forecasts (
                metal, as_of_date, jalali_date, ref_price, p_up,
                q10_pct, q50_pct, q90_pct, action_code, invalidation_price, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(metal, as_of_date) DO UPDATE SET
                jalali_date        = excluded.jalali_date,
                ref_price          = excluded.ref_price,
                p_up               = excluded.p_up,
                q10_pct            = excluded.q10_pct,
                q50_pct            = excluded.q50_pct,
                q90_pct            = excluded.q90_pct,
                action_code        = excluded.action_code,
                invalidation_price = excluded.invalidation_price,
                created_at         = excluded.created_at
        """
    else:
        sql = """
            INSERT OR IGNORE INTO forecasts (
                metal, as_of_date, jalali_date, ref_price, p_up,
                q10_pct, q50_pct, q90_pct, action_code, invalidation_price, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

    with _DB_LOCK:
        conn, should_close = _open_connection_locked()
        try:
            cursor = conn.execute(sql, params)
            conn.commit()
            return cursor.rowcount > 0
        finally:
            if should_close:
                conn.close()


def _extract_ohlc_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Extract normalized daily High/Low/Close DataFrame for path-invalidation evaluation."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame(columns=["High", "Low", "Close"])
    prepared, _ = _prepare_dataframe_for_cache(df)
    if prepared.empty:
        return pd.DataFrame(columns=["High", "Low", "Close"])
    lower_map = {str(col).strip().lower(): col for col in prepared.columns}
    c_col = next((lower_map[k] for k in ("close", "adj close", "adj_close", "price", "value", "last") if k in lower_map), None)
    if c_col is None:
        return pd.DataFrame(columns=["High", "Low", "Close"])
    h_col = lower_map.get("high", c_col)
    l_col = lower_map.get("low", c_col)
    out = pd.DataFrame(
        {
            "High": pd.to_numeric(prepared[h_col], errors="coerce"),
            "Low": pd.to_numeric(prepared[l_col], errors="coerce"),
            "Close": pd.to_numeric(prepared[c_col], errors="coerce"),
        },
        index=pd.to_datetime(prepared.index).normalize(),
    ).dropna(subset=["Close"])
    out["High"] = out["High"].fillna(out["Close"])
    out["Low"] = out["Low"].fillna(out["Close"])
    return out[~out.index.duplicated(keep="last")].sort_index()


def _extract_close_series(df: pd.DataFrame) -> pd.Series:
    """Extract a clean, date-indexed Close price series from an OHLCV DataFrame."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))

    prepared, _ = _prepare_dataframe_for_cache(df)
    if prepared.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))

    lower_map = {str(col).strip().lower(): col for col in prepared.columns}
    target_col = None
    for preferred in ("close", "adj close", "adj_close", "price", "value", "last"):
        if preferred in lower_map:
            target_col = lower_map[preferred]
            break

    if target_col is None:
        numeric_cols = [
            col for col in prepared.columns
            if pd.api.types.is_numeric_dtype(prepared[col])
        ]
        if not numeric_cols:
            return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
        target_col = numeric_cols[0]

    series = pd.to_numeric(prepared[target_col], errors="coerce").dropna()
    if series.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([]))

    # Normalize index to calendar dates (midnight) and keep the last bar per day.
    series.index = pd.to_datetime(series.index).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series


def _lookup_ohlcv(ohlcv_map: Dict[str, pd.DataFrame], metal: str) -> Optional[pd.DataFrame]:
    """Find a metal's DataFrame in `ohlcv_map` with case-insensitive fallback."""
    if not ohlcv_map:
        return None
    if metal in ohlcv_map:
        return ohlcv_map[metal]
    target = metal.strip().lower()
    for key, frame in ohlcv_map.items():
        if str(key).strip().lower() == target:
            return frame
    return None


def _determine_predicted_direction(p_up: float, q50_pct: float) -> Tuple[int, str]:
    """Return `(sign, label)` for model's directional call."""
    if p_up > 0.5:
        return 1, "UP"
    if p_up < 0.5:
        return -1, "DOWN"
    if q50_pct > 0:
        return 1, "UP"
    if q50_pct < 0:
        return -1, "DOWN"
    return 0, "NEUTRAL"


def get_evaluated_journal(
    ohlcv_map: Dict[str, pd.DataFrame],
    horizon_days: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate logged forecasts against realized market prices after `horizon_days`.

    Reads all rows from the `forecasts` table. For each forecast where at least
    `horizon_days` trading bars exist strictly after `as_of_date` in `ohlcv_map`,
    calculates:
      - `eval_date`: date of the `horizon_days`-th trading bar after `as_of_date`
      - `realized_price`: actual close price on `eval_date`
      - `realized_return_pct`: ``((realized_price / ref_price) - 1.0) * 100``
      - `direction_correct`: whether the realized return direction matched the forecast
      - `in_q10_q90`: whether `realized_return_pct` fell inside ``[q10_pct, q90_pct]``

    Parameters
    ----------
    ohlcv_map : Dict[str, pd.DataFrame]
        Mapping of metal key to its OHLCV DataFrame.
    horizon_days : int, default 10
        Number of trading days required after `as_of_date` to evaluate a forecast.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        ``(journal_df, summary_dict)`` where `summary_dict` contains total count,
        evaluated count, pending count, live directional hit rate, cone coverage
        rate, and per-metal breakdowns.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1.")

    with _DB_LOCK:
        conn, should_close = _open_connection_locked()
        try:
            rows = conn.execute(
                """
                SELECT
                    metal, as_of_date, jalali_date, ref_price, p_up,
                    q10_pct, q50_pct, q90_pct, action_code, invalidation_price, created_at
                FROM forecasts
                ORDER BY as_of_date DESC, metal ASC
                """
            ).fetchall()
        finally:
            if should_close:
                conn.close()

    base_columns = [
        "metal",
        "as_of_date",
        "jalali_date",
        "ref_price",
        "p_up",
        "q10_pct",
        "q50_pct",
        "q90_pct",
        "action_code",
        "invalidation_price",
        "created_at",
        "horizon_days",
        "trading_days_elapsed",
        "status",
        "eval_date",
        "realized_price",
        "realized_return_pct",
        "predicted_direction",
        "direction_correct",
        "in_q10_q90",
        "invalidation_hit",
        "abs_error_pct",
    ]

    if not rows:
        empty_summary: Dict[str, Any] = {
            "total_forecasts": 0,
            "evaluated_count": 0,
            "pending_count": 0,
            "direction_hits": 0,
            "direction_evaluable_count": 0,
            "live_hit_rate": None,
            "live_hit_rate_pct": None,
            "in_cone_count": 0,
            "in_cone_rate": None,
            "in_cone_rate_pct": None,
            "invalidation_breach_count": 0,
            "avg_realized_return_pct": None,
            "mae_q50_pct": None,
            "horizon_days": horizon_days,
            "by_metal": {},
        }
        return pd.DataFrame(columns=base_columns), empty_summary

    # Pre-extract OHLC bars per metal once for performance & path invalidation check.
    close_series_cache: Dict[str, pd.Series] = {}
    ohlc_bars_cache: Dict[str, pd.DataFrame] = {}
    evaluated_records: List[Dict[str, Any]] = []

    for row in rows:
        metal = str(row["metal"])
        as_of_str = str(row["as_of_date"])
        as_of_ts = pd.Timestamp(_normalize_date(as_of_str))
        ref_price = float(row["ref_price"])
        p_up = float(row["p_up"])
        q10_pct = float(row["q10_pct"])
        q50_pct = float(row["q50_pct"])
        q90_pct = float(row["q90_pct"])

        pred_sign, pred_label = _determine_predicted_direction(p_up, q50_pct)

        if metal not in close_series_cache:
            raw_df = _lookup_ohlcv(ohlcv_map, metal)
            close_series_cache[metal] = (
                _extract_close_series(raw_df)
                if raw_df is not None
                else pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
            )
            ohlc_bars_cache[metal] = (
                _extract_ohlc_bars(raw_df)
                if raw_df is not None
                else pd.DataFrame(columns=["High", "Low", "Close"])
            )
        close_series = close_series_cache[metal]
        ohlc_bars = ohlc_bars_cache[metal]

        if close_series.empty:
            future_bars = close_series
        else:
            future_bars = close_series.loc[close_series.index > as_of_ts]
        trading_days_elapsed = int(len(future_bars))

        eval_date_str: Optional[str] = None
        realized_price: Optional[float] = None
        realized_return_pct: Optional[float] = None
        direction_correct: Optional[bool] = None
        in_q10_q90: Optional[bool] = None
        invalidation_hit: Optional[bool] = None
        abs_error_pct: Optional[float] = None
        status = "pending"

        if trading_days_elapsed >= horizon_days and ref_price > 0:
            target_ts = future_bars.index[horizon_days - 1]
            target_price = _safe_float(future_bars.iloc[horizon_days - 1])
            if target_price is not None and target_price > 0:
                status = "evaluated"
                eval_date_str = pd.Timestamp(target_ts).strftime("%Y-%m-%d")
                realized_price = round(target_price, 6)
                ret_pct = ((target_price / ref_price) - 1.0) * 100.0
                realized_return_pct = round(ret_pct, 4)

                actual_sign = 1 if ret_pct > 0 else (-1 if ret_pct < 0 else 0)
                if pred_sign != 0:
                    direction_correct = bool(actual_sign == pred_sign)
                else:
                    direction_correct = None

                lo_q = min(q10_pct, q90_pct)
                hi_q = max(q10_pct, q90_pct)
                in_q10_q90 = bool(lo_q <= ret_pct <= hi_q)
                abs_error_pct = round(abs(ret_pct - q50_pct), 4)

                # Path invalidation audit over the 10-day holding window
                inv_px = _safe_float(row["invalidation_price"])
                if inv_px is not None and inv_px > 0 and not ohlc_bars.empty:
                    win_bars = ohlc_bars.loc[ohlc_bars.index > as_of_ts].iloc[:horizon_days]
                    if not win_bars.empty:
                        if inv_px < ref_price:
                            invalidation_hit = bool(float(win_bars["Low"].min()) <= inv_px)
                        else:
                            invalidation_hit = bool(float(win_bars["High"].max()) >= inv_px)

        evaluated_records.append(
            {
                "metal": metal,
                "as_of_date": as_of_str,
                "jalali_date": row["jalali_date"],
                "ref_price": ref_price,
                "p_up": p_up,
                "q10_pct": q10_pct,
                "q50_pct": q50_pct,
                "q90_pct": q90_pct,
                "action_code": row["action_code"],
                "invalidation_price": row["invalidation_price"],
                "created_at": row["created_at"],
                "horizon_days": horizon_days,
                "trading_days_elapsed": trading_days_elapsed,
                "status": status,
                "eval_date": eval_date_str,
                "realized_price": realized_price,
                "realized_return_pct": realized_return_pct,
                "predicted_direction": pred_label,
                "direction_correct": direction_correct,
                "in_q10_q90": in_q10_q90,
                "invalidation_hit": invalidation_hit,
                "abs_error_pct": abs_error_pct,
            }
        )

    journal_df = pd.DataFrame(evaluated_records, columns=base_columns)

    total_forecasts = len(journal_df)
    eval_df = journal_df.loc[journal_df["status"] == "evaluated"]
    evaluated_count = len(eval_df)
    pending_count = total_forecasts - evaluated_count

    dir_valid = eval_df["direction_correct"].dropna()
    direction_evaluable_count = int(len(dir_valid))
    direction_hits = int(dir_valid.astype(bool).sum()) if direction_evaluable_count > 0 else 0
    live_hit_rate = (
        round(direction_hits / direction_evaluable_count, 4)
        if direction_evaluable_count > 0
        else None
    )
    live_hit_rate_pct = (
        round(live_hit_rate * 100.0, 2) if live_hit_rate is not None else None
    )

    cone_valid = eval_df["in_q10_q90"].dropna()
    in_cone_count = int(cone_valid.astype(bool).sum()) if len(cone_valid) > 0 else 0
    in_cone_rate = (
        round(in_cone_count / len(cone_valid), 4) if len(cone_valid) > 0 else None
    )
    in_cone_rate_pct = (
        round(in_cone_rate * 100.0, 2) if in_cone_rate is not None else None
    )

    avg_realized_return_pct = (
        round(float(eval_df["realized_return_pct"].dropna().mean()), 4)
        if evaluated_count > 0
        else None
    )
    mae_q50_pct = (
        round(float(eval_df["abs_error_pct"].dropna().mean()), 4)
        if evaluated_count > 0
        else None
    )

    by_metal: Dict[str, Dict[str, Any]] = {}
    for metal_name, group in journal_df.groupby("metal", sort=True):
        m_eval = group.loc[group["status"] == "evaluated"]
        m_dir = m_eval["direction_correct"].dropna()
        m_cone = m_eval["in_q10_q90"].dropna()
        m_hit_pct = (
            round(float(m_dir.astype(bool).mean()) * 100.0, 2) if len(m_dir) > 0 else None
        )
        m_cone_pct = (
            round(float(m_cone.astype(bool).mean()) * 100.0, 2) if len(m_cone) > 0 else None
        )
        by_metal[str(metal_name)] = {
            "total": int(len(group)),
            "evaluated": int(len(m_eval)),
            "pending": int(len(group) - len(m_eval)),
            "hit_rate_pct": m_hit_pct,
            "in_cone_rate_pct": m_cone_pct,
        }

    summary: Dict[str, Any] = {
        "total_forecasts": total_forecasts,
        "evaluated_count": evaluated_count,
        "pending_count": pending_count,
        "direction_hits": direction_hits,
        "direction_evaluable_count": direction_evaluable_count,
        "live_hit_rate": live_hit_rate,
        "live_hit_rate_pct": live_hit_rate_pct,
        "in_cone_count": in_cone_count,
        "in_cone_rate": in_cone_rate,
        "in_cone_rate_pct": in_cone_rate_pct,
        "invalidation_breach_count": int(eval_df["invalidation_hit"].dropna().astype(bool).sum()) if evaluated_count > 0 else 0,
        "avg_realized_return_pct": avg_realized_return_pct,
        "mae_q50_pct": mae_q50_pct,
        "horizon_days": horizon_days,
        "by_metal": by_metal,
    }

    return journal_df, summary


# =============================================================================
# 3. Macro Event Guard (FOMC, US NFP, US CPI — 2025..2027)
# =============================================================================

# Structured FOMC policy decision dates (Day 2 / Wednesday of each 2-day meeting).
# `has_sep=True` marks meetings accompanied by the Summary of Economic Projections
# (Dot Plot), which historically carry elevated metals/USD volatility.
FOMC_MEETING_DATES: Dict[int, List[Dict[str, Any]]] = {
    2025: [
        {"date": date(2025, 1, 29), "has_sep": False},
        {"date": date(2025, 3, 19), "has_sep": True},
        {"date": date(2025, 5, 7), "has_sep": False},
        {"date": date(2025, 6, 18), "has_sep": True},
        {"date": date(2025, 7, 30), "has_sep": False},
        {"date": date(2025, 9, 17), "has_sep": True},
        {"date": date(2025, 10, 29), "has_sep": False},
        {"date": date(2025, 12, 10), "has_sep": True},
    ],
    2026: [
        {"date": date(2026, 1, 28), "has_sep": False},
        {"date": date(2026, 3, 18), "has_sep": True},
        {"date": date(2026, 4, 29), "has_sep": False},
        {"date": date(2026, 6, 17), "has_sep": True},
        {"date": date(2026, 7, 29), "has_sep": False},
        {"date": date(2026, 9, 16), "has_sep": True},
        {"date": date(2026, 10, 28), "has_sep": False},
        {"date": date(2026, 12, 9), "has_sep": True},
    ],
    2027: [
        {"date": date(2027, 1, 27), "has_sep": False},
        {"date": date(2027, 3, 17), "has_sep": True},
        {"date": date(2027, 4, 28), "has_sep": False},
        {"date": date(2027, 6, 16), "has_sep": True},
        {"date": date(2027, 7, 28), "has_sep": False},
        {"date": date(2027, 9, 22), "has_sep": True},
        {"date": date(2027, 11, 3), "has_sep": False},
        {"date": date(2027, 12, 15), "has_sep": True},
    ],
}

SUPPORTED_MACRO_YEARS = (2025, 2026, 2027)


def _estimate_us_nfp_date(year: int, month: int) -> date:
    """Compute estimated US Non-Farm Payrolls (NFP) date: first Friday of the month.

    Applies two well-known BLS holiday adjustments:
      - If Jan 1 is a Friday (New Year's Day), NFP shifts to the second Friday (Jan 8).
      - If Jul 4 is a Friday (Independence Day), NFP shifts to Thursday Jul 3.
    """
    first_day = date(year, month, 1)
    # Python weekday(): Monday=0 ... Friday=4 ... Sunday=6
    days_until_friday = (4 - first_day.weekday()) % 7
    nfp_date = first_day + timedelta(days=days_until_friday)

    if month == 1 and nfp_date.day == 1:
        nfp_date = nfp_date + timedelta(days=7)
    elif month == 7 and nfp_date.day == 4:
        nfp_date = nfp_date - timedelta(days=1)

    return nfp_date


def _estimate_us_cpi_date(year: int, month: int) -> date:
    """Compute estimated US CPI release date (mid-month, Tue/Wed/Thu around 12th–14th).

    BLS releases CPI around the 10th–15th of each month, almost exclusively on
    Tuesday, Wednesday, or Thursday. Anchoring on the 12th and rolling off
    weekends/Mondays yields a consistent, maintainable mid-month estimate.
    """
    anchor = date(year, month, 12)
    wd = anchor.weekday()
    if wd == 0:      # Monday -> Tuesday the 13th
        return anchor + timedelta(days=1)
    if wd == 4:      # Friday -> Thursday the 11th
        return anchor - timedelta(days=1)
    if wd == 5:      # Saturday -> Tuesday the 15th
        return anchor + timedelta(days=3)
    if wd == 6:      # Sunday -> Tuesday the 14th
        return anchor + timedelta(days=2)
    return anchor


def _build_macro_calendar_for_years(years: List[int]) -> List[Dict[str, Any]]:
    """Generate sorted list of FOMC, estimated US NFP, and estimated US CPI events."""
    events: List[Dict[str, Any]] = []

    for year in sorted(set(years)):
        if year not in SUPPORTED_MACRO_YEARS:
            continue

        # 1. FOMC meetings from structured table
        for item in FOMC_MEETING_DATES.get(year, []):
            ev_date: date = item["date"]
            has_sep = bool(item.get("has_sep", False))
            events.append(
                {
                    "date": ev_date,
                    "code": "FOMC",
                    "name": "FOMC Rate Decision (SEP)" if has_sep else "FOMC Rate Decision",
                    "name_fa": "نشست نرخ بهره فدرال رزرو (FOMC + نمودار نقطه‌ای)"
                    if has_sep
                    else "نشست نرخ بهره فدرال رزرو (FOMC)",
                    "impact": "high",
                    "is_fomc": True,
                    "has_sep": has_sep,
                    "is_estimated": False,
                }
            )

        # 2. Monthly estimated US NFP & US CPI
        for month in range(1, 13):
            month_name = calendar.month_abbr[month]
            nfp_date = _estimate_us_nfp_date(year, month)
            events.append(
                {
                    "date": nfp_date,
                    "code": "US_NFP",
                    "name": f"US Non-Farm Payrolls ({month_name} Est.)",
                    "name_fa": f"گزارش اشتغال آمریکا (US NFP - تخمینی {month_name})",
                    "impact": "high",
                    "is_fomc": False,
                    "has_sep": False,
                    "is_estimated": True,
                }
            )

            cpi_date = _estimate_us_cpi_date(year, month)
            events.append(
                {
                    "date": cpi_date,
                    "code": "US_CPI",
                    "name": f"US CPI Inflation ({month_name} Est.)",
                    "name_fa": f"گزارش تورم مصرف‌کننده آمریکا (US CPI - تخمینی {month_name})",
                    "impact": "high",
                    "is_fomc": False,
                    "has_sep": False,
                    "is_estimated": True,
                }
            )

    events.sort(key=lambda e: (e["date"], 0 if e["is_fomc"] else 1, e["code"]))
    return events


def get_upcoming_macro_events(
    ref_date: Union[date, datetime, str],
    window_days: int = 14,
) -> Dict[str, Any]:
    """Identify upcoming high-impact US macro events and volatility cone multiplier.

    Scans `[ref_date, ref_date + window_days]` across FOMC meetings (2025–2027),
    estimated US NFP releases (first Friday of each month), and estimated US CPI
    releases (mid-month).

    Risk escalation logic:
      - ``"high"`` (``cone_multiplier = 1.25``): At least one FOMC meeting OR
        more than one high-impact event within `window_days`.
      - ``"elevated"`` (``cone_multiplier = 1.12``): Exactly one non-FOMC
        high-impact event (NFP or CPI) within `window_days`.
      - ``"low"`` (``cone_multiplier = 1.0``): No scheduled high-impact events
        within `window_days`.

    Parameters
    ----------
    ref_date : date | datetime | str
        Reference date for the lookahead window.
    window_days : int, default 14
        Forward calendar-day lookahead horizon.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing ``events``, ``event_risk_level``,
        ``cone_multiplier``, and ``summary_fa`` (plus ``ref_date`` and ``window_days``).
    """
    if window_days < 0:
        raise ValueError("window_days must be >= 0.")

    start_date = _normalize_date(ref_date)
    end_date = start_date + timedelta(days=window_days)

    candidate_years = list(range(start_date.year, end_date.year + 1))
    all_events = _build_macro_calendar_for_years(candidate_years)

    upcoming: List[Dict[str, Any]] = []
    for ev in all_events:
        ev_date: date = ev["date"]
        if start_date <= ev_date <= end_date:
            days_ahead = (ev_date - start_date).days
            upcoming.append(
                {
                    "date": ev_date.isoformat(),
                    "days_ahead": days_ahead,
                    "code": ev["code"],
                    "name": ev["name"],
                    "name_fa": ev["name_fa"],
                    "impact": ev["impact"],
                    "is_fomc": ev["is_fomc"],
                    "has_sep": ev["has_sep"],
                    "is_estimated": ev["is_estimated"],
                }
            )

    high_impact_events = [e for e in upcoming if e["impact"] == "high"]
    has_fomc = any(e["is_fomc"] for e in high_impact_events)
    high_count = len(high_impact_events)

    if has_fomc or high_count > 1:
        event_risk_level = "high"
        cone_multiplier = 1.25
    elif high_count == 1:
        event_risk_level = "elevated"
        cone_multiplier = 1.12
    else:
        event_risk_level = "low"
        cone_multiplier = 1.0

    # Build concise, actionable Persian summary
    if event_risk_level == "low":
        summary_fa = (
            f"ریسک تقویمی کلان پایین (ضریب مخروط 1.00x): "
            f"در {window_days} روز آینده رویداد کلیدی FOMC، NFP یا CPI ثبت نشده است."
        )
    else:
        risk_label_fa = "بالا" if event_risk_level == "high" else "متوسط رو به بالا"
        event_parts: List[str] = []
        for ev in high_impact_events:
            if ev["days_ahead"] == 0:
                timing = "امروز"
            elif ev["days_ahead"] == 1:
                timing = "فردا"
            else:
                timing = f"{ev['days_ahead']} روز دیگر"
            event_parts.append(f"{ev['name_fa']} ({ev['date']}، {timing})")

        joined_events = "؛ ".join(event_parts)
        summary_fa = (
            f"ریسک تقویمی کلان {risk_label_fa} (ضریب پهن‌شدن مخروط {cone_multiplier:.2f}x): "
            f"{high_count} رویداد سطح بالا در {window_days} روز آینده — {joined_events}."
        )

    return {
        "ref_date": start_date.isoformat(),
        "window_days": window_days,
        "events": upcoming,
        "event_risk_level": event_risk_level,
        "cone_multiplier": cone_multiplier,
        "summary_fa": summary_fa,
    }


# =============================================================================
# 4. Pre-Computed Walk-Forward Confidence Lookup Persistence (Zero Runtime Penalty)
# =============================================================================

def save_wf_lookup_cache(metal: str, cache_key: str, payload: Dict[str, Any]) -> None:
    """Persist a metal's pre-computed Walk-Forward empirical confidence lookup table in SQLite."""
    m_clean = str(metal or "").strip().lower()
    k_clean = str(cache_key or "").strip()
    if not m_clean or not k_clean or not isinstance(payload, dict):
        return
    try:
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
    except Exception:
        return
    now_iso = _utc_now_iso()
    with _DB_LOCK:
        conn, should_close = _open_connection_locked()
        try:
            conn.execute(
                """
                INSERT INTO wf_confidence_cache (metal, cache_key, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(metal, cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at   = excluded.updated_at
                """,
                (m_clean, k_clean, serialized, now_iso),
            )
            conn.commit()
        except Exception:
            pass
        finally:
            if should_close:
                conn.close()


def load_wf_lookup_cache(metal: str, cache_key: str) -> Optional[Dict[str, Any]]:
    """Load a metal's pre-computed Walk-Forward empirical confidence lookup table if available."""
    m_clean = str(metal or "").strip().lower()
    k_clean = str(cache_key or "").strip()
    if not m_clean or not k_clean:
        return None
    with _DB_LOCK:
        conn, should_close = _open_connection_locked()
        try:
            row = conn.execute(
                """
                SELECT payload_json
                FROM wf_confidence_cache
                WHERE metal = ? AND cache_key = ?
                """,
                (m_clean, k_clean),
            ).fetchone()
            if row and row["payload_json"]:
                data = json.loads(row["payload_json"])
                return data if isinstance(data, dict) else None
            return None
        except Exception:
            return None
        finally:
            if should_close:
                conn.close()
