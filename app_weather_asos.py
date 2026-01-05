# app_weather_asos.py
# Streamlit app to download hourly ASOS weather data from Iowa State Mesonet (IEM),
# download the FULL user-selected date range (end date inclusive),
# fill ALL missing values (including 'M') via time interpolation, and export CSV.
#
# Focus variables:
#   tmpc (°C), dwpc (°C), relh (%), drct (deg), sknt (knots) -> exported as 'sped' by default
#
# Data source:
#   https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py
#
# IMPORTANT:
#   IEM date ranges are: start inclusive, end exclusive.
#   So to include a user-selected end_date (inclusive), we request end_date + 1 day (exclusive).

import io
import re
import time
from datetime import date, timedelta
from typing import Dict, List, Tuple

import httpx
import numpy as np
import pandas as pd
import streamlit as st

IEM_ASOS_ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_GEOJSON_ENDPOINT = "https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"

# Variables we care about (IEM field names)
CORE_FIELDS = ["tmpc", "dwpc", "relh", "drct", "sknt"]


# -----------------------------
# Helpers
# -----------------------------
def _as_date(d: date) -> Tuple[int, int, int]:
    return d.year, d.month, d.day


def _safe_station_id(s: str) -> str:
    s = (s or "").strip().upper()
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def fetch_network_geojson(network: str) -> Dict:
    url = IEM_GEOJSON_ENDPOINT.format(network=network)
    r = httpx.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def search_stations(geojson: Dict, query: str, limit: int = 50) -> pd.DataFrame:
    q = (query or "").strip().lower()
    rows = []
    for f in geojson.get("features", []):
        props = f.get("properties", {})
        sid = (f.get("id") or "").upper()
        name = (props.get("sname") or props.get("name") or "").strip()
        state = (props.get("state") or "").strip()
        country = (props.get("country") or "").strip()
        archive_begin = props.get("archive_begin")
        archive_end = props.get("archive_end")
        if q and (q not in sid.lower()) and (q not in name.lower()):
            continue
        rows.append(
            {
                "station": sid,
                "name": name,
                "state": state,
                "country": country,
                "archive_begin": archive_begin,
                "archive_end": archive_end,
            }
        )
        if len(rows) >= limit:
            break
    return pd.DataFrame(rows)


def build_asos_request_exclusive_end(
    station: str,
    start_inclusive: date,
    end_exclusive: date,
    tz: str,
    report_type: str,
    data_fields: List[str],
    missing: str = "M",
    trace: str = "T",
    latlon: str = "no",
    elev: str = "no",
    format_: str = "onlycomma",
    direct: str = "yes",
) -> str:
    """
    Build request where:
      - start_inclusive is included
      - end_exclusive is excluded (IEM convention)
    """
    y1, m1, d1 = _as_date(start_inclusive)
    y2, m2, d2 = _as_date(end_exclusive)
    data_params = "&".join([f"data={d}" for d in data_fields])

    url = (
        f"{IEM_ASOS_ENDPOINT}?"
        f"station={station}&{data_params}"
        f"&year1={y1}&month1={m1}&day1={d1}"
        f"&year2={y2}&month2={m2}&day2={d2}"
        f"&tz={tz}&format={format_}&latlon={latlon}&elev={elev}"
        f"&missing={missing}&trace={trace}&direct={direct}"
        f"&report_type={report_type}"
    )
    return url


def download_asos_csv(url: str, retries: int = 5, base_sleep: float = 1.0) -> str:
    """
    Download CSV with simple retry/backoff for transient 503/timeouts.
    """
    last_err = None
    for attempt in range(retries):
        try:
            r = httpx.get(url, timeout=300)
            r.raise_for_status()
            return r.text
        except Exception as e:
            last_err = e
            # exponential backoff + small jitter
            sleep_s = base_sleep * (2**attempt) + (0.1 * attempt)
            time.sleep(min(sleep_s, 10.0))
    raise RuntimeError(f"Failed after {retries} retries. Last error: {last_err}")


def parse_asos_csv(text: str) -> pd.DataFrame:
    """
    Read IEM CSV. Convert 'M' to NaN and coerce numeric columns.
    """
    df = pd.read_csv(
        io.StringIO(text),
        na_values=["M"],  # turn missing marker into NaN
        keep_default_na=True,
    )

    # Parse time index
    if "valid" in df.columns:
        df["valid"] = pd.to_datetime(df["valid"], errors="coerce", utc=True)
        df = df.dropna(subset=["valid"]).set_index("valid").sort_index()

    # Coerce core fields to numeric if present
    for c in CORE_FIELDS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def to_hourly(df: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    """
    Resample to 1H. For numeric columns, uses mean/first/last.
    Non-numeric columns kept by first observation in the hour.
    """
    if df.empty:
        return df

    numeric = df.select_dtypes(include=[np.number])
    nonnum = df.select_dtypes(exclude=[np.number])

    if how == "first":
        out_num = numeric.resample("1H").first()
    elif how == "last":
        out_num = numeric.resample("1H").last()
    else:
        out_num = numeric.resample("1H").mean()

    if nonnum.empty:
        return out_num

    out_non = nonnum.resample("1H").first()
    return out_num.join(out_non, how="left")


def interpolate_all_missing(df: pd.DataFrame, do_ffill_bfill: bool = True) -> pd.DataFrame:
    """
    Fill ALL missing values in numeric columns via time interpolation.
    Then optionally forward/back fill any remaining NaNs.
    """
    if df.empty:
        return df

    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns

    # Interpolate across entire timeline (no gap limit), including ends
    out[num_cols] = out[num_cols].interpolate(
        method="time", limit=None, limit_direction="both"
    )

    if do_ffill_bfill:
        # If any NaNs remain (e.g., columns fully missing), try ffill/bfill
        out[num_cols] = out[num_cols].ffill().bfill()

    return out


def rename_speed(df: pd.DataFrame, speed_out_name: str = "sped") -> pd.DataFrame:
    """
    IEM uses sknt for wind speed (knots). Export as 'sped' (user's preferred name),
    leaving units unchanged unless you add a conversion.
    """
    out = df.copy()
    if "sknt" in out.columns and speed_out_name not in out.columns:
        out = out.rename(columns={"sknt": speed_out_name})
    return out


def make_download_csv(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=True)
    return buf.getvalue().encode("utf-8")


def daterange_chunks_exclusive(start_inclusive: date, end_exclusive: date, chunk_days: int):
    """
    Yield (chunk_start_inclusive, chunk_end_exclusive) covering [start_inclusive, end_exclusive).
    """
    cur = start_inclusive
    while cur < end_exclusive:
        nxt = min(cur + timedelta(days=chunk_days), end_exclusive)
        yield cur, nxt
        cur = nxt


def download_range_chunked(
    station: str,
    start_inclusive: date,
    end_inclusive: date,
    tz_q: str,
    report_type_val: str,
    data_fields: List[str],
    chunk_days: int = 90,
):
    """
    Download full range where user chooses end_inclusive.
    Internally converts to end_exclusive = end_inclusive + 1 day (IEM convention),
    then downloads in chunks and concatenates.
    """
    end_exclusive = end_inclusive + timedelta(days=1)
    dfs = []
    urls = []

    for s, e in daterange_chunks_exclusive(start_inclusive, end_exclusive, chunk_days):
        url = build_asos_request_exclusive_end(
            station=station,
            start_inclusive=s,
            end_exclusive=e,
            tz=tz_q,
            report_type=report_type_val,
            data_fields=data_fields,
            missing="M",
        )
        urls.append(url)
        text = download_asos_csv(url)
        df = parse_asos_csv(text)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        return pd.DataFrame(), urls

    out = pd.concat(dfs, axis=0).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out, urls


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Hourly Weather Downloader (ASOS/IEM)", layout="wide")

st.title("Hourly Weather Data Downloader (ASOS / IEM)")
st.caption("Downloads tmpc, dwpc, relh, drct, sped; fills missing ('M') by interpolation; exports CSV.")

with st.sidebar:
    st.header("Station")
    network = st.selectbox(
        "Network (for station search)",
        options=["ASOS", "AWOS", "AZOS", "CAOS", "IAOS", "MNOS", "TXOS", "NYOS"],
        index=0,
        help="This only affects the station lookup table. Download works for any station ID supported by IEM.",
    )
    search_q = st.text_input("Search station by ID or name (optional)")
    station_id = st.text_input("Station ID (required)", placeholder="e.g., KDSM, KLAX, EGLL")

    st.divider()
    st.header("Date range (UTC)")
    c1, c2 = st.columns(2)
    with c1:
        start_date = st.date_input("Start date", value=date(2024, 1, 1))
    with c2:
        end_date = st.date_input("End date (inclusive)", value=date.today())

    st.divider()
    st.header("Download robustness")
    chunk_days = st.number_input(
        "Chunk size (days) for downloading large ranges",
        min_value=7,
        max_value=365,
        value=90,
        step=1,
        help="Large ranges are downloaded in chunks then combined.",
    )

    st.divider()
    st.header("Processing")
    agg = st.selectbox("Hourly aggregation", ["mean", "first", "last"], index=0)
    do_ff = st.checkbox("Forward/back-fill any remaining NaNs", value=True)
    tz = st.selectbox("Timezone for query", ["Etc/UTC"], index=0)  # keep UTC for clean hourly
    tz_q = tz.replace("/", "%2F")
    report_type_val = "3"  # METAR

    st.divider()
    run = st.button("⬇️ Download & Process", use_container_width=True)

# Station search results
if search_q:
    try:
        geo = fetch_network_geojson(network)
        matches = search_stations(geo, search_q)
        if not matches.empty:
            st.markdown("### Station search results")
            st.dataframe(matches, use_container_width=True)
            st.info("Tip: copy a station code from the table into the Station ID box.")
        else:
            st.info("No matches found in this network. Try a different network or search term.")
    except Exception as e:
        st.warning(f"Could not load station metadata for {network}: {e}")

if not run:
    st.stop()

# Validate
if start_date > end_date:
    st.error("Start date must be <= end date.")
    st.stop()

station = _safe_station_id(station_id)
if not station:
    st.error("Please enter a Station ID (e.g., KDSM).")
    st.stop()

# Download (chunked) — NOTE: end_date is treated as inclusive for the user
with st.spinner("Requesting data from IEM (chunked if needed)..."):
    try:
        df_raw, urls = download_range_chunked(
            station=station,
            start_inclusive=start_date,
            end_inclusive=end_date,
            tz_q=tz_q,
            report_type_val=report_type_val,
            data_fields=CORE_FIELDS,
            chunk_days=int(chunk_days),
        )
    except Exception as e:
        st.error(f"Download failed: {e}")
        st.stop()

if df_raw.empty:
    st.warning("No data returned for this station/date range.")
    st.stop()

# Keep only core fields (plus station if present)
keep_cols = [c for c in ["station"] + CORE_FIELDS if c in df_raw.columns]
df_raw = df_raw[keep_cols]

st.markdown("## Raw data (preview)")
st.write(f"Rows: **{len(df_raw):,}** | Columns: **{len(df_raw.columns)}**")
st.dataframe(df_raw.head(50), use_container_width=True)

# Hourly + interpolate
with st.spinner("Resampling to hourly and filling missing values by interpolation..."):
    df_hourly = to_hourly(df_raw, how=agg)

    # Ensure continuous hourly index over the full requested span (end_date inclusive)
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23)
    hourly_index = pd.date_range(start=start_ts, end=end_ts, freq="1H")
    df_hourly = df_hourly.reindex(hourly_index)

    df_hourly = interpolate_all_missing(df_hourly, do_ffill_bfill=do_ff)

    # Rename sknt -> sped per your preference
    df_hourly = rename_speed(df_hourly, speed_out_name="sped")

st.markdown("## Hourly data (preview)")
st.write(f"Rows: **{len(df_hourly):,}** | Span: **{df_hourly.index.min()} → {df_hourly.index.max()}**")
st.dataframe(df_hourly.head(50), use_container_width=True)

# Quick plot
st.markdown("## Quick plot")
num_cols = df_hourly.select_dtypes(include=[np.number]).columns.tolist()
if num_cols:
    pick = st.selectbox("Choose a column to plot", options=num_cols, index=0)
    st.line_chart(df_hourly[[pick]], use_container_width=True)

# Download
csv_bytes = make_download_csv(df_hourly)
fname = f"{station}_{start_date.isoformat()}_{end_date.isoformat()}_hourly_filled.csv"
st.download_button(
    "💾 Download hourly CSV (filled)",
    data=csv_bytes,
    file_name=fname,
    mime="text/csv",
    use_container_width=True,
)

with st.expander("Show request URL(s) (debug)"):
    for u in urls:
        st.code(u, language="text")
