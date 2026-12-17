import os
from pathlib import Path
from datetime import date
import pandas as pd
import streamlit as st
from engine import normalize_result_columns, scan_fixtures

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
st.set_page_config(page_title="Draw Prediction Engine", page_icon="⚽", layout="wide")
st.title("⚽ Draw Prediction Engine")
st.caption("A draw-first statistical screening dashboard — probabilities are estimates, not guarantees.")

with st.sidebar:
    st.header("Screening settings")
    min_draw = st.slider("Minimum draw probability (%)", 20, 50, 33, 1) / 100
    st.caption("Use this as a shortlist threshold, not a betting guarantee.")
    st.divider()
    st.markdown("**Data requirements**")
    st.write("Upload historical results and upcoming fixtures. The engine supports Football-Data-style CSV files.")


st.subheader("1. Upload data")
c1, c2 = st.columns(2)

with c1:
    hist_files = st.file_uploader(
        "Historical results CSV (select multiple leagues)",
        type=["csv"],
        accept_multiple_files=True,
        key="hist_multi"
    )

with c2:
    fix_file = st.file_uploader(
        "Upcoming fixtures CSV",
        type=["csv"],
        key="fix"
    )

if hist_files:
    try:
        history_frames = []
        for uploaded_file in hist_files:
            uploaded_file.seek(0)
            history_frames.append(pd.read_csv(uploaded_file))

        history_raw = pd.concat(
            history_frames,
            ignore_index=True,
            sort=False
        )

        before = len(history_raw)
        history_raw = history_raw.drop_duplicates()
        removed = before - len(history_raw)

        st.success(
            f"Loaded {len(hist_files)} historical CSV files "
            f"containing {len(history_raw)} matches. "
            f"Removed {removed} exact duplicate rows."
        )

    except Exception as e:
        st.error(f"Could not combine historical CSV files: {e}")
        history_raw = None

elif (DATA/"historical_results.csv").exists():
    history_raw = pd.read_csv(DATA/"historical_results.csv")
else:
    history_raw = None


if fix_file:
    fixtures = pd.read_csv(fix_file)
elif (DATA/"upcoming_fixtures.csv").exists():
    fixtures = pd.read_csv(DATA/"upcoming_fixtures.csv")
else:
    fixtures = None

if history_raw is None:
    st.info("Upload historical results to begin. You need at least 30 matches; 500+ across the target leagues is preferable.")
    st.markdown("Historical CSV columns: `Date, HomeTeam, AwayTeam, FTHG, FTAG`. Football-Data.co.uk CSV files are supported.")
    st.stop()

try:
    history = normalize_result_columns(history_raw)
except Exception as e:
    st.error(f"Could not read historical results: {e}")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Historical matches loaded", f"{len(history):,}")
m2.metric("Teams represented", f"{len(set(history.HomeTeam) | set(history.AwayTeam)):,}")
m3.metric("Latest result date", str(history.Date.max().date()) if len(history) else "N/A")

if fixtures is None:
    st.warning("Upload upcoming fixtures CSV to generate predictions.")
    st.markdown("Fixture CSV columns: `Date, Competition, HomeTeam, AwayTeam`. Date and Competition are optional.")
    st.stop()

try:
    result = scan_fixtures(history, fixtures, min_draw)
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

st.subheader("2. Ranked draw shortlist")
shortlist = result[result["Draw%"] >= min_draw]
k1,k2,k3 = st.columns(3)
k1.metric("Fixtures screened", len(result))
k2.metric("Draw shortlist", len(shortlist))
k3.metric("Highest draw estimate", f'{result["Draw%"].max():.1f}%' if len(result) else "N/A")

if len(shortlist):
    st.dataframe(shortlist, use_container_width=True, hide_index=True)
else:
    st.warning("No fixtures meet the selected draw threshold. Do not lower the threshold just to force selections.")

with st.expander("Show all screened fixtures"):
    st.dataframe(result, use_container_width=True, hide_index=True)

csv = result.to_csv(index=False).encode("utf-8")
st.download_button("Download full prediction report (CSV)", csv, file_name=f"draw_scan_{date.today().isoformat()}.csv", mime="text/csv")

st.subheader("3. Model notes")
st.write("""
- The first version estimates goal rates from historical home/away scoring and conceding rates, then calculates a Poisson score matrix.
- An Elo rating component is blended in as a secondary team-strength signal.
- Draw probability is the sum of all equal-score probabilities (0-0, 1-1, 2-2, and so on).
- This is a baseline model, not a trained or independently validated production model. It does not yet include injuries, confirmed lineups, xG feeds, or live bookmaker odds.
- For best results, train and test separately by competition and season; do not mix unrelated leagues without league adjustment.
""")
