"""Module 7 dashboard. Reads the files written by scripts/monitor.py."""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from valuation.config import MODELS, REPORTS
from valuation.monitoring import TRIGGERS

BLUE, RED, GREY = "#257de0", "#ec4647", "#9c9c9c"
FOLDER = REPORTS / "monitoring"
NAMES = {"actual": "Actual 2010 sales", "price_jump": "Simulated: market jump",
         "new_segment": "Simulated: new segment", "unit_bug": "Simulated: unit error"}
BOX = {"OK": st.success, "WATCH": st.warning, "RETRAIN": st.error, "DATA ISSUE": st.error}

st.set_page_config(page_title="Model monitoring", layout="wide")
st.title("Model monitoring")

if not (FOLDER / "status.json").exists():
    st.warning("No monitoring results yet. Run: python scripts/monitor.py --scenario all")
    st.stop()

status = {s["scenario"]: s for s in json.loads((FOLDER / "status.json").read_text())}
card = json.loads((MODELS / "model_card.json").read_text())
name = st.radio("Data stream", list(status), format_func=lambda k: NAMES.get(k, k), horizontal=True)
s = status[name]
errors = pd.read_csv(FOLDER / f"rolling_{name}.csv", parse_dates=["until"])
drift = pd.read_csv(FOLDER / f"drift_{name}.csv")
base = card["test"]["MAPE"]

BOX[s["status"]](f"**{s['status']}**: {s['description']}.")
for reason in s["reasons"]:
    st.write("- " + reason)

a, b, c, d = st.columns(4)
a.metric("MAPE, last 50 sales", f"{s['MAPE']:.1%}", f"{(s['MAPE'] - base) * 100:+.1f} pp vs test", delta_color="inverse")
b.metric("Median bias", f"{s['median_bias']:+.1%}")
c.metric("Sales inside 90 % range", f"{s['coverage_90']:.0%}")
d.metric("Features drifted", f"{s['drift_share']:.0%}")


def line(col, title, limits, fmt):
    y = alt.Y(f"{col}:Q", title=None, axis=alt.Axis(format=fmt), scale=alt.Scale(zero=False))
    x = alt.X("until:T", title="Window ending")
    tip = [alt.Tooltip("until:T", title="Until"), alt.Tooltip(f"{col}:Q", title=title, format=fmt)]
    chart = alt.Chart(errors).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=70, color=BLUE)).encode(x=x, y=y, tooltip=tip)
    rules = pd.DataFrame(limits, columns=["value", "label"])
    r = alt.Chart(rules).mark_rule(strokeDash=[5, 4], color=RED).encode(y="value:Q")
    t = alt.Chart(rules).mark_text(align="left", dy=-7, color=GREY).encode(x=alt.value(4), y="value:Q", text="label:N")
    return (chart + r + t).properties(height=230)


left, right = st.columns(2)
with left:
    st.markdown("**Rolling MAPE**")
    st.altair_chart(line("MAPE", "MAPE", [(TRIGGERS["mape_ratio"] * base, "retrain limit")], ".1%"), width="stretch")
    st.markdown("**Rolling RMSE (USD)**")
    st.altair_chart(line("RMSE", "RMSE", [], "$,.0f"), width="stretch")
with right:
    st.markdown("**Median bias**")
    lim = TRIGGERS["abs_bias"]
    st.altair_chart(line("median_bias", "Bias", [(lim, "limit"), (-lim, "limit")], "+.1%"), width="stretch")
    st.markdown("**Rolling MAE (USD)**")
    st.altair_chart(line("MAE", "MAE", [], "$,.0f"), width="stretch")

st.markdown("**Data drift** (population stability index; the limit depends on the number of sales)")
top = drift.head(12)
bars = alt.Chart(top).mark_bar(size=14, cornerRadius=3).encode(
    y=alt.Y("feature:N", sort=None, title=None), x=alt.X("psi:Q", title="PSI"),
    color=alt.condition("datum.drift", alt.value(RED), alt.value(BLUE)),
    tooltip=["feature", alt.Tooltip("psi:Q", format=".3f"), alt.Tooltip("limit:Q", format=".3f"), "drift"])
ticks = alt.Chart(top).mark_tick(color="#191919", thickness=2, size=18).encode(y=alt.Y("feature:N", sort=None), x="limit:Q")
st.altair_chart((bars + ticks).properties(height=26 * len(top) + 40), width="stretch")
st.caption("Red: drifted. The black tick is the limit for that feature.")

with st.expander("When do we retrain?"):
    st.markdown(f"""
| Trigger | Limit | Action |
|---|---|---|
| Rolling MAPE (50 sales) | above {TRIGGERS['mape_ratio'] * base:.1%} in {TRIGGERS['consecutive']} checks in a row | retrain |
| Median bias | beyond ±{TRIGGERS['abs_bias']:.0%} in {TRIGGERS['consecutive']} checks in a row | retrain |
| Sales inside the 90 % range | below {TRIGGERS['coverage_90_min']:.0%} in {TRIGGERS['consecutive']} checks in a row | retrain |
| Model age | {TRIGGERS['max_age_months']} months | retrain |
| Drifted features | {TRIGGERS['drift_share']:.0%} or more | investigate |
| Impossible values | more than {TRIGGERS['bad_value_share']:.0%} of rows | fix the feed first |
""")
with st.expander("Table"):
    st.dataframe(errors, hide_index=True)
