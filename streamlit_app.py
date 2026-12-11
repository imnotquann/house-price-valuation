"""Valuation tool for agents and buyers.  streamlit run streamlit_app.py

Calls the API when API_URL is set (environment variable or Streamlit secret);
otherwise, or if the API does not answer, the model runs inside the app.
"""
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

from valuation.listing import Listing, PropertyType, Surroundings
from valuation.model import PriceModel
from valuation.service import value_listing

BLUE, RED, PALE, INK = "#257de0", "#ec4647", "#b6d5f8", "#191919"
GRADES = ["Poor", "Fair", "Average", "Good", "Excellent"]
HOODS = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale", "BrkSide": "Brookside",
    "ClearCr": "Clear Creek", "CollgCr": "College Creek", "Crawfor": "Crawford", "Edwards": "Edwards",
    "Gilbert": "Gilbert", "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
    "NAmes": "North Ames", "NoRidge": "Northridge", "NPkVill": "Northpark Villa", "NridgHt": "Northridge Heights",
    "NWAmes": "Northwest Ames", "OldTown": "Old Town", "SWISU": "South & West of ISU", "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook", "Timber": "Timberland",
    "Veenker": "Veenker",
}

st.set_page_config(page_title="Ames home valuation", layout="wide")


def api_url():
    url = os.environ.get("API_URL")
    if not url:
        try:
            url = st.secrets.get("API_URL")
        except FileNotFoundError:
            url = None
    return url.rstrip("/") if url else None


@st.cache_resource
def local_model():
    return PriceModel.load()


def get_estimate(payload):
    url = api_url()
    if url:
        try:
            r = requests.post(f"{url}/estimate", json=payload, timeout=60)
            if r.status_code == 200:
                return r.json(), "API"
        except requests.RequestException:
            pass
        st.warning("The API did not answer, so the estimate was computed inside the app.")
    return value_listing(local_model(), Listing(**payload)), "local model"


def listing_form():
    with st.sidebar:
        st.header("The property")
        hood = st.selectbox("Neighbourhood", sorted(HOODS, key=HOODS.get), index=sorted(HOODS, key=HOODS.get).index("NAmes"),
                            format_func=HOODS.get)
        kind = st.selectbox("Property type", [p.value for p in PropertyType])
        typical_lot = local_model().meta["neighborhoods"].get(hood, {}).get("lot_area_m2", 900.0)
        living = st.number_input("Living area (m²)", 30, 450, 135)
        lot = st.number_input("Lot area (m²)", 100, 20000, int(typical_lot), key=f"lot_{hood}",
                              help="Pre-filled with the neighbourhood median")
        built, remodeled = st.columns(2)
        year_built = built.number_input("Year built", 1872, 2010, 1972)
        year_remod = remodeled.number_input("Last remodel", year_built, 2010, max(year_built, 1994))
        quality = st.slider("Overall quality", 1, 10, 6, help="Materials and finish")
        condition = st.slider("Overall condition", 1, 10, 5)

        with st.expander("Rooms and garage", expanded=False):
            beds = st.number_input("Bedrooms", 0, 8, 3)
            baths = st.number_input("Bathrooms", 0.0, 6.0, 2.0, 0.5)
            garage = st.number_input("Garage (cars)", 0, 4, 2)
            fire = st.number_input("Fireplaces", 0, 3, 1)
            porch = st.number_input("Porch and deck (m²)", 0, 120, 15)
        with st.expander("Basement", expanded=False):
            basement = st.number_input("Basement area (m²)", 0, 300, 95)
            finished = st.number_input("Finished part (m²)", 0, int(basement), min(45, int(basement)))
            exposure = st.selectbox("Daylight exposure", [1, 2, 3, 4], disabled=basement == 0,
                                    format_func={1: "None", 2: "Minimum", 3: "Average", 4: "Good"}.get)
        with st.expander("Condition and surroundings", expanded=False):
            kitchen = st.select_slider("Kitchen", GRADES, "Average")
            exterior = st.select_slider("Exterior finish", GRADES, "Average")
            heating = st.select_slider("Heating", GRADES, "Good")
            air = st.checkbox("Central air conditioning", True)
            sound = st.checkbox("No repairs needed", True)
            around = st.selectbox("Next to", [s.value for s in Surroundings],
                                  format_func=lambda s: {"normal": "Nothing special", "busy_road": "Busy road",
                                                         "railway": "Railway", "park": "Park or green space"}[s])
    return dict(neighborhood=hood, property_type=kind, living_area_m2=living, lot_area_m2=lot, year_built=year_built,
                year_remodeled=year_remod, overall_quality=quality, overall_condition=condition, bedrooms=beds,
                bathrooms=baths, garage_cars=garage, fireplaces=fire, porch_area_m2=porch, basement_area_m2=basement,
                finished_basement_m2=finished, basement_exposure=exposure if basement else 0, kitchen_quality=kitchen,
                exterior_quality=exterior, heating_quality=heating, central_air=air, fully_functional=sound,
                surroundings=around)


def range_chart(r):
    bars = pd.DataFrame([
        {"range": "90 % range", "low": r["range_90"][0], "high": r["range_90"][1]},
        {"range": "80 % range", "low": r["range_80"][0], "high": r["range_80"][1]},
    ])
    y = alt.Y("range:N", title=None, sort=None)
    x = alt.X("low:Q", title="US dollars", scale=alt.Scale(zero=False, padding=20), axis=alt.Axis(format="$,.0f", tickCount=6))
    tip = [alt.Tooltip("range:N", title="Range"), alt.Tooltip("low:Q", title="From", format="$,.0f"),
           alt.Tooltip("high:Q", title="To", format="$,.0f")]
    fill = alt.Color("range:N", legend=None, scale=alt.Scale(domain=["90 % range", "80 % range"], range=[PALE, BLUE]))
    band = alt.Chart(bars).mark_bar(size=22, cornerRadius=4).encode(x=x, x2="high:Q", y=y, color=fill, tooltip=tip)
    point = alt.Chart(pd.DataFrame({"low": [r["estimate"]]})).mark_rule(color=INK, strokeWidth=2).encode(
        x="low:Q", tooltip=alt.Tooltip("low:Q", title="Estimate", format="$,.0f"))
    return (band + point).properties(height=130)


def driver_chart(r):
    d = pd.DataFrame(r["drivers"])
    d["label"] = d["effect_pct"].map("{:+.1f} %".format)
    d["edge"] = d["effect_pct"].clip(lower=0)
    base = alt.Chart(d).encode(y=alt.Y("feature:N", sort=None, title=None),
                               tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("label:N", title="Effect")])
    bars = base.mark_bar(size=18, cornerRadius=3).encode(
        x=alt.X("effect_pct:Q", title="Effect on price, %", scale=alt.Scale(padding=45)),
        color=alt.condition(alt.datum.effect_pct > 0, alt.value(BLUE), alt.value(RED)))
    text = base.mark_text(align="left", dx=6).encode(x="edge:Q", text="label:N")
    return (bars + text).properties(height=32 * len(d) + 40)


def main():
    st.title("What is this home worth?")
    st.caption("Estimated market price of homes in Ames, Iowa, in 2010 US dollars. Change the property on the left.")
    payload = listing_form()
    r, source = get_estimate(payload)

    a, b, c = st.columns([1, 1.25, 1])
    a.metric("Estimated price", f"${r['estimate']:,}")
    b.metric("90 % range", f"${r['range_90'][0] / 1000:,.0f}k–${r['range_90'][1] / 1000:,.0f}k")
    c.metric("Confidence", r["confidence"], f"± {r['half_width_pct']:.0f} % (80 % range)", delta_color="off", delta_arrow="off")
    for note in r["notes"]:
        st.info(note)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("How sure are we?")
        st.altair_chart(range_chart(r), width="stretch")
        st.write(f"Nine out of ten similar homes sold inside the wider band. That is ${r['price_per_m2']:,} per m²; "
                 f"the median sale in {HOODS[payload['neighborhood']]} was "
                 + (f"${r['neighborhood_median']:,}." if r["neighborhood_median"] else "not available."))
    with right:
        st.subheader("What drives the price?")
        st.altair_chart(driver_chart(r), width="stretch")
        st.caption("Compared with the average home in the training data. Effects multiply.")

    st.subheader("Check an asking price")
    ask = st.number_input("Asking price (USD)", 10_000, 1_000_000, int(round(r["estimate"], -3)), 1000)
    low, high = r["range_80"]
    gap = round(ask / r["estimate"] - 1, 2) + 0.0  # + 0.0 turns -0 into 0
    if ask > high:
        st.error(f"{gap:+.0%} against the estimate. Above the 80 % range, likely to sit on the market.")
    elif ask < low:
        st.error(f"{gap:+.0%} against the estimate. Below the 80 % range, the seller may be leaving money on the table.")
    else:
        st.success(f"{gap:+.0%} against the estimate. Inside the 80 % range.")
    st.caption(f"Model {r['model_version']}, answered by the {source}.")


main()
