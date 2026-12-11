"""Valuation logic shared by the API and the Streamlit app."""
import numpy as np

from .listing import to_raw_row

LABELS = {
    "living_area_m2": "Living area", "basement_area_m2": "Basement area", "finished_basement_m2": "Finished basement",
    "total_area_m2": "Total area", "lot_area_m2": "Lot size", "garage_cars": "Garage", "porch_area_m2": "Porch / deck",
    "bathrooms": "Bathrooms", "bedrooms": "Bedrooms", "fireplaces": "Fireplaces", "overall_quality": "Overall quality",
    "overall_condition": "Overall condition", "kitchen_quality": "Kitchen", "exterior_quality": "Exterior finish",
    "basement_exposure": "Basement exposure", "heating_quality": "Heating", "central_air": "Central air",
    "fully_functional": "No repairs needed", "property_age": "Age", "years_since_remodel": "Years since remodel",
    "new_build": "New build", "renovated": "Renovated", "amenity_score": "Amenity score",
    "dist_university_km": "Distance to university", "neighborhood": "Neighbourhood", "property_type": "Property type",
    "zoning": "Zoning", "surroundings": "Surroundings",
}
# reported together, because the model splits one effect across several columns
GROUPS = {"living_area_m2": "Size", "total_area_m2": "Size", "basement_area_m2": "Size",
          "property_age": "Age and renovation", "years_since_remodel": "Age and renovation",
          "new_build": "Age and renovation", "renovated": "Age and renovation",
          "amenity_score": "Location", "dist_university_km": "Location", "neighborhood": "Location",
          "zoning": "Location", "surroundings": "Location"}
RANGE_CHECKED = ["living_area_m2", "basement_area_m2", "lot_area_m2", "property_age", "bathrooms", "garage_cars"]


def value_listing(model, listing):
    row = to_raw_row(listing, model.meta["neighborhoods"])
    est = model.estimate(row).iloc[0]
    _, effects = model.explain(row)
    effects = effects.groupby(lambda c: GROUPS.get(c, LABELS.get(c, c))).sum()
    effects = effects.reindex(effects.abs().sort_values(ascending=False).index).head(8)

    F = model.features(row).iloc[0]
    notes = []
    for c in RANGE_CHECKED:
        lo, hi = model.meta["ranges"][c]
        if not lo <= F[c] <= hi:
            notes.append(f"{LABELS[c]} is outside what the model has mostly seen ({lo:.0f} to {hi:.0f}); treat the estimate with care.")
    hood = model.meta["neighborhoods"].get(listing.neighborhood.value, {})
    if hood.get("sales", 0) < 15:
        notes.append("Few past sales in this neighbourhood.")

    def usd(x):
        return int(round(float(x), -2))

    return {
        "estimate": usd(est["estimate"]),
        "range_80": [usd(est["low_80"]), usd(est["high_80"])],
        "range_90": [usd(est["low_90"]), usd(est["high_90"])],
        "confidence": str(est["confidence"]),
        "half_width_pct": round(100 * float(est["half_width_pct"]), 1),
        "price_per_m2": int(round(float(est["estimate"]) / listing.living_area_m2)),
        "neighborhood_median": usd(hood.get("median_price", np.nan)) if hood else None,
        "drivers": [{"feature": k, "effect_pct": round(100 * (np.exp(v) - 1), 1)} for k, v in effects.items()],
        "notes": notes,
        "model_version": model.meta["version"],
    }
