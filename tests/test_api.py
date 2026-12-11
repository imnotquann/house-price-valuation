import pytest
from fastapi.testclient import TestClient

from valuation.listing import Listing, to_raw_row

HOME = dict(neighborhood="NAmes", living_area_m2=130, year_built=1965, overall_quality=5)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from api import main, store
    monkeypatch.setattr(store, "DB", tmp_path / "test.db")
    monkeypatch.delenv("FEEDBACK_KEY", raising=False)
    with TestClient(main.app) as c:
        yield c


def test_estimate_has_a_range_around_it(client):
    r = client.post("/estimate", json=HOME)
    assert r.status_code == 200
    body = r.json()
    assert body["range_90"][0] <= body["range_80"][0] < body["estimate"] < body["range_80"][1] <= body["range_90"][1]
    assert body["confidence"] in {"High", "Medium", "Low"} and body["drivers"]


def test_better_homes_cost_more(client):
    def price(**kw):
        return client.post("/estimate", json={**HOME, **kw}).json()["estimate"]

    assert price(overall_quality=8) > price(overall_quality=5) > price(overall_quality=3)
    assert price(living_area_m2=200) > price(living_area_m2=100)
    assert price(neighborhood="NridgHt") > price(neighborhood="MeadowV")
    assert price(fully_functional=True) > price(fully_functional=False)


@pytest.mark.parametrize("bad", [
    {"neighborhood": "Hanoi"}, {"living_area_m2": -5}, {"year_built": 2050}, {"overall_quality": 11},
    {"year_built": 2009, "valuation_year": 2007}, {"year_remodeled": 1950},
    {"basement_area_m2": 20, "finished_basement_m2": 50}, {"latitude": 42.0},
])
def test_bad_input_is_rejected(client, bad):
    assert client.post("/estimate", json={**HOME, **bad}).status_code == 422


def test_unusual_home_is_flagged(client):
    assert client.post("/estimate", json={**HOME, "living_area_m2": 500}).json()["notes"]


def test_feedback_loop(client):
    pid = client.post("/estimate", json=HOME).json()["prediction_id"]
    assert client.get("/monitoring").json()["sold"] == 0
    assert client.post("/sales", json={"prediction_id": pid, "price": 150000}).status_code == 201
    m = client.get("/monitoring").json()
    assert m["sold"] == 1 and m["mape"] >= 0
    assert client.post("/sales", json={"prediction_id": "nope", "price": 150000}).status_code == 404


def test_feedback_key(client, monkeypatch):
    monkeypatch.setenv("FEEDBACK_KEY", "test-key")
    pid = client.post("/estimate", json=HOME).json()["prediction_id"]
    sale = {"prediction_id": pid, "price": 150000}
    assert client.post("/sales", json=sale).status_code == 401
    assert client.post("/sales", json=sale, headers={"X-Feedback-Key": "test-key"}).status_code == 201


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_typed_listing_matches_the_pipeline(model, sales):
    """A home described through the form must be priced like the same home in the data."""
    from valuation.features import build_features
    grade = {1: "Poor", 2: "Fair", 3: "Average", 4: "Good", 5: "Excellent"}
    sample = sales.sample(80, random_state=1)
    F = build_features(sample)
    gaps = []
    for i, f in F.iterrows():
        s = sample.loc[i]
        listing = Listing(
            neighborhood=f.neighborhood, living_area_m2=f.living_area_m2, year_built=s.YearBuilt,
            overall_quality=f.overall_quality, overall_condition=f.overall_condition, property_type=f.property_type,
            valuation_year=s.YrSold, year_remodeled=max(s.YearRemodAdd, s.YearBuilt), lot_area_m2=f.lot_area_m2,
            basement_area_m2=f.basement_area_m2, finished_basement_m2=f.finished_basement_m2,
            basement_exposure=f.basement_exposure, bedrooms=f.bedrooms, bathrooms=f.bathrooms,
            fireplaces=f.fireplaces, garage_cars=f.garage_cars, porch_area_m2=f.porch_area_m2,
            kitchen_quality=grade[f.kitchen_quality], exterior_quality=grade[f.exterior_quality],
            heating_quality=grade[f.heating_quality], central_air=bool(f.central_air),
            fully_functional=bool(f.fully_functional), surroundings=f.surroundings, zoning=f.zoning,
            latitude=s.latitude, longitude=s.longitude)
        typed = model.predict(to_raw_row(listing, model.meta["neighborhoods"]))[0]
        gaps.append(abs(typed / model.predict(sample.loc[[i]])[0] - 1))
    gaps = sorted(gaps)
    assert gaps[len(gaps) // 2] < 0.005 and gaps[-1] < 0.06
