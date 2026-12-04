"""
test_app.py - THE QUALITY INSPECTOR
====================================

Automatic checks that the shop counter (app.py) works. Run them with:

    python -m pytest -v

Run these before every deployment. If they all pass ("PASSED"), it is safe to ship.
If one fails, you caught the problem on YOUR computer instead of your users
finding it on the internet.

TestClient pretends to be a customer: it sends requests to the app directly,
without starting a real server.
"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

# A real car from the dataset. Its true price is $46,135.
BMW = {
    "make": "BMW", "model": "1 Series M", "year": 2011,
    "engine_fuel_type": "premium unleaded (required)", "engine_hp": 335,
    "engine_cylinders": 6, "transmission_type": "MANUAL",
    "driven_wheels": "rear wheel drive", "number_of_doors": 2,
    "market_category": "Factory Tuner,Luxury,High-Performance",
    "vehicle_size": "Compact", "vehicle_style": "Coupe",
    "highway_mpg": 26, "city_mpg": 19, "popularity": 3916,
}


# Each function whose name starts with "test_" is one check.
# "assert" means "this MUST be true, otherwise the test fails".

def test_health():
    response = client.get("/health")
    assert response.status_code == 200          # 200 = "OK" in web language
    assert response.json() == {"status": "ok"}


def test_predict_known_car_is_sensible():
    response = client.post("/predict", json=BMW)
    assert response.status_code == 200
    price = response.json()["predicted_msrp"]
    # We don't expect the exact price, just a sensible range.
    assert 10_000 < price < 200_000


def test_unknown_brand_and_missing_values_do_not_crash():
    car = {**BMW, "make": "BrandNewMotors", "engine_hp": None,   # {**BMW, ...} = copy BMW, change some boxes
           "number_of_doors": None, "market_category": None}
    response = client.post("/predict", json=car)
    assert response.status_code == 200
    assert response.json()["predicted_msrp"] > 0


def test_bad_input_is_rejected():
    response = client.post("/predict", json={**BMW, "year": "banana"})
    assert response.status_code == 422          # 422 = "your form is filled in wrong"
