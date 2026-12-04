"""
app.py - THE SHOP COUNTER WHERE CUSTOMERS ASK FOR PRICES
=========================================================

train.py taught the model and saved it to a file. This file turns that saved
model into a WEB SERVICE (also called an API) that other programs can talk to
over the internet.

Picture a shop counter:
  * a customer (a website, a phone app, or your own Python script) walks up
  * hands over a form describing a car (as JSON - see below)
  * the clerk (this file) checks the form is filled in properly
  * passes it to the expert (the model) and hands back the price

JSON is a simple text format for data that every programming language understands:
    {"make": "BMW", "year": 2011, "engine_hp": 335}
It looks almost exactly like a Python dictionary.

To start the counter (on your own computer), run:
    python -m uvicorn app:app --reload
then open http://127.0.0.1:8000/docs in your browser.
"""

from pathlib import Path

import joblib
import pandas as pd

# FastAPI = the toolbox that builds web services from normal Python functions.
from fastapi import FastAPI

# pydantic = the toolbox that checks incoming forms ("is year really a number?").
# BaseModel is the template for describing what a valid form looks like.
# ConfigDict lets us attach extra settings, such as an example form.
from pydantic import BaseModel, ConfigDict

from features import FEATURES, clean   # our shared prep station - same cleaning as training


# ---------------------------------------------------------------------------
# 1. LOAD THE MODEL - ONCE, when the server starts
# ---------------------------------------------------------------------------
# Loading a file from disk is slow compared with predicting. If we loaded it
# inside predict(), every single customer would wait for it. Loading it once
# here, at the top, means it sits ready in memory for every request.
MODEL_PATH = Path(__file__).parent / "model" / "model.joblib"
model = joblib.load(MODEL_PATH)

# Create the web application itself. The title appears on the /docs page.
app = FastAPI(
    title="Car Price Predictor",
    description="Send a car's details, get back a predicted price (MSRP, in US dollars).",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# 2. DESCRIBE A VALID REQUEST (the "form")
# ---------------------------------------------------------------------------
# "class Car(BaseModel)" = "a Car form follows the BaseModel rules".
# Each line is one box on the form:   name: type
#   str   = text                 ("BMW")
#   int   = whole number         (2011)
#   float = number with decimals (26.5) - whole numbers are accepted too
#   "str | None = None" = text OR nothing; if the box is left empty, use None
#                         (None is Python's word for "no value").
#
# Why have a form at all? If someone sends "year": "banana", FastAPI rejects it
# straight away with a clear error message (status code 422), instead of the
# model crashing or - worse - quietly returning a nonsense price.
#
# The optional boxes (= None) are the columns that have missing values in the
# dataset. The model learned how to handle blanks there (it fills numbers with
# 0 and treats a missing label as its own group), so we allow them.
class Car(BaseModel):
    make: str
    model: str
    year: int
    engine_fuel_type: str | None = None
    engine_hp: float | None = None
    engine_cylinders: float | None = None
    transmission_type: str
    driven_wheels: str
    number_of_doors: float | None = None
    market_category: str | None = None
    vehicle_size: str
    vehicle_style: str
    highway_mpg: float
    city_mpg: float
    popularity: float

    # An example form, shown pre-filled on the /docs page so you can test with
    # one click. This is the first car in your CSV (its real price: $46,135).
    model_config = ConfigDict(json_schema_extra={
        "example": {
            "make": "BMW",
            "model": "1 Series M",
            "year": 2011,
            "engine_fuel_type": "premium unleaded (required)",
            "engine_hp": 335,
            "engine_cylinders": 6,
            "transmission_type": "MANUAL",
            "driven_wheels": "rear wheel drive",
            "number_of_doors": 2,
            "market_category": "Factory Tuner,Luxury,High-Performance",
            "vehicle_size": "Compact",
            "vehicle_style": "Coupe",
            "highway_mpg": 26,
            "city_mpg": 19,
            "popularity": 3916,
        }
    })


# The shape of our ANSWER. Declaring it makes the /docs page show it too.
class Prediction(BaseModel):
    predicted_msrp: float


# ---------------------------------------------------------------------------
# 3. ENDPOINTS - the "windows" of the shop counter
# ---------------------------------------------------------------------------
# An ENDPOINT is an address on the server that does one job.
# The line starting with "@" (called a decorator) attaches the function below
# it to a web address:
#   GET  = "give me some information"   (like opening a web page)
#   POST = "here is some data, work on it and reply" (like submitting a form)

@app.get("/health")
def health():
    # A tiny "are you alive?" check. Hosting websites call this every few
    # seconds; if it stops answering, they restart your app automatically.
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(car: Car):
    # By the time we get here, FastAPI has ALREADY checked the form against
    # the Car rules above. If the form was bad, this code never runs.

    # car.model_dump() turns the form into a normal Python dictionary.
    # pd.DataFrame([...]) puts it in a one-row table, because the model was
    # trained on tables and expects a table.
    row = pd.DataFrame([car.model_dump()])

    # Same cleaning as training: lowercase text, numbers as decimals, add "age".
    # THIS line is the reason features.py exists.
    row = clean(row)

    # Pick the columns in the exact order the model learned, then predict.
    # .predict() returns a list of answers (one per row); we have one row,
    # so [0] takes the first (and only) answer.
    # The model returns real dollars because train.py wrapped it with expm1.
    price = model.predict(row[FEATURES])[0]

    # float(...) turns numpy's number type into a plain Python number that
    # can be sent back as JSON. round(..., 2) keeps 2 decimal places (cents).
    return {"predicted_msrp": round(float(price), 2)}
