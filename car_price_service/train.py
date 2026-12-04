"""
train.py - THE CLASSROOM WHERE THE MODEL LEARNS
================================================

Run this file once (and again whenever you get new data):

    python train.py

What happens, in plain words:
  1. Read the car data from data/car_price.csv
  2. Clean it (using features.py - our shared "prep station")
  3. Hide 20% of the cars as a surprise exam (the TEST set)
  4. Teach the model on the other 80%
  5. Give the exam: how close are its guesses to the real prices?
  6. Teach it again on 100% of the cars (more examples = better learning)
  7. Save the trained model to model/model.joblib so the web app can use it

Why a .py script and not the notebook?
  A notebook lets you run cells in any order, re-run some and skip others.
  That is great for exploring, but it is how bugs like your KeyError happened
  (cells run in an order that left df_train out of date). A script ALWAYS
  runs from top to bottom, the same way, every time. "Repeatable" is the
  number one rule of shipping a model.
"""

# ----------------------------- TOOLBOXES ----------------------------------
import json                      # to save a small report file (JSON = a simple text format for data)
import platform                  # to record which Python version we used
from pathlib import Path         # Path = a smart way to work with file/folder locations

import joblib                    # saves a Python object (our trained model) into a file
import numpy as np               # numbers toolbox: maths on whole columns at once (log, exp, ...)
import pandas as pd              # tables toolbox
import sklearn                   # scikit-learn: the machine-learning toolbox

# "from X import Y" = take only the specific tool Y out of toolbox X.
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Our OWN toolbox - the file features.py sitting next to this one.
from features import CATEGORICAL, FEATURES, NUMERIC, clean


# ----------------------------- FILE LOCATIONS -----------------------------
# __file__ is "the location of THIS file". .parent is "the folder it is in".
# Building paths from here means the script works no matter which folder
# you run it from (your notebook used a full C:\Users\... path, which would
# break on any other computer).
HERE = Path(__file__).parent
DATA_PATH = HERE / "data" / "car_price.csv"   # the "/" joins folder names together
MODEL_DIR = HERE / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
REPORT_PATH = MODEL_DIR / "model_report.json"


def build_model():
    """
    Build an UNTRAINED model: the full recipe, from raw columns to price.

    In the notebook you did each preparation step by hand:
        .fillna(0)                      -> fill missing values with 0
        (df.make == "bmw").astype(int)  -> build 0/1 columns for the top-5 values
        np.log1p(msrp)                  -> squash the prices
        Ridge(alpha=0.01)               -> the actual model
        np.expm1(prediction)            -> turn the guess back into dollars

    Here we chain all of those into ONE object. When we save it, every step
    is saved with it, so nobody has to remember to repeat them later.
    """

    # --- Part A: preparing the columns --------------------------------------
    # ColumnTransformer = "apply different preparation to different columns".
    # It takes a list of (name, tool, which_columns) instructions.
    preprocess = ColumnTransformer([
        (
            "num",                                              # a name we choose for this step
            SimpleImputer(strategy="constant", fill_value=0),   # fill missing numbers with 0 (= .fillna(0))
            NUMERIC,                                            # ...but only for the number columns
        ),
        (
            "cat",
            OneHotEncoder(
                # ONE-HOT ENCODING turns a word into a set of 0/1 columns, because
                # a model can only do maths with numbers, not words.
                #   make = "bmw"  ->  make_bmw=1, make_ford=0, make_audi=0, ...
                #
                # max_categories=6: keep the 5 most common values of each column
                # plus 1 "everything else" bucket. That matches the notebook's
                # .value_counts().head() (top 5).
                max_categories=6,
                # A car brand the model has NEVER seen (say "tesla") goes into
                # the "everything else" bucket instead of crashing the app.
                handle_unknown="infrequent_if_exist",
                # Give back a normal table of numbers (simplest to work with).
                sparse_output=False,
            ),
            CATEGORICAL,                                        # only for the label columns
        ),
    ])

    # --- Part B: the learning algorithm -------------------------------------
    # Pipeline = a conveyor belt: data goes through "prep" first, then "ridge".
    # Ridge is linear regression with a small safety brake (alpha). The brake
    # stops the model from trusting any single feature too much. alpha=0.01 was
    # the best value you found in notebook cell 81.
    pipeline = Pipeline([
        ("prep", preprocess),
        ("ridge", Ridge(alpha=0.01)),
    ])

    # --- Part C: the price squash ----------------------------------------
    # Car prices have a long tail: most are $20k-$40k, a few are over $1,000,000.
    # Those few extreme cars would pull a straight-line model off course.
    #   func=np.log1p       -> before training, squash prices: log(price + 1)
    #   inverse_func=np.expm1 -> after predicting, un-squash: back to dollars
    # TransformedTargetRegressor does both automatically, so whoever uses the
    # model always gets real dollars and never has to remember expm1.
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


# "main" = the main job of this script, written as a function so it is tidy.
def main():
    # ---- 1. LOAD -------------------------------------------------------------
    print(f"Reading data from {DATA_PATH}")       # f"..." lets us put a variable inside text with { }
    raw = pd.read_csv(DATA_PATH)                   # read the spreadsheet file into a table

    # ---- 2. CLEAN --------------------------------------------------------------
    df = clean(raw)                                # the shared prep station from features.py

    # X = the questions (car details).  y = the answers (the real price, msrp).
    # Machine learning = showing the model many (question, answer) pairs until it
    # can guess the answer for a question it has never seen.
    X = df[FEATURES]
    y = df["msrp"]
    print(f"{len(df)} cars, {len(FEATURES)} input columns")

    # ---- 3. SPLIT: hide a surprise exam ---------------------------------------
    # test_size=0.2  -> 20% of the cars go into the exam (test) pile
    # random_state=42 -> SHUFFLE the cars first, but in the same "random" order every
    #                   run, so your results are repeatable. (42 is just a habit;
    #                   any fixed number works.)
    #
    # Your notebook split with .iloc WITHOUT shuffling. The CSV is sorted by brand,
    # so the exam held brands the model never studied - like a maths class
    # being tested on history. Shuffling makes the exam fair.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---- 4. TRAIN ---------------------------------------------------------------
    model = build_model()
    model.fit(X_train, y_train)    # .fit() = "study these examples". All the learning happens here.

    # ---- 5. EXAM ----------------------------------------------------------------
    predictions = model.predict(X_test)    # the model guesses prices for cars it has never seen

    # RMSE (root mean squared error) = the typical size of a mistake.
    # We measure it on the log scale, like your notebook did, so the numbers
    # can be compared. Lower is better. 0 would be perfect.
    # Rough meaning: an RMSE of 0.46 on the log scale means the guess is
    # typically within about 1.6x of the real price (e^0.46 = 1.58),
    # either above or below. A $30,000 car might be guessed at $19k-$47k.
    rmse = root_mean_squared_error(np.log1p(y_test), np.log1p(predictions))
    print(f"Test RMSE (log scale): {rmse:.4f}")    # :.4f = show 4 decimal places

    # ---- 6. FINAL TRAINING on ALL the data ------------------------------------
    # The exam told us how good this recipe is. Now we let the model study
    # every car (the notebook's "X_full_train" step), because more examples
    # give a better model. We do NOT re-test it afterwards - it has now seen
    # every car, so any test would be cheating.
    final_model = build_model()
    final_model.fit(X, y)

    # ---- 7. SAVE ----------------------------------------------------------------
    # mkdir = make the folder. exist_ok=True means "don't complain if it already exists".
    MODEL_DIR.mkdir(exist_ok=True)

    # joblib.dump writes the trained model (all its steps + learned numbers) into
    # one file - like saving a Word document. The web app loads this file.
    joblib.dump(final_model, MODEL_PATH)

    # A small "birth certificate" for the model: when, how good, which versions.
    # A saved model only loads safely with the SAME scikit-learn version that made it,
    # so writing the version down saves you a confusing headache later.
    report = {
        "test_rmse_log": round(rmse, 4),
        "n_rows": len(df),
        "features": FEATURES,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2))   # indent=2 makes the file easy to read

    print(f"Saved model  -> {MODEL_PATH}")
    print(f"Saved report -> {REPORT_PATH}")


# This odd-looking line means: "only run main() when this file is run directly
# (python train.py), NOT when another file imports it". It is a standard Python habit.
if __name__ == "__main__":
    main()
