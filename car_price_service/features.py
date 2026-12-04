"""
features.py - THE KITCHEN PREP STATION
=======================================

Think of the model as a chef who only knows one recipe. Before ingredients
(data) reach the chef, they must be washed and chopped in EXACTLY the same
way every single time - otherwise the dish comes out wrong.

This file is that prep station. Two other files use it:
  * train.py - when we TEACH the model (training)
  * app.py   - when we ASK the model for a price (serving / predicting)

Because both files use this one function, the data is always prepared the
same way. If we copied the code into each file instead, sooner or later
someone would change one copy and forget the other, and the model would
start giving wrong answers WITHOUT any error message. That is the most
common way real machine-learning systems break.
"""

# "import" means: borrow a toolbox that someone else already built.
# pandas is the toolbox for working with tables (like Excel inside Python).
# "as pd" is a nickname so we can type "pd" instead of "pandas" every time.
import pandas as pd


# ---------------------------------------------------------------------------
# SETTINGS (constants)
# Names written in CAPITAL LETTERS are a Python convention meaning
# "this value is fixed - please do not change it while the program runs".
# ---------------------------------------------------------------------------

# Our dataset's newest cars are from 2017. In the notebook we computed a car's
# age as 2017 - year. We MUST use the same number at prediction time,
# otherwise "age" would mean something different from what the model learned.
REFERENCE_YEAR = 2017

# A list (the square brackets [ ]) of the columns that hold NUMBERS.
# "age" is not in the original CSV - we create it ourselves below.
NUMERIC = ["engine_hp", "engine_cylinders", "highway_mpg", "city_mpg", "popularity", "age"]

# Columns that hold TEXT (words), e.g. make = "BMW", vehicle_size = "Compact".
TEXT = [
    "make",
    "model",
    "market_category",
    "vehicle_size",
    "vehicle_style",
    "transmission_type",
    "driven_wheels",
    "engine_fuel_type",
]

# CATEGORICAL means "a column whose values are labels/groups, not amounts".
# number_of_doors is stored as a number (2, 3, 4) but it behaves like a label:
# a 4-door car is not "twice" a 2-door car. So, like in the notebook
# (num_doors_2, num_doors_3, num_doors_4), we treat it as a category.
# The "+" between two lists glues them together into one longer list.
CATEGORICAL = TEXT + ["number_of_doors"]

# The final, FIXED order of columns the model sees.
# It is a list on purpose. Your notebook used list(set(base)) - a "set" has
# no guaranteed order, so the columns could be shuffled each time you
# restart. A model fed columns in a different order gives nonsense answers.
FEATURES = NUMERIC + CATEGORICAL

# Columns that should contain numbers. Used in clean() below.
_NUMBER_COLUMNS = ["year", "engine_hp", "engine_cylinders", "highway_mpg",
                   "city_mpg", "popularity", "number_of_doors"]


# ---------------------------------------------------------------------------
# THE CLEANING FUNCTION
# "def" means "define a function" - a named, reusable set of instructions.
# Like a recipe card: write it once, use it whenever you need it.
#
#   clean(df: pd.DataFrame) -> pd.DataFrame
#     * df is the input, a table (pandas calls a table a "DataFrame")
#     * ": pd.DataFrame" and "-> pd.DataFrame" are labels for humans (and
#       code editors) saying "a table goes in, a table comes out".
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare raw car data exactly the way the model expects it."""

    # Make a copy so we never change the caller's original table by accident.
    # (Like photocopying a document before writing on it.)
    df = df.copy()

    # STEP 1 - tidy the column names.
    # The CSV has headers like "Engine HP" and "Number of Doors".
    #   .str.lower()            -> "engine hp"
    #   .str.replace(" ", "_")  -> "engine_hp"
    # Same as notebook cell 4. Underscores make names easy to type in code.
    df.columns = df.columns.str.lower().str.replace(" ", "_")

    # STEP 2 - tidy the text inside the text columns.
    # A "for" loop repeats the indented lines once for every item in TEXT.
    # Each time round, the variable c holds the next column name.
    for c in TEXT:
        df[c] = (
            df[c]
            .astype("object")                          # treat the column as general text
            .str.lower()                               # "BMW" -> "bmw"
            .str.replace(" ", "_", regex=False)        # "rear wheel drive" -> "rear_wheel_drive"
            .str.replace(",", "_", regex=False)        # "Luxury,Performance" -> "luxury_performance"
        )
        # Why bother? To a computer, "BMW", "bmw" and "Bmw" are three
        # different words. If the model learned "bmw" but a user types "BMW",
        # it would not recognise the brand. Lowercasing makes them match.
        # regex=False means "replace this exact character" (no pattern magic).

    # STEP 3 - make sure number columns really contain numbers.
    for c in _NUMBER_COLUMNS:
        # pd.to_numeric turns values into numbers.
        # errors="coerce" means: if something can't be a number (e.g. "abc"),
        # mark it as missing (NaN = "Not a Number") instead of crashing.
        # .astype("float64") makes every number a decimal number (335 -> 335.0).
        #
        # Why decimals? During training, columns with missing values are
        # stored as decimals. A single web request like {"engine_hp": 335}
        # arrives as a whole number. That mismatch made the model crash in
        # testing ("cannot be cast ... int64"). Converting everything to
        # decimals keeps training and predicting identical.
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")

    # STEP 4 - create the "age" feature (same idea as notebook cell 52).
    # A 2015 car becomes 2017 - 2015 = 2 years old.
    # Age is more meaningful to the model than the raw year.
    df["age"] = REFERENCE_YEAR - df["year"]

    # "return" hands the finished table back to whoever called clean().
    return df
