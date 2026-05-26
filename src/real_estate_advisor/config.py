import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "india_housing_prices.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "advisor_bundle.joblib"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Year_Built",
    "Age_of_Property",
    "Nearby_Schools",
    "Nearby_Hospitals",
    "Amenity_Count",
]

CATEGORICAL_FEATURES = [
    "State",
    "City",
    "Locality",
    "Property_Type",
    "Furnished_Status",
    "Public_Transport_Accessibility",
    "Parking_Space",
    "Security",
    "Facing",
    "Owner_Type",
    "Availability_Status",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
