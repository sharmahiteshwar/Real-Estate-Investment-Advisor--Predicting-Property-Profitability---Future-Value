from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from real_estate_advisor.config import DATA_PATH, MODEL_PATH
from real_estate_advisor.features import build_input
from real_estate_advisor.inference import InvestmentAdvisor
from real_estate_advisor.modeling import train_models


st.set_page_config(page_title="Real Estate Investment Advisor", page_icon="RE", layout="wide")


@st.cache_resource(show_spinner="Training advisor models for the first run...")
def load_advisor() -> InvestmentAdvisor:
    if MODEL_PATH.exists():
        try:
            return InvestmentAdvisor.load(MODEL_PATH)
        except AttributeError:
            MODEL_PATH.unlink(missing_ok=True)
            st.warning("Existing model bundle was incompatible with this scikit-learn version, so it is being rebuilt.")

    return train_and_save_advisor()


def train_and_save_advisor() -> InvestmentAdvisor:
    raw = pd.read_csv(DATA_PATH)
    if len(raw) > 80000:
        raw = raw.sample(80000, random_state=42)
    result = train_models(raw)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(result.bundle, MODEL_PATH)
    return InvestmentAdvisor(result.bundle)


def select_with_default(label: str, options: list[str], default: str | None = None, **kwargs) -> str:
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, **kwargs)


advisor = load_advisor()
reference = advisor.reference
city_market = pd.DataFrame(reference["city_market"])

st.title("Real Estate Investment Advisor")
st.caption("Predict property profitability and five-year future value from Indian housing market signals.")

metrics = advisor.metrics
top = st.columns(4)
top[0].metric("Future value R2", f"{metrics['future_value_r2']:.3f}")
top[1].metric("MAE", f"₹{metrics['future_value_mae_lakhs']:.1f}L")
top[2].metric("Advisor accuracy", f"{metrics['investment_accuracy']:.1%}")
top[3].metric("ROC AUC", f"{metrics['investment_roc_auc']:.3f}")

with st.sidebar:
    st.header("Property Profile")
    state = select_with_default("State", reference["states"], "Karnataka")
    city_options = reference["cities_by_state"].get(state, [])
    city = select_with_default("City", city_options, city_options[0] if city_options else None)
    locality_options = reference["localities_by_city"].get(city, ["Locality_1"])
    locality = select_with_default("Locality", locality_options)

    market_row = city_market[(city_market["State"] == state) & (city_market["City"] == city)]
    median_price = float(market_row["median_price_lakhs"].iloc[0]) if not market_row.empty else 120.0

    property_type = select_with_default("Property type", reference["property_types"], "Apartment")
    bhk = st.slider("BHK", min_value=1, max_value=5, value=3)
    size_sqft = st.number_input("Size (sq ft)", min_value=500, max_value=5000, value=1500, step=50)
    price_lakhs = st.number_input(
        "Current price (lakhs)",
        min_value=10.0,
        max_value=500.0,
        value=round(median_price, 2),
        step=5.0,
    )
    year_built = st.slider("Year built", min_value=1990, max_value=2024, value=2018)

    st.header("Livability Signals")
    furnished_status = select_with_default("Furnishing", reference["furnished_statuses"], "Semi-furnished")
    nearby_schools = st.slider("Nearby schools", min_value=0, max_value=10, value=6)
    nearby_hospitals = st.slider("Nearby hospitals", min_value=0, max_value=10, value=5)
    transport_access = select_with_default("Public transport", reference["transport_levels"], "High")
    parking_space = select_with_default("Parking", reference["yes_no"], "Yes")
    security = select_with_default("Security", reference["yes_no"], "Yes")
    amenities = st.multiselect(
        "Amenities",
        reference["amenities"],
        default=[item for item in ["Gym", "Garden", "Pool"] if item in reference["amenities"]],
    )
    facing = select_with_default("Facing", reference["facings"], "East")
    owner_type = select_with_default("Owner type", reference["owner_types"], "Owner")
    availability_status = select_with_default(
        "Availability",
        reference["availability_statuses"],
        "Ready_to_Move",
    )

features = build_input(
    state=state,
    city=city,
    locality=locality,
    property_type=property_type,
    bhk=bhk,
    size_sqft=int(size_sqft),
    price_lakhs=float(price_lakhs),
    year_built=int(year_built),
    furnished_status=furnished_status,
    nearby_schools=nearby_schools,
    nearby_hospitals=nearby_hospitals,
    transport_access=transport_access,
    parking_space=parking_space,
    security=security,
    amenities=amenities,
    facing=facing,
    owner_type=owner_type,
    availability_status=availability_status,
)
prediction = advisor.predict(features)

verdict_color = {
    "Strong Buy": "normal",
    "Buy": "normal",
    "Watchlist": "off",
    "Avoid": "inverse",
}[prediction["verdict"]]

result_cols = st.columns([1.1, 1, 1, 1])
result_cols[0].metric("Advisor verdict", prediction["verdict"])
result_cols[1].metric("Investment confidence", f"{prediction['investment_probability']:.0%}")
result_cols[2].metric("5Y future value", f"₹{prediction['future_value_lakhs']:.1f}L")
result_cols[3].metric("Estimated 5Y ROI", f"{prediction['roi_5y_pct']:.1f}%")

if prediction["verdict"] in {"Strong Buy", "Buy"}:
    st.success("The property screens well on price discipline, livability, and growth potential.")
elif prediction["verdict"] == "Watchlist":
    st.warning("The property has mixed signals. Negotiate price or compare nearby alternatives before committing.")
else:
    st.error("The current profile does not clear the model's investment threshold.")

left, right = st.columns([1.05, 0.95])

with left:
    st.subheader("Market Comparison")
    if not market_row.empty:
        market = market_row.iloc[0]
        property_ppsf = float(features["Price_per_SqFt"].iloc[0])
        comparison = pd.DataFrame(
            {
                "Metric": ["Property price/sq ft", f"{city} median price/sq ft"],
                "Value": [property_ppsf, float(market["median_ppsf"])],
            }
        ).set_index("Metric")
        st.bar_chart(comparison)
        st.write(
            f"{city} has {int(market['listings']):,} comparable records in the dataset, "
            f"with a median five-year ROI of {float(market['median_roi_5y']):.1f}%."
        )
    else:
        st.info("No city benchmark found for this selection.")

with right:
    st.subheader("Price Path")
    current = prediction["current_price_lakhs"]
    future = prediction["future_value_lakhs"]
    years = list(range(2026, 2032))
    annualized = (future / current) ** (1 / 5) - 1 if current > 0 else 0
    path = pd.DataFrame(
        {
            "Year": years,
            "Projected value": [current * ((1 + annualized) ** i) for i in range(6)],
        }
    ).set_index("Year")
    st.line_chart(path)

with st.expander("Model input snapshot"):
    st.dataframe(features, use_container_width=True)

with st.expander("Model comparison leaderboard"):
    reg_board = pd.DataFrame(advisor.bundle.get("leaderboard", {}).get("regression", []))
    cls_board = pd.DataFrame(advisor.bundle.get("leaderboard", {}).get("classification", []))
    if not reg_board.empty:
        st.write("Regression candidates")
        st.dataframe(reg_board, use_container_width=True)
    if not cls_board.empty:
        st.write("Classification candidates")
        st.dataframe(cls_board, use_container_width=True)
