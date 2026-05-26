from __future__ import annotations

import numpy as np
import pandas as pd


TRANSPORT_SCORE = {"Low": 0.0, "Medium": 0.5, "High": 1.0}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a modeling frame with stable engineered features."""
    frame = df.copy()

    frame["Price_per_SqFt"] = (
        frame["Price_in_Lakhs"].astype(float) * 100000 / frame["Size_in_SqFt"].clip(lower=1)
    )
    frame["Age_of_Property"] = 2026 - frame["Year_Built"].astype(int)
    frame["Amenity_Count"] = frame["Amenities"].fillna("").astype(str).apply(_amenity_count)

    return frame


def add_training_targets(df: pd.DataFrame) -> pd.DataFrame:
    frame = add_features(df)
    city_ppsf = frame.groupby("City")["Price_per_SqFt"].transform("median")
    state_ppsf = frame.groupby("State")["Price_per_SqFt"].transform("median")
    transport = frame["Public_Transport_Accessibility"].map(TRANSPORT_SCORE).fillna(0.25)
    has_parking = frame["Parking_Space"].eq("Yes").astype(float)
    has_security = frame["Security"].eq("Yes").astype(float)
    is_ready = frame["Availability_Status"].eq("Ready_to_Move").astype(float)

    quality_score = (
        0.18 * frame["Nearby_Schools"].clip(0, 10) / 10
        + 0.16 * frame["Nearby_Hospitals"].clip(0, 10) / 10
        + 0.18 * transport
        + 0.12 * has_parking
        + 0.10 * has_security
        + 0.10 * frame["Amenity_Count"].clip(0, 6) / 6
        + 0.08 * is_ready
        + 0.08 * (1 - frame["Age_of_Property"].clip(0, 40) / 40)
    )
    undervalued_score = (city_ppsf - frame["Price_per_SqFt"]) / city_ppsf.replace(0, np.nan)
    undervalued_score = undervalued_score.fillna(0).clip(-0.35, 0.35)

    annual_growth = (
        0.035
        + 0.035 * quality_score
        + 0.018 * undervalued_score
        + 0.004 * (state_ppsf / state_ppsf.median()).clip(0.75, 1.35)
    ).clip(0.025, 0.095)

    frame["Expected_Annual_Growth"] = annual_growth
    frame["Future_Value_5Y_Lakhs"] = frame["Price_in_Lakhs"] * np.power(1 + annual_growth, 5)
    frame["Expected_ROI_5Y_Pct"] = (
        (frame["Future_Value_5Y_Lakhs"] - frame["Price_in_Lakhs"]) / frame["Price_in_Lakhs"]
    ) * 100
    frame["Good_Investment"] = (
        (undervalued_score >= -0.03)
        & (quality_score >= quality_score.quantile(0.50))
        & (frame["Expected_ROI_5Y_Pct"] >= frame["Expected_ROI_5Y_Pct"].quantile(0.55))
    ).astype(int)

    return frame


def build_input(
    *,
    state: str,
    city: str,
    locality: str,
    property_type: str,
    bhk: int,
    size_sqft: int,
    price_lakhs: float,
    year_built: int,
    furnished_status: str,
    nearby_schools: int,
    nearby_hospitals: int,
    transport_access: str,
    parking_space: str,
    security: str,
    amenities: list[str],
    facing: str,
    owner_type: str,
    availability_status: str,
) -> pd.DataFrame:
    row = {
        "State": state,
        "City": city,
        "Locality": locality,
        "Property_Type": property_type,
        "BHK": bhk,
        "Size_in_SqFt": size_sqft,
        "Price_in_Lakhs": price_lakhs,
        "Year_Built": year_built,
        "Furnished_Status": furnished_status,
        "Nearby_Schools": nearby_schools,
        "Nearby_Hospitals": nearby_hospitals,
        "Public_Transport_Accessibility": transport_access,
        "Parking_Space": parking_space,
        "Security": security,
        "Amenities": ", ".join(amenities),
        "Facing": facing,
        "Owner_Type": owner_type,
        "Availability_Status": availability_status,
    }
    return add_features(pd.DataFrame([row]))


def _amenity_count(value: str) -> int:
    return len([item.strip() for item in value.split(",") if item.strip()])

