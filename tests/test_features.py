import pandas as pd

from real_estate_advisor.features import add_training_targets, build_input


def test_add_training_targets_creates_expected_columns():
    df = pd.DataFrame(
        [
            {
                "ID": 1,
                "State": "Karnataka",
                "City": "Bangalore",
                "Locality": "Locality_1",
                "Property_Type": "Apartment",
                "BHK": 3,
                "Size_in_SqFt": 1500,
                "Price_in_Lakhs": 120.0,
                "Year_Built": 2018,
                "Furnished_Status": "Semi-furnished",
                "Nearby_Schools": 8,
                "Nearby_Hospitals": 7,
                "Public_Transport_Accessibility": "High",
                "Parking_Space": "Yes",
                "Security": "Yes",
                "Amenities": "Gym, Pool, Garden",
                "Facing": "East",
                "Owner_Type": "Owner",
                "Availability_Status": "Ready_to_Move",
            },
            {
                "ID": 2,
                "State": "Karnataka",
                "City": "Bangalore",
                "Locality": "Locality_2",
                "Property_Type": "Villa",
                "BHK": 4,
                "Size_in_SqFt": 2500,
                "Price_in_Lakhs": 280.0,
                "Year_Built": 2010,
                "Furnished_Status": "Furnished",
                "Nearby_Schools": 3,
                "Nearby_Hospitals": 3,
                "Public_Transport_Accessibility": "Low",
                "Parking_Space": "No",
                "Security": "No",
                "Amenities": "Garden",
                "Facing": "West",
                "Owner_Type": "Broker",
                "Availability_Status": "Under_Construction",
            },
        ]
    )

    result = add_training_targets(df)

    assert "Future_Value_5Y_Lakhs" in result
    assert "Good_Investment" in result
    assert result["Price_per_SqFt"].iloc[0] == 8000
    assert set(result["Good_Investment"].unique()).issubset({0, 1})


def test_build_input_matches_model_feature_names():
    row = build_input(
        state="Karnataka",
        city="Bangalore",
        locality="Locality_1",
        property_type="Apartment",
        bhk=2,
        size_sqft=1100,
        price_lakhs=90.0,
        year_built=2020,
        furnished_status="Furnished",
        nearby_schools=6,
        nearby_hospitals=5,
        transport_access="Medium",
        parking_space="Yes",
        security="Yes",
        amenities=["Gym", "Pool"],
        facing="North",
        owner_type="Owner",
        availability_status="Ready_to_Move",
    )

    assert row["Age_of_Property"].iloc[0] == 6
    assert row["Amenity_Count"].iloc[0] == 2

