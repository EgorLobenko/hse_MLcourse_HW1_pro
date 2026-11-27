
import numpy as np
import pandas as pd


def extract_brand(value):
    if pd.isna(value) or not str(value).strip():
        return "unknown"

    words = str(value).lower().strip().split()
    first_two = " ".join(words[:2])

    multiword_brands = {
        "land rover",
        "aston martin",
        "rolls royce",
        "maruti suzuki",
        "force motors"
    }

    if first_two in multiword_brands:
        return first_two

    return words[0]


def make_categorical_features(df):
    result = df.drop(
        columns="selling_price",
        errors="ignore"
    ).copy()

    result["name"] = result["name"].map(extract_brand)

    result["seats"] = result["seats"].map(
        lambda x: str(int(x)) if pd.notna(x) else np.nan
    )

    return result


def make_engineered_features(df):
    result = make_categorical_features(df)

    full_name = df["name"].fillna("").astype(str).str.lower()

    result["model_family"] = (
        full_name.str.split().str[:2].str.join(" ")
    )

    age = 2020 - df["year"]

    result["age_squared"] = age ** 2

    result["log_km"] = np.log1p(
        df["km_driven"].clip(lower=0)
    )

    result["power_per_litre"] = (
        1000 * df["max_power"] /
        df["engine"].where(df["engine"] > 0)
    )

    result["power_squared"] = df["max_power"] ** 2

    result["power_age"] = df["max_power"] * age

    result["torque_per_litre"] = (
        1000 * df["torque"] /
        df["engine"].where(df["engine"] > 0)
    )

    for column in [
        "mileage",
        "engine",
        "max_power",
        "torque",
        "max_torque_rpm",
        "seats"
    ]:
        result[column + "_missing"] = (
            df[column].isna().astype(int)
        )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result
