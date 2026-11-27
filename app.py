
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from src.features import make_engineered_features

st.set_page_config(page_title="Car Price Analytics", layout="wide")


TARGET = "selling_price"
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    with open(BASE_DIR / "models" / "model.pickle", "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "data" / "eda_numeric.csv")


model = load_model()
data = load_data()
example = pd.read_csv(BASE_DIR / "data" / "example_input.csv")

st.title("Car Price Analytics")
st.caption("HSE | Machine Learning")

tab_eda, tab_predict, tab_weights = st.tabs(["EDA", "Прогнозирование", "Коэффициенты модели"])


# Разведочный анализ данных

with tab_eda:
    st.header("Исследовательский анализ данных")
    fuels = sorted(data["fuel"].dropna().unique())
    selected = st.multiselect("Тип топлива", fuels, default=fuels)
    df = data[data["fuel"].isin(selected)]
    if df.empty:
        st.warning("Выберите хотя бы один тип топлива.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Автомобилей", len(df))
        c2.metric("Медианная цена", f"{df[TARGET].median():,.0f} ₹")
        c3.metric("Средний пробег", f"{df['km_driven'].mean():,.0f} км")

        numeric = df.select_dtypes(include="number")

        feature = st.selectbox("Распределение признака", numeric.columns)
        st.plotly_chart(px.histogram(df, x=feature, nbins=50))

        yearly = df.groupby("year")[TARGET].median().reset_index()
        st.plotly_chart(px.line(yearly, x="year", y=TARGET,markers=True, title="Медианная цена по годам"))

        feature = st.selectbox("Зависимость стоимости от признака",numeric.columns.drop(TARGET))
        st.plotly_chart(px.scatter(df, x=feature, y=TARGET,color="fuel", opacity=0.5))

        category = st.selectbox("Категориальный признак",["fuel", "transmission", "owner", "seller_type"])
        st.plotly_chart(px.box(df, x=category, y=TARGET, color=category))

        st.plotly_chart(px.imshow(numeric.corr(method="spearman"),text_auto=".2f", zmin=-1, zmax=1,color_continuous_scale="RdBu_r",title="Корреляция Спирмена"))


# Прогнозирование стоимости

with tab_predict:
    st.header("Прогнозирование стоимости автомобилей")
    st.info("Загрузите CSV с числовыми характеристиками без текстовых единиц измерения.")
    st.download_button("Скачать пример CSV", example.to_csv(index=False),"example_input.csv", "text/csv")

    uploaded = st.file_uploader("Загрузите CSV", type="csv")
    demo = st.checkbox("Использовать демонстрационные данные")

    if uploaded is not None or demo:
        try:
            df = pd.read_csv(uploaded) if uploaded is not None else example.copy()
            X = df[example.columns].copy()

            for col in example.select_dtypes(include="number").columns:
                X[col] = pd.to_numeric(X[col], errors="raise")

            if X.empty or X.isna().any().any():
                raise ValueError("Данные пустые или содержат пропуски")

            if not np.isfinite(X.select_dtypes(include="number")).all().all():
                raise ValueError("Некорректные числовые значения")

            if (X["engine"] <= 0).any() or (X["km_driven"] < 0).any():
                raise ValueError("Некорректный объём двигателя или пробег")

            X = make_engineered_features(X)
            X = X[model.feature_names_in_]

            predictions = model.predict(X)

            if not np.isfinite(predictions).all():
                raise ValueError("Некорректные прогнозы")

            result = df.assign(predicted_price=predictions.round(2))

            st.success("Прогнозирование завершено")
            st.dataframe(result)

            if (predictions <= 0).any():
                st.warning("Обнаружены неположительные прогнозы.")

            st.download_button("Скачать прогнозы", result.to_csv(index=False),"predictions.csv", "text/csv")

        except Exception as error:
            st.error(f"Ошибка: {error}")


# Коэффициенты обученной модели

with tab_weights:
    st.header("Анализ Ridge-регрессии")

    pipeline = model.regressor_
    ridge = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()

    weights = pd.DataFrame({"feature": names,"coefficient": ridge.coef_.ravel()})

    weights["abs_weight"] = weights["coefficient"].abs()
    weights = weights.sort_values("abs_weight", ascending=False)

    st.metric("Количество коэффициентов", len(weights))
    st.write(f"Коэффициент регуляризации alpha: {ridge.alpha}")

    top_n = st.slider("Количество отображаемых весов", 1, len(weights), 20)
    top = weights.head(top_n).sort_values("coefficient")

    fig = px.bar(top, x="coefficient", y="feature", orientation="h",color="coefficient", color_continuous_scale="RdBu",color_continuous_midpoint=0, height=max(450, top_n * 25))

    st.plotly_chart(fig)
    st.dataframe(weights)
    st.download_button("Скачать коэффициенты", weights.to_csv(index=False),"model_coefficients.csv", "text/csv")
    st.caption("Коэффициенты относятся к логарифмированной стоимости автомобиля.")
