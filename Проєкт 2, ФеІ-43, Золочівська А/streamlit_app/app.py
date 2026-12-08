import os
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

API_URL = os.getenv("API_URL", "http://127.0.0.1:5000")
st.set_page_config(page_title="Retail Demand Forecast", page_icon="📦", layout="wide")
st.title("📦 Прогнозування попиту в рітейлі")
st.caption("Гібридна модель Prophet + LightGBM | Flask REST API")

with st.sidebar:
    st.subheader("Керування сервісом")
    st.write(f"API: `{API_URL}`")
    if st.button("Перевірити API"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=10)
            st.success(r.json())
        except requests.RequestException as e:
            st.error(f"API недоступний: {e}")
    st.divider()
    n_estimators = st.number_input("Кількість дерев LightGBM", 100, 1500, 500, 100)
    if st.button("Навчити модель", type="primary"):
        try:
            with st.spinner("Навчання Prophet та LightGBM..."):
                r = requests.post(f"{API_URL}/train", json={"n_estimators": int(n_estimators)}, timeout=600)
            if r.ok:
                st.session_state["metrics"] = r.json()["metrics"]
                st.success("Модель успішно навчена")
            else:
                st.error(r.text)
        except requests.RequestException as e:
            st.error(f"Помилка запиту: {e}")

try:
    info = requests.get(f"{API_URL}/model/info", timeout=10).json()
except requests.RequestException:
    info = {"model_available": False, "metrics": {}}

metrics = info.get("metrics", {})
if info.get("model_available"):
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f'{metrics.get("mae", 0):.2f}')
    c2.metric("RMSE", f'{metrics.get("rmse", 0):.2f}')
    c3.metric("R²", f'{metrics.get("r2", 0):.3f}')
else:
    st.info("Спочатку запустіть Flask API та натисніть «Навчити модель» у бічній панелі.")

st.subheader("Параметри прогнозу")
col1, col2, col3 = st.columns(3)
with col1:
    horizon = st.slider("Горизонт прогнозу (днів)", 7, 90, 30)
with col2:
    promotion = st.selectbox("Промоакція", [0, 1], format_func=lambda x: "Ні" if x == 0 else "Так")
with col3:
    weather_temp = st.number_input("Середня температура, °C", -20.0, 40.0, 15.0)

if st.button("Побудувати прогноз", disabled=not info.get("model_available")):
    try:
        r = requests.post(f"{API_URL}/forecast", json={
            "horizon": horizon, "promotion": promotion, "weather_temp": weather_temp
        }, timeout=120)
        r.raise_for_status()
        forecast = pd.DataFrame(r.json()["forecast"])
        st.session_state["forecast"] = forecast
    except requests.RequestException as e:
        st.error(f"Не вдалося отримати прогноз: {e}")

if "forecast" in st.session_state:
    forecast = st.session_state["forecast"]
    st.subheader("Результат прогнозування")
    st.metric("Очікуваний сумарний попит", f'{forecast["predicted_sales"].sum():,.0f} одиниць')
    fig = px.line(forecast, x="date", y=["predicted_sales", "prophet_forecast"],
                  labels={"value": "Кількість продажів", "date": "Дата", "variable": "Модель"},
                  title="Прогноз попиту на наступний період")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(forecast, use_container_width=True)
    st.download_button("Завантажити прогноз CSV",
        forecast.to_csv(index=False).encode("utf-8-sig"),
        file_name="retail_demand_forecast.csv", mime="text/csv")

st.caption("Демонстраційний набір даних синтетичний. Прогноз не є фактичним планом продажів.")
