"""Streamlit UI; all ML operations are performed remotely through REST."""
import streamlit as st
import pandas as pd
from api_client import APIClient, APIClientError

st.set_page_config(page_title="Real Estate Price Forecast", page_icon="🏠", layout="wide")
st.title("🏠 Прогнозування цін нерухомості")
st.caption("Streamlit frontend → FastAPI REST → RandomForestRegressor")
client = APIClient()

def show_error(exc):
    st.error(str(exc))

with st.sidebar:
    st.header("Керування сервісом")
    api_url = st.text_input("API URL", value=client.base_url)
    client = APIClient(api_url)
    if st.button("Перевірити з'єднання", use_container_width=True):
        try:
            state = client.health()
            st.success("API доступний")
            st.write("Модель навчена:", "Так" if state["model_available"] else "Ні")
        except APIClientError as exc: show_error(exc)
    st.divider()
    st.subheader("Навчання моделі")
    n_estimators = st.slider("Кількість дерев", 50, 600, 250, 50)
    test_size = st.slider("Частка тестових даних", 0.1, 0.4, 0.2, 0.05)
    if st.button("Навчити модель", type="primary", use_container_width=True):
        try:
            with st.spinner("Навчання моделі на сервері..."):
                result = client.train({"n_estimators": n_estimators, "test_size": test_size, "random_state": 42})
            st.success("Модель успішно навчена")
            st.json(result)
        except APIClientError as exc: show_error(exc)

try:
    info = client.model_info()
    a,b,c = st.columns(3)
    a.metric("Статус моделі", "Готова" if info["model_available"] else "Не навчена")
    b.metric("Алгоритм", "Random Forest")
    c.metric("Кількість ознак", len(info["features"]))
    if info.get("training_metadata"):
        st.subheader("Останні результати навчання")
        st.json(info["training_metadata"].get("metrics", {}))
except APIClientError as exc:
    st.warning(str(exc))

st.subheader("Прогноз ціни одного об'єкта")
with st.form("single_prediction"):
    left,right = st.columns(2)
    with left:
        area = st.number_input("Площа, м²", 10.0, 2000.0, 65.0)
        bedrooms = st.number_input("Кількість спалень", 0, 20, 2)
        bathrooms = st.number_input("Кількість ванних кімнат", 0.0, 20.0, 1.0)
        city = st.selectbox("Місто", ["Kyiv","Lviv","Ternopil","Odesa","Dnipro","Kharkiv"])
    with right:
        property_type = st.selectbox("Тип нерухомості", ["apartment","house"])
        age = st.number_input("Вік будівлі, років", 0.0, 300.0, 10.0)
        distance = st.number_input("Відстань до центру, км", 0.0, 500.0, 3.0)
        floor = st.number_input("Поверх", 0, 200, 5)
    submitted = st.form_submit_button("Розрахувати прогноз")
if submitted:
    payload = {"area_sqm":area,"bedrooms":bedrooms,"bathrooms":bathrooms,"city":city,
        "property_type":property_type,"building_age":age,"distance_center_km":distance,"floor":floor}
    try:
        with st.spinner("Отримання прогнозу через API..."):
            result = client.predict(payload)
        st.success(f"Орієнтовна прогнозована ціна: {result['predicted_price']:,.2f} умовних одиниць")
    except APIClientError as exc: show_error(exc)

st.subheader("Пакетне прогнозування")
uploaded = st.file_uploader("Завантаж CSV із колонками ознак", type=["csv"])
if uploaded is not None:
    try:
        frame = pd.read_csv(uploaded)
        st.dataframe(frame.head())
        if st.button("Прогнозувати всі рядки"):
            with st.spinner("Обчислення пакетного прогнозу через API..."):
                result = client.predict_batch(frame.to_dict(orient="records"))
            out = frame.copy()
            out["predicted_price"] = [x["predicted_price"] for x in result["predictions"]]
            st.dataframe(out)
            st.download_button("Завантажити результати CSV", out.to_csv(index=False), "predictions.csv", "text/csv")
    except (APIClientError, Exception) as exc: show_error(exc)
