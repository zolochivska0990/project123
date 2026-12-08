import requests
import streamlit as st

st.set_page_config(page_title="Credit Scoring POC", page_icon="📊", layout="centered")
st.title("Кредитний скоринг — демонстраційний POC")
st.warning("Навчальна демонстрація на синтетичних даних. Не використовуйте для реальних кредитних рішень.")
api = st.sidebar.text_input("URL API", "http://127.0.0.1:8001")
with st.form("credit_form"):
    age = st.number_input("Вік", 18, 100, 30)
    income = st.number_input("Річний дохід", min_value=1.0, value=30000.0, step=1000.0)
    loan = st.number_input("Сума кредиту", min_value=1.0, value=10000.0, step=500.0)
    employment = st.number_input("Стаж роботи (роки)", min_value=0.0, value=4.0)
    dti = st.slider("Борг / дохід", 0.0, 1.0, 0.30)
    history = st.number_input("Кредитна історія (роки)", min_value=0.0, value=5.0)
    defaults = st.number_input("Попередні дефолти", 0, 10, 0)
    emp_type = st.selectbox("Тип зайнятості", ["employed", "self_employed", "contract"])
    home = st.selectbox("Житло", ["rent", "mortgage", "own"])
    submitted = st.form_submit_button("Оцінити ризик")
if submitted:
    payload = {"age": int(age), "annual_income": income, "loan_amount": loan,
               "employment_years": employment, "debt_to_income": dti,
               "credit_history_years": history, "previous_defaults": int(defaults),
               "employment_type": emp_type, "home_ownership": home}
    try:
        response = requests.post(f"{api}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.metric("Оцінена ймовірність дефолту", f"{result['default_probability']:.1%}")
        st.write("Клас ризику:", result["risk_class"])
        st.caption(result["notice"])
    except requests.RequestException as exc:
        st.error(f"Не вдалося звернутися до API: {exc}")
