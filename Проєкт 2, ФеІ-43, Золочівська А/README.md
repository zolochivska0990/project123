# Проєкт 2. Прогнозування попиту в рітейлі

Реалізація відповідає темі проєкту 2 з методичних матеріалів: прогноз попиту для мережі магазинів з урахуванням сезонності та зовнішніх факторів. Використано Prophet як базову модель часового ряду та LightGBM для коригування залишків Prophet.

## Структура
- `api/` — Flask REST API та ML-логіка.
- `streamlit_app/` — вебінтерфейс.
- `data/retail_sales.csv` — демонстраційні щоденні дані.
- `data/generate_data.py` — генератор синтетичного набору.
- `notebooks/retail_demand_client.ipynb` — приклад клієнта REST API.
- `tests/` — базові API-тести.
- `models/` — артефакти моделі після навчання.

## Важливо про дані
У ZIP включено синтетичний демонстраційний CSV, щоб проєкт запускався без окремого завантаження. Це не реальна статистика магазинів. Методичка також пропонує реальні набори Store Sales Forecasting, Retail Demand Forecasting та Store Item Demand. Для дослідження на реальних даних CSV потрібно привести до колонок `date,sales,promotion,holiday,weather_temp`.

## Запуск у Windows (PowerShell)
Відкрийте термінал у корені проєкту:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m data.generate_data
```

### 1. Запустити Flask API
У першому терміналі:
```powershell
python -m api.main
```
API буде доступний на `http://127.0.0.1:5000`, документація endpoint-ів описана нижче.

### 2. Навчити модель
У другому терміналі або браузері:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/train -ContentType "application/json" -Body '{"n_estimators":500}'
```

### 3. Запустити Streamlit
У другому терміналі:
```powershell
streamlit run streamlit_app/app.py
```
Відкрийте адресу, яку покаже Streamlit (зазвичай `http://localhost:8501`).

## REST API
- `GET /health` — стан сервісу та наявність моделі.
- `POST /train` — навчання Prophet + LightGBM; JSON: `{"n_estimators":500}`.
- `POST /forecast` — прогноз; JSON: `{"horizon":30,"promotion":0,"weather_temp":15}`.
- `GET /model/info` — тип моделі та метрики.

## Перевірка
```powershell
pytest -q
```

## Обмеження
- Демонстраційні дані синтетичні.
- Прогноз на майбутнє використовує сценарні значення промоакції та температури.
- Якість на синтетичних даних не є доказом точності на реальному роздрібному бізнесі.
