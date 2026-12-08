# Real Estate Price Forecast — Streamlit + FastAPI

## Важливе зауваження щодо вихідного проєкту
Початкову папку `app/` і її датасет не було надано разом із завданням. Тому ця реалізація є самодостатнім демонстраційним pipeline з синтетичним набором `data/properties.csv` (1 200 рядків), а не точним перенесенням невідомої початкової програми. Синтетичні ціни не є ринковою статистикою. Після отримання оригінального `app/` слід перенести його справжні ознаки, target, правила очищення та датасет у `api/config.py` і `data/`.

## Архітектура
- **Streamlit** (`streamlit_app/app.py`) — тільки UI; усі операції з ML виконує через `streamlit_app/api_client.py` та HTTP REST.
- **FastAPI** (`api/main.py`) — окремий процес; валідує запити Pydantic-схемами.
- **ML service** (`api/model_service.py`) — `RandomForestRegressor` усередині sklearn `Pipeline` з `ColumnTransformer`, імпутацією та OneHotEncoder. Pipeline зберігається цілком, тому inference повторює training preprocessing.
- **Notebook** — REST-клієнт; не імпортує реалізацію моделі.

## Структура
```text
app_ml_rest_api/
├── api/                 # FastAPI, schemas, configuration, ML service
├── streamlit_app/       # Streamlit UI and REST client
├── notebooks/           # Jupyter API client
├── data/                # demonstration CSV dataset
├── models/              # persisted joblib pipeline + metadata (created at train)
├── tests/               # API and service tests
├── requirements.txt
├── .env.example
└── README.md
```

## Встановлення
Python 3.10+ рекомендовано.
```bash
cd app_ml_rest_api
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Конфігурація
Скопіюйте `.env.example` у `.env` як довідник. Змінні середовища читаються процесами:
- `REAL_ESTATE_API_URL` — Streamlit/Notebook URL (default `http://127.0.0.1:8000`)
- `API_TIMEOUT_SECONDS` — HTTP timeout (15 секунд)
- `DATA_PATH` — CSV датасет
- `MODEL_DIR` — директорія артефактів
- `RANDOM_STATE`, `TARGET_COLUMN` — відтворюваність і назва target

Шляхи за замовчуванням обчислюються відносно файлів проєкту, не поточного робочого каталогу.

## Запуск сервісів
Термінал 1 — з кореня `app_ml_rest_api/`:
```bash
uvicorn api.main:app --reload --port 8000
```
Термінал 2 — з кореня `app_ml_rest_api/`:
```bash
streamlit run streamlit_app/app.py
```
Swagger UI: http://127.0.0.1:8000/docs

## Notebook
З кореня `app_ml_rest_api/`:
```bash
jupyter notebook notebooks/real_estate_api_client.ipynb
```
Notebook звертається лише до REST API. Спочатку запустіть FastAPI.

## Тести
З кореня `app_ml_rest_api/`:
```bash
pytest -q
```

## API
Усі запити й відповіді JSON.
- `GET /health` → `{"status":"ok","model_available":false}`
- `POST /train` body: `{"test_size":0.2,"n_estimators":250,"random_state":42}`. Навчає і зберігає pipeline; повертає MAE, RMSE, R² та кількість рядків.
- `POST /predict` — один об'єкт з ознаками нижче; до навчання повертає HTTP 409.
- `POST /predict/batch` — `{"properties":[{...},{...}]}`; від 1 до 500 об'єктів.
- `GET /model/info` — тип моделі, ознаки, налаштування та метадані навчання.

Ознаки: `area_sqm`, `bedrooms`, `bathrooms`, `city`, `property_type`, `building_age`, `distance_center_km`, `floor`. Цільова змінна: `price`.

### curl приклади
```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/train -H "Content-Type: application/json" -d '{"test_size":0.2,"n_estimators":250,"random_state":42}'
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"area_sqm":65,"bedrooms":2,"bathrooms":1,"city":"Lviv","property_type":"apartment","building_age":10,"distance_center_km":3,"floor":5}'
curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" -d '{"properties":[{"area_sqm":65,"bedrooms":2,"bathrooms":1,"city":"Lviv","property_type":"apartment","building_age":10,"distance_center_km":3,"floor":5},{"area_sqm":90,"bedrooms":3,"bathrooms":2,"city":"Kyiv","property_type":"house","building_age":5,"distance_center_km":4,"floor":2}]}'
curl http://127.0.0.1:8000/model/info
```

## Артефакти
Навчений `models/random_forest_pipeline.joblib` містить і preprocessing, і регресор. `models/model_metadata.json` зберігає параметри, метрики, дату та ознаки. Ці файли створюються після успішного `POST /train`; каталог `models/` не потребує попереднього заповнення.

## Перевірка
У тестах перевіряються health, блокування prediction до навчання, train, одиночний та batch prediction, model info, persistence і відсутність моделі. Детальні фактичні результати перевірки дивіться в супровідному звіті.
