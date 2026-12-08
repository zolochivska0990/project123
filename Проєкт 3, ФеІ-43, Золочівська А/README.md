# Credit Scoring POC — Проєкт 3

Навчальний proof of concept для оцінювання ризику дефолту за заявкою на кредит.
**Усі записи датасету синтетичні**, мітка `default` створена програмною ймовірнісною
залежністю. Результати не є оцінкою реального кредитного ризику і не призначені
для ухвалення фінансових рішень.

## Структура
- `data/credit_applications.csv` — згенерований набір даних (2000 рядків).
- `src/generate_data.py` — генератор даних.
- `src/train.py` — EDA-артефакти, навчання та порівняння трьох моделей.
- `models/` — збережений sklearn Pipeline та метрики.
- `api/main.py` — FastAPI REST API.
- `app/streamlit_app.py` — вебінтерфейс.
- `reports/` — матриця помилок і permutation importance.
- `tests/` — тести API.

## Запуск локально (Python 3.11 рекомендовано)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
```

Запуск API:
```bash
uvicorn api.main:app --reload
```
Swagger: http://127.0.0.1:8000/docs

Запуск інтерфейсу в іншому терміналі:
```bash
streamlit run app/streamlit_app.py
```

Тести:
```bash
pytest -q
```

Docker:
```bash
docker compose up --build
```
API буде доступне на `http://localhost:8000`.

## API приклад
`POST /predict`
```json
{
  "age": 30,
  "annual_income": 30000,
  "loan_amount": 10000,
  "employment_years": 4,
  "debt_to_income": 0.3,
  "credit_history_years": 5,
  "previous_defaults": 0,
  "employment_type": "employed",
  "home_ownership": "rent"
}
```

## Методика
Цільова змінна: `default` (1 — синтетично згенерований дефолт, 0 — відсутність дефолту).
Розбиття: stratified hold-out, 75% train / 25% test, `random_state=42`.
Передобробка: медіанна імпутація числових ознак, найчастіша категорія та One-Hot Encoding
для категоріальних ознак. Передобробка входить у sklearn Pipeline, отже однакова
для навчання та inference.

Порівнюються DecisionTreeClassifier, RandomForestClassifier та
HistGradientBoostingClassifier. Основна метрика вибору — ROC-AUC; додатково
обчислюються accuracy, precision, recall та F1.

## Обмеження та етика
Синтетична мітка не моделює справжні рішення банку. Набір не проходив незалежної
перевірки репрезентативності. У POC не реалізовані калібрування ймовірностей,
перевірка справедливості для захищених груп, моніторинг дрейфу, автентифікація API
та production-контроль. Не можна використовувати результат як єдину підставу
для схвалення чи відмови у кредиті.
