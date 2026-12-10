# 📡 Module 3 — Customer Churn: ансамблевые методы

**Автор:** Уразметов Артём Русланович  
**Группа:** АСОиУбз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2026/2027  
**Дата сдачи:** 2026-12-10  
**Репозиторий:** https://github.com/Artem69672/ml-course-urazmetov  
**Ноутбук:** [`notebook.ipynb`](./notebook.ipynb)

> 🛰️ **Формат «retention radar».** Ноутбук ведёт читателя по секторам радара:
> сигналы данных → карта риска → ансамблевый отряд → настройка чувствительности →
> SHAP-объяснения → артефакты. Это не просто `fit()` и `predict()`, а журнал
> экспериментов по удержанию клиентов.

## 🎯 Задача

Бинарная классификация: предсказать `Churn` — уйдёт клиент телеком-компании или нет.
Датасет Telco Customer Churn: **7043 клиента**, **19 признаков** + `customerID` + целевая.
Классы несбалансированы: **73.46% / 26.54%**, поэтому основная метрика — **ROC-AUC**,
дополнительно смотрю **PR-AUC**, **F1**, **Recall** и **Precision**.

## 📊 Результаты на отложенной выборке

Выборка: 20% train, `random_state=42`, стратификация по `Churn` — **5634 клиента обучения**
и **1409 клиентов проверки**. Порог в таблице — **0.5**.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | 5-fold CV ROC-AUC | Время |
|--------|---------:|----------:|-------:|---:|--------:|-------:|------------------:|------:|
| 🥇 **LightGBM (Optuna)** | 0.7431 | 0.5102 | 0.8021 | 0.6237 | **0.8472** | **0.6627** | **0.8487 ± 0.0125** | 0.199 с |
| 🧩 Stacking (bonus) | 0.7495 | 0.5187 | 0.7807 | 0.6233 | 0.8430 | 0.6587 | — | 11.5 с |
| 🐈 CatBoost | 0.7665 | 0.5430 | 0.7594 | 0.6332 | 0.8377 | 0.6501 | 0.8383 ± 0.0072 | 2.297 с |
| 🌲 Random Forest | 0.7658 | 0.5428 | 0.7460 | 0.6284 | 0.8373 | 0.6456 | 0.8419 ± 0.0090 | 2.500 с |
| ⚡ XGBoost | 0.7658 | 0.5417 | 0.7647 | 0.6341 | 0.8364 | 0.6475 | 0.8380 ± 0.0098 | 0.407 с |
| 🍃 LightGBM (baseline) | 0.7637 | 0.5451 | 0.6631 | 0.5983 | 0.8281 | 0.6304 | 0.8308 ± 0.0070 | 0.458 с |

> 📌 Точные значения, CV, интервалы и параметры — в [`models/metrics.json`](./models/metrics.json).
> **LightGBM (Optuna)** — production-модель: лучший ROC-AUC/PR-AUC на holdout, 30 trials,
> прирост **+0.0192 ROC-AUC** относительно baseline LightGBM.

### 🎚️ Рабочий порог

Порог **0.55** выбран по out-of-fold прогнозам train, а не по test. На holdout:

| Порог | Accuracy | Precision | Recall | F1 |
|------:|---------:|----------:|-------:|---:|
| 0.50 | 0.7431 | 0.5102 | 0.8021 | 0.6237 |
| **0.55** | **0.7672** | **0.5431** | **0.7754** | **0.6388** |

Порог 0.55 повышает F1 и Accuracy, сохраняя Recall выше 0.77. Для кампании удержания
это разумный компромисс, но окончательный порог должен зависеть от стоимости звонка
и ценности удержанного клиента.

### 🧪 Optuna

- **30 trials**, 5-fold `StratifiedKFold` на train, метрика — ROC-AUC.
- Baseline LightGBM CV ROC-AUC: **0.8308**.
- Optuna LightGBM CV ROC-AUC: **0.8487**.
- Лучшие параметры: `n_estimators=400`, `num_leaves=45`,
  `max_depth=3`, `learning_rate=0.0171`,
  `subsample=0.673`, `colsample_bytree=0.752`,
  `min_child_samples=25`, `reg_alpha=0.1126`,
  `reg_lambda=5.004`.

## 🧬 Признаки и подготовка

Использовано **23 признака**:

- исходные: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`,
  `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`,
  `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`,
  `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`;
- инженерные: `TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices`.

Ключевые решения:

- 🕳️ `TotalCharges` — 11 пустых строк; все клиенты с `tenure=0`, поэтому заполняем **0**,
  а не медианой.
- 🔤 15 категориальных признаков (после перевода `TotalCharges` в numeric) → `LabelEncoder`; словарь сохранён в `label_encoders.pkl`.
- 🚫 `customerID` удалён.
- ⚖️ `StandardScaler` обучен на train и сохранён; используется для всех моделей.
- 🎯 Дисбаланс: `class_weight='balanced'` / `auto_class_weights='Balanced'` /
  `scale_pos_weight` для XGBoost.
- ✂️ Split со стратификацией; encoders/scaler — только по train.

## 🚀 Быстрый старт

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = "https://raw.githubusercontent.com/Artem69672/ml-course-urazmetov/main/module-3-churn"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/preprocessing.json").json()
base = requests.get(f"{BASE_URL}/models/base_customer.json").json()
metrics = requests.get(f"{BASE_URL}/models/metrics.json").json()

print("Модель:", metrics["meta"]["selected_model_label"])
print("Признаков:", len(features))
print("Рабочий порог:", metrics["meta"]["working_threshold"])
```

Полная функция `predict_churn()` и проверка трёх клиентов — в ноутбуке, раздел 12.

## 📁 Структура модуля

```
module-3-churn/
├── 📓 notebook.ipynb
├── 🧾 README.md
├── 🐍 requirements.txt
├── 📊 data/
│   ├── telco_churn.csv
│   ├── churn_info.md
│   └── holdout_predictions.csv
├── 🤖 models/
│   ├── rf_model.pkl
│   ├── xgb_model.pkl
│   ├── lgbm_model.pkl
│   ├── cat_model.pkl
│   ├── best_model.pkl
│   ├── stack_model.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── feature_cols.json
│   ├── preprocessing.json
│   ├── base_customer.json
│   ├── feature_importance.json
│   ├── optuna_best_params.json
│   ├── metrics.json
│   └── run_info.json
└── 🖼️ examples/
    ├── eda_plots.png
    ├── churn_rates.png
    ├── missing_values.png
    ├── correlation_heatmap.png
    ├── feature_importance.png
    ├── confusion_matrices.png
    ├── roc_curves_baseline.png
    ├── precision_recall_baseline.png
    ├── model_comparison_baseline.png
    ├── optuna_history.png
    ├── threshold_analysis.png
    ├── roc_curves.png
    ├── precision_recall.png
    ├── model_comparison.png
    ├── confusion_matrix_best.png
    ├── shap_summary.png
    ├── shap_bar.png
    ├── shap_waterfall.png
    └── shap_dependence.png
```

## 🛠️ Воспроизведение

```bash
cd module-3-churn
python -m venv .venv
# 🪟 Windows: .venv\Scripts\activate
# 🐧 Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 🌐 Интерактивный запуск (нужен установленный Jupyter Notebook/Lab):
python -m jupyter notebook notebook.ipynb

# 🤖 Headless-проверка без открытия браузера:
python -m jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook.ipynb
```

Ноутбук использует относительные пути и должен запускаться из папки `module-3-churn/`.
Optuna делает 30 trials (~40–60 с), поэтому полный прогон занимает несколько минут.
Метрики детерминированы при `random_state=42`; время зависит от машины.

## ⚠️ Ограничения

- 📏 7043 клиента, 1409 holdout — небольшая выборка; доверительный интервал ROC-AUC
  широкий, прирост Optuna может быть частично шумом.
- 🏛️ Telco Customer Churn — один оператор и исторический срез; коэффициенты и SHAP-вклады
  нельзя переносить на другого оператора без переобучения.
- 🔤 LabelEncoder навязал категориям числовой порядок; для деревьев это допустимо, но
  CatBoost с нативными категориями мог бы работать иначе.
- 🎚️ Порог 0.55 выбран по OOF train; для реальной кампании его нужно пересчитывать
  под стоимость FP/FN и проверять на A/B-тесте.
- 🔗 Признаки коррелируют (`tenure` ↔ `TenureYears`, `MonthlyCharges` ↔
  `AvgMonthlyCharge`); SHAP-вклады нельзя складывать как независимые причинные эффекты.
- 🚫 Модель нельзя использовать для дискриминационных решений о клиентах; churn-скоринг
  должен проходить аудит на смещения.
