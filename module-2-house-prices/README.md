# 🏛️ Module 2 — House Prices: оценочный журнал регрессии

**Автор:** Уразметов Артём Русланович  
**Группа:** АСОиУбз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2026/2027  
**Дата сдачи:** 2026-12-09  
**Репозиторий:** https://github.com/Artem69672/ml-course-urazmetov  
**Ноутбук:** [`notebook.ipynb`](./notebook.ipynb)

> 🧭 **Формат «оценочный журнал».** Ноутбук ведёт читателя по вахтам: паспорт объекта →
> карта дефектов → лист решений → протокол испытаний → интерпретация → артефакты.
> Это не просто `fit()` и `predict()`, а журнал компромиссов и проверок.

## 🎯 Задача

Регрессия: предсказать `SalePrice` — цену продажи дома в долларах. Датасет Ames Housing
(1460 train / 1459 test). Целевая переменная логарифмируется (`log1p`) из-за сильной
правосторонней асимметрии: `skew` падает с **1.8829** до **0.1213**. Основная метрика —
**R² log** и **RMSE log**; дополнительно смотрю RMSE/MAE в долларах, чтобы результат был
понятен заказчику.

## 📊 Результаты на отложенной выборке

Выборка: 20% train, `random_state=42` — **1166 строк обучения** (после удаления 2 выбросов)
и **292 строки проверки**. Модели обучаются на `log1p(SalePrice)`, метрики в долларах
получены через `expm1`. Порог классификации не используется — это регрессия.

| Модель | RMSE log | MAE log | R² log | RMSE $ | R² $ | 5-fold CV RMSE log | 5-fold CV R² log |
|--------|---------:|--------:|-------:|-------:|-----:|-------------------:|-----------------:|
| 🥇 **Lasso** | **0.1192** | **0.0816** | **0.9238** | **$21,489** | **0.9398** | **0.1122 ± 0.0040** | **0.9174 ± 0.0034** |
| 🌿 ElasticNet | 0.1206 | 0.0822 | 0.9221 | $21,806 | 0.9380 | 0.1116 ± 0.0043 | 0.9183 ± 0.0034 |
| 🚀 XGBoost (bonus) | 0.1230 | 0.0802 | 0.9190 | $24,132 | 0.9241 | 0.1135 ± 0.0025 | 0.9154 ± 0.0019 |
| 🪵 Ridge | 0.1232 | 0.0847 | 0.9186 | $21,911 | 0.9374 | 0.1156 ± 0.0043 | 0.9123 ± 0.0034 |
| 📐 Linear Regression | 0.1245 | 0.0881 | 0.9169 | $22,436 | 0.9344 | 0.1371 ± 0.0109 | 0.8765 ± 0.0153 |

> 📌 Точные значения, CV, интервалы и параметры — в [`models/metrics.json`](./models/metrics.json).
> **Lasso** выбрана как champion: лучший R² log на holdout, RMSE/MAE в долларах, прозрачные
> коэффициенты и отбор 104 из 257 признаков. ElasticNet идёт почти вплотную; XGBoost
> на 1166 строках уступает линейным моделям.

### 🧪 Устойчивость и отбор

- 95% бутстрэп-интервал R² log для Lasso: **[0.8973; 0.9439]**.
  На 292 домах он широкий: разница Lasso/ElasticNet в 0.0017 R² статистически не убедительна.
- Lasso обнулил **153** из **257** признаков; осталось
  **104** значимых. Это одновременно модель и отбор признаков.
- В `submission.csv` добавлен защитный cap на уровне **$755,000**
  (max `SalePrice` в train): один экстремальный test-дом иначе получил бы прогноз выше
  $1.9 млн. В validation cap не применялся, поэтому метрики честные.

### ⏱️ Время обучения

| Модель | Время | Комментарий |
|--------|-------|-------------|
| Linear Regression | 0.042 с | без штрафа |
| Ridge | 1.130 с | GridSearchCV по `alpha` |
| Lasso | 8.180 с | GridSearchCV по `alpha` |
| ElasticNet | 19.230 с | GridSearchCV по `alpha`, `l1_ratio` |
| XGBoost | 0.960 с | 800 деревьев, без early stopping |

## 🧬 Признаки и подготовка

Использовано **257 признаков**:

- инженерные: `TotalSF`, `TotalBath`, `TotalPorch`, `HouseAge`, `RemodAge`,
  `IsRemodeled`, `HasPool`, `HasGarage`, `Has2ndFloor`, `HasFireplace`,
  `OverallQual_TotalSF`, `GarageAge`;
- исходные числовые: площади, качество, гараж, подвал, участок, месяцы продажи;
- порядковые: `ExterQual`, `KitchenQual`, `BsmtQual`, `GarageQual` и др. — ручной
  mapping `None < Po < Fa < TA < Gd < Ex`;
- номинальные: `Neighborhood`, `MSZoning`, `SaleType`, `SaleCondition` и др. — One-Hot.

Ключевые решения:

- 🕳️ **Структурные пропуски** (`PoolQC`, `Alley`, `Fence`, `FireplaceQu`, `Garage*`,
  `Bsmt*`) заполняются `"None"` / `0`: это отсутствие объекта, а не потеря данных.
- 📍 **`LotFrontage`** — медиана по `Neighborhood`, fallback — глобальная медиана train.
- 🧹 **Остальные пропуски** — медиана/мода, вычисленные только по development-части.
- 🚫 **Выбросы**: `GrLivArea > 4000` и `SalePrice < 300000` — два дома Ames (Id 524, 1299),
  удалены только из train. IQR даёт 31 «выброс», но большие дома могут быть легитимными.
- 📉 **`SalePrice`** → `log1p`; обратное преобразование — `expm1`.
- ✂️ **Годы** `YearBuilt`, `YearRemodAdd`, `YrSold`, `GarageYrBlt` заменены на возрасты
  `HouseAge`, `RemodAge`, `GarageAge`, чтобы уменьшить мультиколлинеарность.
- ⚖️ **`StandardScaler`** — только для линейных моделей; XGBoost обучается на сырых признаках.

## 🚀 Быстрый старт

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = "https://raw.githubusercontent.com/Artem69672/ml-course-urazmetov/main/module-2-house-prices"

model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/preprocessing.json").json()
base_house = requests.get(f"{BASE_URL}/models/base_house.json").json()
metrics = requests.get(f"{BASE_URL}/models/metrics.json").json()

print("Модель:", metrics["meta"]["selected_model_label"])
print("Признаков:", len(features))
print("R² log:", round(metrics["lasso"]["r2_log"], 4))
```

Полная функция `predict_price()` и проверка совпадения прогнозов — в ноутбуке,
разделы 9 и 11.

## 📁 Структура модуля

```
module-2-house-prices/
├── 📓 notebook.ipynb
├── 🧾 README.md
├── 🐍 requirements.txt
├── 🏠 data/
│   ├── train.csv
│   ├── test.csv
│   ├── submission.csv
│   └── house_prices_info.md
├── 🤖 models/
│   ├── lr_model.pkl
│   ├── ridge_model.pkl
│   ├── lasso_model.pkl
│   ├── enet_model.pkl
│   ├── xgb_model.pkl
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_cols.json
│   ├── preprocessing.json
│   ├── base_house.json
│   ├── feature_importance.json
│   ├── metrics.json
│   └── run_info.json
└── 🖼️ examples/
    ├── target_distribution.png
    ├── missing_values.png
    ├── correlation_heatmap.png
    ├── eda_plots.png
    ├── outliers.png
    ├── predictions_scatter.png
    ├── residuals.png
    ├── model_comparison.png
    └── feature_importance.png
```

## 🛠️ Воспроизведение

```bash
cd module-2-house-prices
python -m venv .venv
# 🪟 Windows: .venv\Scripts\activate
# 🐧 Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 🌐 Интерактивный запуск (нужен установленный Jupyter Notebook/Lab):
python -m jupyter notebook notebook.ipynb

# 🤖 Headless-проверка без открытия браузера:
python -m jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook.ipynb
```

Ноутбук использует относительные пути и должен запускаться из папки `module-2-house-prices/`.
При повторном запуске артефакты перезапишутся; метрики детерминированы при `random_state=42`,
а время обучения зависит от машины. Данные взяты из публичного зеркала Kaggle-датасета и
сверены с OpenML-версией Ames Housing по `Id`, `SalePrice` и всем 79 признакам.

## ⚠️ Ограничения

- 📏 1460 train и 292 validation — небольшая выборка; доверительный интервал R² широкий,
  разница между Lasso и ElasticNet статистически не убедительна.
- 🏛️ Ames, Iowa, 2006–2010 — исторический локальный рынок; коэффициенты нельзя переносить
  на другой город или современный рынок без переобучения.
- 🧱 Пропуски `Cabin`/`PoolQC`/`Garage*` — структурные; предположение «NaN = нет объекта»
  обосновано описанием датасета, но остаётся предположением.
- 📈 Lasso — линейная модель: она гладко экстраполирует и может завысить цену на
  экстремальном объекте. Поэтому в submission добавлен cap; для production нужен
  мониторинг дрейфа и ручная проверка выбросов.
- 🔗 `OverallQual`, `TotalSF`, `GrLivArea`, `GarageCars`/`GarageArea` коррелируют;
  коэффициенты Lasso нельзя складывать как независимые причинные эффекты.
- 🚫 Датасет нельзя использовать для дискриминационных решений о людях или как
  единственный источник оценки реальной недвижимости.
