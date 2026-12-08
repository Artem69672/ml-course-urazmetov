# 🚢 Module 1 — Titanic: EDA и бинарная классификация

**Автор:** Уразметов Артём Русланович  
**Группа:** АСОиУбз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2026/2027  
**Дата сдачи:** 2026-12-08  
**Репозиторий:** https://github.com/Artem69672/ml-course-urazmetov  
**Ноутбук:** [`notebook.ipynb`](./notebook.ipynb)

> 🧭 **Формат «бортовой журнал».** Ноутбук ведёт читателя по вахтам: исходная обстановка →
> карта пропусков → решения по подготовке → обучение → проверка → интерпретация → артефакты.
> Это не просто набор ячеек, а журнал компромиссов и проверок.

## 🎯 Задача

Бинарная классификация: предсказать `Survived` (0 — погиб, 1 — выжил) по данным пассажира.
Классы несбалансированы: **61.62% / 38.38%**, поэтому основная метрика — **ROC-AUC**.
Дополнительно смотрю Precision, Recall и F1: цена False Negative в задаче спасения выше,
чем цена False Positive, но полностью жертвовать точностью нельзя.

## 📊 Результаты на отложенной выборке

Выборка: 20% train, `random_state=42`, стратификация по `Survived` — **712 строк обучения**
и **179 строк проверки**. Порог классификации — **0.5**.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | 5-fold CV ROC-AUC |
|--------|---------:|----------:|-------:|---:|--------:|------------------:|
| 🥇 **Logistic Regression** | **0.8436** | **0.7971** | **0.7971** | **0.7971** | **0.8708** | 0.8752 ± 0.0228 |
| 🌳 Decision Tree | 0.8045 | 0.8696 | 0.5797 | 0.6957 | 0.8532 | 0.8685 ± 0.0173 |
| 🌲 Random Forest | 0.8212 | 0.7937 | 0.7246 | 0.7576 | 0.8545 | 0.8800 ± 0.0231 |
| 🚀 HistGradientBoosting | 0.8045 | 0.7576 | 0.7246 | 0.7407 | 0.8424 | 0.8901 ± 0.0215 |

### 🧪 Устойчивость и порог

- 📏 95% бутстрэп-интервал ROC-AUC для LR: **[0.8045; 0.9271]**.
  На 179 строках он широкий — различия между моделями в 0.01–0.02 ROC-AUC не стоит
  переинтерпретировать.
- 🎚️ OOF-порог, максимизирующий F1 на train, получился **0.46**, но на validation он не улучшил
  Accuracy/Precision/F1 относительно 0.5. Поэтому выбран **0.5** — без подгонки под validation.
  Эксперимент сохранён в `metrics.json` как диагностика, а не как итоговая настройка.

### ⏱️ Время обучения

| Модель | Время | Комментарий |
|--------|-------|-------------|
| Logistic Regression | 0.015 с | scaler + L2-регуляризация |
| 🌳 Decision Tree | 5.619 с | GridSearchCV: 120 комбинаций × 5 фолдов |
| 🌲 Random Forest | 0.999 с | 500 деревьев |
| 🚀 HistGradientBoosting | 0.210 с | 250 итераций |

## 🧬 Признаки и подготовка

Использовано **17 признаков**:

```
Pclass, Sex_Encoded, Age, SibSp, Parch, Fare_Log,
Family_Size, Is_Alone, Has_Cabin, Age_Group,
Embarked_Q, Embarked_S,
Title_Master, Title_Miss, Title_Mr, Title_Mrs, Title_Rare
```

Ключевые решения:

- 🏷️ `Title` извлекается из `Name` и сводит редкие титулы в `Rare`: это компактнее и сильнее,
  чем сырое имя.
- 🩹 `Age` заполняется медианой по `Title`, `Fare` — медианой по `Pclass`, `Embarked` — модой train.
- 🚫 `Cabin` (77.10% пропусков) не восстанавливается; остаётся бинарный `Has_Cabin`.
- 📉 `Fare_Log = log1p(Fare)` уменьшает правый хвост (`skew ≈ 4.79`).
- 👨‍👩‍👧 `Family_Size = SibSp + Parch + 1`, `Is_Alone = (Family_Size == 1)`.
- 🔤 `Sex` — `LabelEncoder` (female=0, male=1), `Embarked` и `Title` — One-Hot.
- ⚖️ `StandardScaler` применяется только к Logistic Regression; деревьям масштаб не нужен.
- ✂️ Split train/validation сделан **до** расчёта медиан и мод, чтобы не было утечки.

## 🚀 Быстрый старт

```python
import json
from io import BytesIO

import joblib
import requests

BASE_URL = "https://raw.githubusercontent.com/Artem69672/ml-course-urazmetov/main/module-1-titanic"

lr = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
le_sex = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
prep = requests.get(f"{BASE_URL}/models/preprocessing.json").json()
metrics = requests.get(f"{BASE_URL}/models/metrics.json").json()

print("Признаки:", features)
print("Порог:", metrics["meta"]["working_threshold"])
print("ROC-AUC:", round(metrics["logistic_regression"]["roc_auc"], 4))
```

Полная функция `predict_passenger()` и проверка совпадения предсказаний — в ноутбуке,
разделы 9 и 11.

## 📁 Структура модуля

```
module-1-titanic/
├── 📓 notebook.ipynb
├── 🧾 README.md
├── 🐍 requirements.txt
├── 🚢 data/
│   ├── train.csv
│   ├── test.csv
│   ├── submission.csv
│   └── titanic_info.md
├── 🤖 models/
│   ├── lr_model.pkl
│   ├── dt_model.pkl
│   ├── rf_model.pkl
│   ├── hgb_model.pkl
│   ├── scaler.pkl
│   ├── le_sex.pkl
│   ├── feature_cols.json
│   ├── preprocessing.json
│   ├── feature_importance.json
│   ├── metrics.json
│   └── run_info.json
└── 🖼️ examples/
    ├── missing_values.png
    ├── eda_plots.png
    ├── correlation_heatmap.png
    ├── feature_effects.png
    ├── confusion_matrices.png
    ├── roc_curves.png
    ├── precision_recall.png
    ├── threshold_analysis.png
    ├── model_comparison.png
    └── feature_importance.png
```

## 🛠️ Воспроизведение

```bash
cd module-1-titanic
python -m venv .venv
# 🪟 Windows: .venv\Scripts\activate
# 🐧 Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 🌐 Интерактивный запуск (нужен установленный Jupyter Notebook/Lab):
python -m jupyter notebook notebook.ipynb

# 🤖 Headless-проверка без открытия браузера:
python -m jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook.ipynb
```

Ноутбук использует относительные пути и должен запускаться из папки `module-1-titanic/`.
При повторном запуске артефакты перезапишутся; метрики детерминированы при `random_state=42`,
а время обучения зависит от машины.
