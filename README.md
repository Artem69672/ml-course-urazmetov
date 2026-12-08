# 🎓 ML Course — лабораторный журнал

**Студент:** Уразметов Артём Русланович  
**Группа:** АСОиУбз-23-2 (ЗФО)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Учебный год:** 2026/2027

> Это репозиторий-журнал, а не свалка ноутбуков. Каждый модуль лежит в отдельной папке
> и содержит не только отчёт, но и данные, обученные модели, метрики и краткую запись
> о принятых решениях. История ведётся по принципу «один модуль — один осмысленный коммит».

## 📚 Модули курса

| # | Папка | Тема | Статус | Ссылка |
|---|-------|------|--------|--------|
| 1 | `module-1-titanic` | EDA + бинарная классификация | ✅ Готово | [Открыть](./module-1-titanic/) |
| 2 | `module-2-house-prices` | Предобработка + регрессия | ⏳ Ожидается | — |
| 3 | `module-3-churn` | Ансамблевые методы | ⏳ Ожидается | — |

## 📊 Сводная таблица результатов

| Модуль | Финальная модель | Основная метрика | Дополнительно | Дата сдачи |
|--------|------------------|------------------|---------------|------------|
| 1 | **Logistic Regression** | ROC-AUC = **0.8708** | Accuracy = 0.8436; F1 = 0.7971; 5-fold CV = 0.8752 ± 0.0228 | 2026-12-08 |
| 2 | — | — | — | — |
| 3 | — | — | — | — |

## 📁 Что лежит внутри модуля

```
module-1-titanic/
├── notebook.ipynb          # 📓 отчёт из 14 разделов + выполненные ячейки
├── README.md               # 🧾 паспорт модуля и быстрый старт
├── requirements.txt        # 🐍 зависимости Python
├── data/
│   ├── 🚢 train.csv
│   ├── 🚢 test.csv
│   ├── 📤 submission.csv      # прогноз для 418 пассажиров test
│   └── 🧾 titanic_info.md     # описание датасета и словарь признаков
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

## 🔗 Быстрые ссылки

- 📓 [Ноутбук модуля 1](./module-1-titanic/notebook.ipynb)
- 📈 [Метрики модуля 1](./module-1-titanic/models/metrics.json)
- 🧾 [Список признаков](./module-1-titanic/models/feature_cols.json)
- 🚢 [Описание датасета](./module-1-titanic/data/titanic_info.md)
- 📤 [Submission для test](./module-1-titanic/data/submission.csv)

## 🛠️ Воспроизведение

```bash
git clone https://github.com/Artem69672/ml-course-urazmetov.git
cd ml-course-urazmetov/module-1-titanic
python -m venv .venv
# 🪟 Windows: .venv\Scripts\activate
# 🐧 Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 🌐 Интерактивный запуск (нужен установленный Jupyter Notebook/Lab):
python -m jupyter notebook notebook.ipynb

# 🤖 Headless-проверка без открытия браузера:
python -m jupyter nbconvert --to notebook --execute notebook.ipynb --output notebook.ipynb
```
