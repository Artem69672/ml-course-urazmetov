# 🏠 House Prices — описание датасета

**Источник:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)  
**Локальная копия:** публичное зеркало Kaggle-датасета; сверена с OpenML Ames Housing по `Id`, `SalePrice` и всем 79 признакам.  
**Файлы:** `train.csv` (1460 × 81), `test.csv` (1459 × 80)  
**Целевая переменная:** `SalePrice` (цена продажи, $)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Модуль:** 2 — Предобработка данных и регрессия  
**Студент:** Уразметов Артём Русланович, АСОиУбз-23-2 (ЗФО)  
**Дата сдачи:** 2026-12-09

## 🧭 Что это за данные

Ames Housing Dataset — 1460 сделок с домами в Ames, Iowa (2006–2010). 79 признаков описывают
участок, дом, подвал, гараж, качество отделки, район и условия сделки. Задача — предсказать
непрерывную цену `SalePrice`, поэтому это регрессия, а не классификация. Датасет небольшой,
с мультиколлинеарностью, пропусками и сильной правосторонней асимметрией целевой переменной.

## 🧱 Структура

| Файл | Строк | Столбцов | Что внутри |
|------|------:|---------:|------------|
| 📄 `train.csv` | 1460 | 81 | 79 признаков + `Id` + `SalePrice` |
| 📄 `test.csv` | 1459 | 80 | 79 признаков + `Id`, без целевой |

Числовых признаков: 36 (+ `Id` и `SalePrice`). Категориальных: 43.
Пропуски: 19 столбцов в train (7829 значений), 33 столбца в test (7878 значений).

## 🎯 Целевая переменная

| Статистика | Значение |
|---|---:|
| count | 1460 |
| mean | $180 921 |
| std | $79 442 |
| min | $34 900 |
| 25% | $129 975 |
| median | $163 000 |
| 75% | $214 000 |
| max | $755 000 |
| skew | **1.8829** |
| kurtosis | **6.5363** |
| skew после `log1p` | **0.1213** |

`log1p(SalePrice)` — обязательный шаг: без него квадратичная ошибка доминируется дорогими
домами, а остатки сильно неоднородны.

## 🧾 Ключевые признаки

| Столбец | Тип | Описание |
|---|---|---|
| `Id` | int | идентификатор дома; в модель не входит |
| `SalePrice` | float | целевая цена, $ |
| `OverallQual` | int (1–10) | общее качество материалов и отделки |
| `GrLivArea` | float | жилая площадь над землёй, кв. футы |
| `TotalBsmtSF` | float | площадь подвала |
| `1stFlrSF`, `2ndFlrSF` | float | площади первого и второго этажей |
| `Neighborhood` | str | район Ames |
| `YearBuilt`, `YearRemodAdd` | int | год постройки и ремонта |
| `YrSold` | int | год сделки |
| `GarageCars`, `GarageArea` | int/float | гараж: машины и площадь |
| `FullBath`, `HalfBath`, `BsmtFullBath`, `BsmtHalfBath` | int | ванные комнаты |
| `PoolArea`, `Fireplaces` | int | бассейн и камины |
| `SaleCondition` | str | условие сделки (Normal, Partial, Abnorml и др.) |

## 🕳️ Пропуски в train

| Столбец | Пропусков | Доля |
|---|---:|---:|
| `PoolQC` | 1453 | 99.52% |
| `MiscFeature` | 1406 | 96.30% |
| `Alley` | 1369 | 93.77% |
| `Fence` | 1179 | 80.75% |
| `MasVnrType` | 872 | 59.73% |
| `FireplaceQu` | 690 | 47.26% |
| `LotFrontage` | 259 | 17.74% |
| `GarageType` | 81 | 5.55% |
| `GarageYrBlt` | 81 | 5.55% |
| `GarageFinish` | 81 | 5.55% |
| `GarageQual` | 81 | 5.55% |
| `GarageCond` | 81 | 5.55% |
| `BsmtExposure` | 38 | 2.60% |
| `BsmtFinType2` | 38 | 2.60% |
| `BsmtQual` | 37 | 2.53% |
| `BsmtCond` | 37 | 2.53% |
| `BsmtFinType1` | 37 | 2.53% |
| `MasVnrArea` | 8 | 0.55% |
| `Electrical` | 1 | 0.07% |

Интерпретация:
- **Структурные** (`PoolQC`, `Alley`, `Fence`, `MiscFeature`, `FireplaceQu`, `Garage*`,
  `Bsmt*`): `NaN` означает отсутствие объекта → `"None"` / `0`.
- **Случайный** `LotFrontage`: медиана по `Neighborhood`, fallback — глобальная медиана train.
- **Единичные** (`Electrical` и редкие пропуски в test): мода train.

## 🧬 Feature Engineering

- `TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF`
- `TotalBath = FullBath + 0.5·HalfBath + BsmtFullBath + 0.5·BsmtHalfBath`
- `TotalPorch = OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch`
- `HouseAge = YrSold − YearBuilt`, `RemodAge = YrSold − YearRemodAdd`
- `IsRemodeled`, `HasPool`, `HasGarage`, `Has2ndFloor`, `HasFireplace`
- `OverallQual_TotalSF = OverallQual × TotalSF`
- `GarageAge = YrSold − GarageYrBlt` для домов с гаражом, иначе `0`

Порядковые категории (`ExterQual`, `KitchenQual`, `BsmtQual` и др.) кодируются вручную:
`None=0 < Po=1 < Fa=2 < TA=3 < Gd=4 < Ex=5`. Номинальные (`Neighborhood`, `MSZoning`,
`SaleType`, `SaleCondition` и др.) — One-Hot. Итоговая матрица: **257 признаков**.

## ⚠️ Выбросы и ограничения

- Два доменных выброса: `Id=524` (4676 кв. футов, $184 750) и `Id=1299`
  (5642 кв. футов, $160 000). Оба — Edwards, 10 качество; удалены только из train.
- IQR для `GrLivArea` даёт 31 «выброс», но большие дома могут быть легитимными; удалять
  все нельзя.
- Ames — исторический локальный рынок; коэффициенты не являются причинными эффектами и
  не переносятся на современную недвижимость без переобучения.
- В `submission.csv` добавлен cap на уровне max(`SalePrice`) train: линейная модель может
  экстраполировать выше наблюдённого диапазона.
- Датасет нельзя использовать для реальных решений о людях или как единственный источник
  оценки стоимости.
