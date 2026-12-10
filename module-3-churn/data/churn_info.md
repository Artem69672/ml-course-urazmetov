# 📊 Telco Customer Churn — описание датасета

**Источник:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
**Локальная копия:** канонический IBM-репозиторий; структура совпадает с Kaggle-версией.  
**Файл:** `telco_churn.csv` (7043 × 21)  
**Целевая переменная:** `Churn` (Yes / No)  
**Дисциплина:** Машинное обучение (продвинутый уровень)  
**Модуль:** 3 — Ансамблевые методы  
**Студент:** Уразметов Артём Русланович, АСОиУбз-23-2 (ЗФО)  
**Дата сдачи:** 2026-12-10

## 🧭 Что это за данные

Один срез клиентов телеком-компании: демография, подключённые услуги, параметры аккаунта
и факт оттока. Задача — предсказать вероятность ухода, чтобы отдел удержания мог
расставить приоритеты. Это бинарная классификация с умеренным дисбалансом.

## 🧱 Структура

| Параметр | Значение |
|---|---:|
| Строк | 7043 |
| Столбцов | 21 |
| Признаков | 19 + `customerID` + `Churn` |
| Числовых | 3 (`SeniorCitizen`, `tenure`, `MonthlyCharges`) |
| Категориальных | 16 |
| Пропуски | `TotalCharges` — 11 пустых строк (0.16%) |
| Дубликаты | 0 |
| Уникальных `customerID` | 7043 |

## ⚖️ Баланс классов

| Класс | Количество | Доля |
|---|---:|---:|
| No (остался) | 5174 | 73.46% |
| Yes (ушёл) | 1869 | 26.54% |

Accuracy 0.735 достигается тривиальным «все останутся», поэтому основная метрика —
ROC-AUC, а PR-AUC/F1/Recall важны для рабочего порога.

## 🧾 Ключевые признаки

| Столбец | Тип | Описание |
|---|---|---|
| `customerID` | str | ID клиента; в модель не входит |
| `gender` | str | Female / Male |
| `SeniorCitizen` | int | 0/1 |
| `Partner`, `Dependents` | str | семья / иждивенцы |
| `tenure` | int | месяцев с компанией |
| `PhoneService`, `MultipleLines` | str | телефонные услуги |
| `InternetService` | str | DSL / Fiber optic / No |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport` | str | сервисы |
| `StreamingTV`, `StreamingMovies` | str | стриминг |
| `Contract` | str | Month-to-month / One year / Two year |
| `PaperlessBilling` | str | электронный счёт |
| `PaymentMethod` | str | способ оплаты |
| `MonthlyCharges` | float | ежемесячная плата, $ |
| `TotalCharges` | str → float | общая сумма; 11 пустых строк |
| `Churn` | str | целевая: Yes / No |

## 🕳️ Пропуски

11 пустых `TotalCharges` — все клиенты с `tenure=0` (новые). Заполнение **0** логичнее
медианы: у них ещё не было платежей. Других пропусков нет.

## 🧬 Feature Engineering

- `TenureYears = tenure / 12`
- `AvgMonthlyCharge = TotalCharges / (tenure + 1)`
- `IsNewClient = (tenure <= 6)`
- `HasMultipleServices` — число услуг со значением `Yes` среди 8 сервисов

Кодирование: 15 категориальных признаков → `LabelEncoder`; `customerID` удалён;
`Churn` → 0/1. `StandardScaler` обучается на train и сохраняется для inference.

## 📈 Бизнес-закономерности

| Сегмент | Доля оттока |
|---|---:|
| Contract = Month-to-month | 42.71% |
| Contract = One year | 11.27% |
| Contract = Two year | 2.83% |
| InternetService = Fiber optic | 41.89% |
| InternetService = DSL | 18.96% |
| InternetService = No | 7.40% |
| TechSupport = No | 41.64% |
| TechSupport = Yes | 15.17% |
| PaymentMethod = Electronic check | 45.29% |
| PaymentMethod = Bank transfer (automatic) | 16.71% |
| Tenure 0–6 месяцев | 52.94% |
| Tenure 49+ месяцев | 9.51% |

## ⚠️ Ограничения

- Это наблюдательные данные одного оператора; ассоциации не равны причинным эффектам.
- `Contract`, `tenure`, `InternetService` и `TechSupport` коррелируют между собой;
  SHAP-вклады нельзя складывать как независимые эффекты.
- 11 клиентов с `tenure=0` имеют `TotalCharges=0`; это осмысленное правило, а не
  восстановление утраченных значений.
- Модель нельзя использовать для дискриминационных решений; churn-скоринг требует
  аудита на смещения и проверки на новых когортах.
