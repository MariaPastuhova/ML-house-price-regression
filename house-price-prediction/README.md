# Прогнозирование стоимости недвижимости

**Проект для практики «Архитектор ИИ»**

Полный цикл ML-проекта: исследовательский анализ данных, feature engineering,
обучение ансамбля регрессионных моделей, проверка метрик и развёртывание модели
через REST API и Docker.

## Датасет

- Источник: [data/table-data/buildings_prices.csv](data/table-data/buildings_prices.csv)
- Размер: 104 000 объектов недвижимости
- Целевая переменная: `price` — стоимость объекта в USD
- Входные признаки: дата продажи `date` и 18 числовых признаков:
  `bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `waterfront`,
  `view`, `condition`, `grade`, `sqft_above`, `sqft_basement`, `yr_built`,
  `yr_renovated`, `zipcode`, `lat`, `long`, `sqft_living15`, `sqft_lot15`

## Структура репозитория

```text
├── README.md                 # Описание проекта и инструкции запуска
├── requirements.txt          # Зависимости Python
├── Dockerfile                # Docker-образ для API (Python 3.10)
├── .gitignore                # Игнорируемые файлы
├── config.yaml               # Конфигурация данных, модели и API
│
├── src/                      # Исходный код
│   ├── __init__.py
│   ├── features.py           # Общий feature engineering для train и API
│   ├── train.py              # Обучение и сохранение Pipeline
│   ├── predict.py            # Загрузка модели и инференс
│   ├── api.py                # FastAPI-сервис
│   └── utils.py              # Загрузка данных и конфигурации
│
├── notebooks/                # Jupyter-ноутбуки
│   ├── Project_Transcaucasia.ipynb # Основной EDA, обучение и оценка
│   └── experiments.ipynb       # Подробные эксперименты без сохранения модели
│
├── models/                   # Сериализованные артефакты
│   ├── model.pkl             # Pipeline: признаки + ансамбль
│   └── model_features.pkl    # Список входных признаков API
│
├── tests/                    # Тесты и автопроверка
│   ├── evaluate.py           # Проверка метрик задания
│   └── test_api.py           # Тесты API
│
└── scripts/                  # Скрипты Docker и REST-проверок
    ├── deploy.sh             # Сборка, запуск и остановка контейнера
    └── test_request.sh       # Запросы /health, /predict и /predict/batch
```

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

Для запуска `.sh`-скриптов в Windows используйте Git Bash или WSL.

### 2. Запуск ноутбука с EDA и обучением

```bash
jupyter notebook notebooks/Project_Transcaucasia.ipynb
```

Основной ноутбук загружает локальный датасет, выполняет EDA, создаёт признаки,
сравнивает baseline с бустингами и сохраняет `models/model.pkl` вместе с
`models/model_features.pkl`.

Для обучения из командной строки используется тот же пайплайн:

```bash
python -m src.train
```

Ноутбук `notebooks/experiments.ipynb` предназначен для расширенного EDA,
подбора гиперпараметров и анализа XGBoost; модель в нём не сохраняется.

### 3. Запуск API

Локально через uvicorn:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Или через Docker:

```bash
docker build -t housing-price-api:local .
docker run --rm -p 8000:8000 housing-price-api:local
```

Готовый сценарий развёртывания:

```bash
bash scripts/deploy.sh --restart
```

### 4. Тестирование API

```bash
# Health check
curl http://localhost:8000/health

# Все подготовленные запросы
bash scripts/test_request.sh

# Отдельные проверки
bash scripts/test_request.sh --health
bash scripts/test_request.sh --predict
bash scripts/test_request.sh --batch
```

Автоматические тесты API запускаются командой:

```bash
pytest tests/test_api.py -v
```

## Эндпойнты API

| Метод | Путь | Описание |
| ---------- | -------------- | ----------------------------------------------------------- |
| GET | `/health` | Проверка состояния сервиса и загрузки модели |
| POST | `/predict` | Предсказание для одного объекта |
| POST | `/predict/batch` | Пакетное предсказание для 1–1000 объектов |

Документация Swagger: [http://localhost:8000/docs](http://localhost:8000/docs)

Поле `date` обязательно и передаётся в формате `YYYYMMDDTHHMMSS`, например
`20141013T000000`. Остальные поля запроса соответствуют 18 числовым признакам
датасета. Feature transformer извлекает из даты год, месяц, квартал и день
года, а также создаёт дополнительные признаки возраста, площадей, качества и
географического расстояния.

Пример запроса:

```json
{
  "date": "20141013T000000",
  "bedrooms": 3,
  "bathrooms": 1.0,
  "sqft_living": 1180,
  "sqft_lot": 5650,
  "floors": 1.0,
  "waterfront": 0,
  "view": 0,
  "condition": 3,
  "grade": 7,
  "sqft_above": 1180,
  "sqft_basement": 0,
  "yr_built": 1955,
  "yr_renovated": 0,
  "zipcode": 98178,
  "lat": 47.5112,
  "long": -122.257,
  "sqft_living15": 1340,
  "sqft_lot15": 5650
}
```

## Модель

- **Тип:** регрессия, ансамбль `VotingRegressor`.
- **Компоненты:** два `HistGradientBoostingRegressor` с функциями потерь
  Poisson и squared error, регрессор с log-transform целевой переменной и
  `XGBRegressor`.
- **Feature engineering:** 32 числовых признака, включая календарные признаки
  даты, возраст дома, признаки ремонта, отношения площадей, взаимодействия
  `grade` и площади, а также расстояние до Seattle.
- **Ограничения:** используются только табличные модели и бустинги; CNN, RNN,
  TensorFlow и PyTorch не применяются.

На отложенной части датасета при `random_state=42` получены следующие значения:

- R²: `0.6324`
- MAE: `131 989 USD`
- RMSE: `219 806 USD`

Модель проходит установленные пороги: R² > 0.5, MAE ≤ 160 000 и RMSE ≤ 250 000.
