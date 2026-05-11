# Прогнозування відтоку клієнтів телекомунікаційної компанії

## Мета
Побудувати модель машинного навчання, яка прогнозує ймовірність відтоку клієнта (`churn`) на основі історії користування інтернет-послугами, підписок, договору, рахунків і технічних показників.

## Дані
Файл: `data/internet_service_churn.csv`

Основні поля:
- `is_tv_subscriber` — чи має клієнт TV-підписку;
- `is_movie_package_subscriber` — чи має пакет фільмів;
- `subscription_age` — тривалість підписки;
- `bill_avg` — середній рахунок;
- `reamining_contract` — залишок контракту;
- `service_failure_count` — кількість збоїв сервісу;
- `download_avg`, `upload_avg` — середні показники трафіку;
- `download_over_limit` — перевищення ліміту завантаження;
- `churn` — цільова змінна, 1 означає відтік.

## EDA
У проєкті перевіряються:
- розмір датасету;
- пропущені значення;
- баланс класів `churn`;
- кореляції між числовими ознаками;
- графіки `outputs/churn_distribution.png` та `outputs/correlation_heatmap.png`.

## Попередня обробка
- `id` видаляється, бо це технічний ідентифікатор, а не корисна бізнес-ознака.
- Пропущені значення заповнюються медіаною через `SimpleImputer`.
- Для логістичної регресії використовується стандартизація `StandardScaler`.
- У цьому датасеті всі ознаки числові, тому One-Hot Encoding не потрібен.

## Моделі
Перевіряються моделі:
- Logistic Regression;
- Random Forest;
- Gradient Boosting;
- Tuned Random Forest з `GridSearchCV`.

Основні метрики:
- Accuracy;
- Precision;
- Recall;
- F1-score.

Найкраща модель зберігається у `models/churn_model.pkl`.

## Запуск локально
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Прогноз через консоль
```bash
python predict.py --json '{"is_tv_subscriber":1,"is_movie_package_subscriber":0,"subscription_age":5,"bill_avg":20,"reamining_contract":0,"service_failure_count":0,"download_avg":10,"upload_avg":2,"download_over_limit":0}'
```

## Docker
```bash
docker build -t churn-predictor .
docker run -p 8501:8501 churn-predictor
```

Після запуску відкрийте у браузері:
```text
http://localhost:8501
```

## Висновок
Модель дозволяє оцінити ризик відтоку клієнта і може бути використана для пріоритизації клієнтів, яким варто запропонувати знижку, новий тариф або підтримку.
