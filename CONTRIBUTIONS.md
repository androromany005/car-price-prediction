# Project Contributions

This project was developed as part of the **Route AI/ML Diploma Final Project**.

## Andrew Romany — Machine Learning Engineer & Full-Stack ML Developer

### 1. Data Analysis & Feature Engineering
- Acquired and validated the real-world CarDekho used cars dataset (`data/used_cars.csv`, ~4,340 records) with standardized snake_case schema.
- Conducted comprehensive Exploratory Data Analysis (EDA) in `car_price_prediction.ipynb`, examining target skewness (standard and log-transformed `selling_price`), mileage distributions, brand/fuel/transmission price breakdowns, and numerical feature correlations.
- Cleaned duplicate rows, extracted normalized car `brand` names with rare-brand consolidation (`Other` for brands with `<10` occurrences), and applied domain-sensible IQR filtering to remove extreme outliers while preserving realistic market listings.
- Engineered predictive domain features: `car_age` (`2026 - year`) and `km_per_year` (`km_driven / max(car_age, 1)`), and constructed a `ColumnTransformer` preprocessing pipeline (`OneHotEncoder` + `StandardScaler`).

### 2. Model Training & Hyperparameter Tuning
- Implemented and benchmarked multiple regression baselines and ensemble models: `LinearRegression`, `RandomForestRegressor`, and `GradientBoostingRegressor`.
- Validated generalization performance via 5-fold cross-validation (`R²`) across all candidate models.
- Performed hyperparameter optimization using `RandomizedSearchCV` (`cv=5`, `n_iter=15`) on `RandomForestRegressor` to select the production model.
- Evaluated final models using `R²`, `MAE`, and `RMSE`, generated diagnostic visualizations (Actual vs. Predicted and Residuals Distribution), and serialized `model/preprocessor.pkl`, `model/car_price_model.pkl`, and `model/metadata.json`.

### 3. Streamlit Application Architecture
- Architected a clean, modular Python inference package (`model/__init__.py`, `model/preprocess.py`, `model/predict.py`) with CWD-independent path resolution and module-level model caching.
- Implemented uncertainty-aware predictions computing lower/upper confidence bounds from individual decision tree estimators in the Random Forest ensemble, alongside human-readable valuation insights (`car_age`, `km_per_year`, `transmission`, `fuel`).
- Built an interactive, responsive Streamlit web interface (`app.py`) dynamically synced with `model/metadata.json`, featuring robust error handling, formatted INR pricing metrics, confidence intervals, and valuation insights.

### 4. Documentation & Testing
- Authored project documentation (`README.md`, `CONTRIBUTIONS.md`), dependency specification (`requirements.txt`), and deployment-ready `.gitignore` configuration.
- Executed end-to-end automated verification: full headless notebook execution (`jupyter nbconvert --execute --inplace`), multi-scenario inference smoke tests, and headless Streamlit server health checks.
