# 🚗 Used Car Price Prediction — Route AI/ML Diploma Final Project

An end-to-end, production-ready Machine Learning system that predicts fair market resale prices for used cars (in **INR**) from vehicle specifications and ownership history, powered by a tuned **Random Forest Regressor** and an interactive **Streamlit** web application.

---

## 🌐 Deployed App Demo Link

- **[Live Demo on Streamlit Cloud](ADD_STREAMLIT_CLOUD_URL_HERE)**

### Deploying to Streamlit Cloud
1. Push this repository (including `data/used_cars.csv`, `model/preprocessor.pkl`, `model/car_price_model.pkl`, and `model/metadata.json`) to a public GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch (`main`), and main file path `app.py`.
4. Click **Deploy** — Streamlit Cloud will install dependencies from `requirements.txt` and serve the live app immediately.

---

## 📊 Dataset Overview & Features (`data/used_cars.csv`)

The project uses the public **CarDekho Used Cars Dataset** (`4,340` raw listings across `8` columns; `3,484` unique cleaned records retained after deduplication and domain-sensible IQR outlier filtering).

| Feature | Type | Description |
|---|---|---|
| `name` | Categorical (Raw) | Full car make, model, and variant (used to extract `brand`; rare brands `<10` occurrences grouped as `Other`) |
| `year` | Numerical (Raw) | Manufacturing year (`1992`–`2020` in dataset; transformed into `car_age = 2026 - year`) |
| `km_driven` | Numerical | Total distance driven in kilometers |
| `fuel` | Categorical | Fuel type (`Petrol`, `Diesel`, `CNG`, `LPG`, `Electric`) |
| `seller_type` | Categorical | Seller category (`Individual`, `Dealer`, `Trustmark Dealer`) |
| `transmission` | Categorical | Gearbox type (`Manual`, `Automatic`) |
| `owner` | Categorical | Ownership history (`First Owner`, `Second Owner`, `Third Owner`, `Fourth & Above Owner`, `Test Drive Car`) |
| `selling_price` | Target (INR) | Resale listing price in Indian Rupees (INR) |

### Engineered Features
- `car_age = 2026 - year`
- `km_per_year = km_driven / max(car_age, 1)`

---

## 🧠 ML Pipeline & Model Evaluation Summary

1. **Data Cleaning & Preprocessing:** Removed `763` exact duplicates, consolidated `12` rare brands (`<10` rows) into `Other`, applied domain-sensible IQR outlier bounds (`selling_price` in `[10,000, 1,800,000]` INR and `km_driven` in `[500, 252,000]` km, preserving `97.40%` of unique records), and split `80/20` (`random_state=42`).
2. **Feature Transformation:** Built a scikit-learn `ColumnTransformer` with `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` for categorical features and `StandardScaler()` for numerical features (`36` transformed features).
3. **Model Benchmarking & Hyperparameter Tuning:** Compared `LinearRegression`, `RandomForestRegressor`, and `GradientBoostingRegressor` via 5-fold cross-validation (`R²`), then tuned `RandomForestRegressor` using `RandomizedSearchCV(cv=5, n_iter=15, random_state=42)`.

### Test Set Evaluation Results (`697` hold-out vehicles)

| Model | R² Score | MAE (INR) | RMSE (INR) |
|---|---|---|---|
| **GradientBoostingRegressor** | 0.6889 | 116,297.71 | 166,822.39 |
| **RandomForestRegressor (Tuned — Selected)** | **0.6723** | **118,012.89** | **171,226.50** |
| RandomForestRegressor (Untuned) | 0.6453 | 122,480.44 | 178,115.00 |
| LinearRegression (Baseline) | 0.6332 | 130,696.15 | 181,130.07 |

**Selected Production Model (`RandomForestRegressor (Tuned)`):**
- Best Hyperparameters: `n_estimators=350`, `max_depth=10`, `min_samples_split=10`, `min_samples_leaf=2`, `max_features=0.6`
- Provides a strong improvement over the untuned Random Forest and Linear Regression baseline while exposing individual decision tree estimators (`model.estimators_`) to compute per-prediction confidence intervals (`lower_bound`, `upper_bound`) in the Streamlit app.

---

## 📁 Project Structure

```text
.
├── data/
│   └── used_cars.csv               # Public CarDekho used cars dataset (4,340 rows)
├── model/
│   ├── __init__.py                 # Package exports (inference, preprocess_input)
│   ├── preprocess.py               # Feature engineering & ColumnTransformer inference pipeline
│   ├── predict.py                  # Cached RandomForest inference, tree-variance CI & insights
│   ├── preprocessor.pkl            # Fitted scikit-learn ColumnTransformer
│   ├── car_price_model.pkl         # Tuned RandomForestRegressor artifact
│   └── metadata.json               # Valid categories, bounds, feature order, currency & metrics
├── car_price_prediction.ipynb      # Executed 7-section EDA, training, evaluation & export notebook
├── app.py                          # Production Streamlit web application
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── CONTRIBUTIONS.md                # Contributor breakdown
└── .gitignore                      # Git exclusions (keeps model/*.pkl, *.json, data/*.csv)
```

---

## 🚀 Step-by-Step Local Setup & Run Commands

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/used-car-price-prediction.git
cd used-car-price-prediction

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit web application
streamlit run app.py
```

*(Optional)* To re-run the full ML pipeline notebook and regenerate the artifacts in `model/`:
```bash
jupyter nbconvert --to notebook --execute --inplace car_price_prediction.ipynb
```

---

## 👥 Team Contributions

- **Andrew Romany** — End-to-end ownership of Data Acquisition & EDA, Feature Engineering & Preprocessing Pipeline, Model Training & Hyperparameter Tuning, Modular Inference Architecture, Streamlit UI, and Automated Verification. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for full details.
