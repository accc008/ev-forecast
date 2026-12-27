from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "data" / "EV_clean.csv", low_memory=False)

# Remove impossible non-positive prices before regression
invalid_price_count = int((df["price_usd"] <= 0).sum())
df = df[df["price_usd"] > 0].copy()

target_col = "price_usd"
drop_cols = {target_col, "target_high_efficiency"}
feature_cols = [c for c in df.columns if c not in drop_cols]

train_df = df[df["release_year"] <= 2023].copy()
test_df = df[df["release_year"] >= 2024].copy()

X_train, y_train = train_df[feature_cols], train_df[target_col]
X_test, y_test = test_df[feature_cols], test_df[target_col]

cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = [c for c in feature_cols if c not in cat_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("reg", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=42)),
    ]
)

# Naive benchmark: predict training median for every test row
median_pred = np.full(len(y_test), y_train.median())
print(f"Dropped non-positive price_usd rows: {invalid_price_count}")
print(f"Train rows (<=2023): {len(train_df)} | Test rows (>=2024): {len(test_df)}")
print(
    "Median baseline -> MAE: "
    f"{mean_absolute_error(y_test, median_pred):.2f}, "
    f"RMSE: {root_mean_squared_error(y_test, median_pred):.2f}, "
    f"R2: {r2_score(y_test, median_pred):.4f}"
)

model.fit(X_train, y_train)
preds = model.predict(X_test)

print(
    "HistGBR baseline -> MAE: "
    f"{mean_absolute_error(y_test, preds):.2f}, "
    f"RMSE: {root_mean_squared_error(y_test, preds):.2f}, "
    f"R2: {r2_score(y_test, preds):.4f}"
)
