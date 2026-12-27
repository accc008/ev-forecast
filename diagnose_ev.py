from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "data" / "EV_clean.csv", low_memory=False)
df = df[df["price_usd"] > 0].copy()

target_col = "price_usd"
feature_cols = [c for c in df.columns if c not in {target_col, "target_high_efficiency"}]

train_df = df[df["release_year"] <= 2023].copy()
test_df = df[df["release_year"] >= 2024].copy()

X_train, y_train = train_df[feature_cols], train_df[target_col]
X_test, y_test = test_df[feature_cols], test_df[target_col]

cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = [c for c in feature_cols if c not in cat_cols]

prep = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
    ("num", "passthrough", num_cols),
])

model = Pipeline([
    ("prep", prep),
    ("reg", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, random_state=42)),
])
model.fit(X_train, y_train)

# Subsample test set for fast permutation importance
rng = np.random.default_rng(42)
idx = rng.choice(len(X_test), size=min(8000, len(X_test)), replace=False)
perm = permutation_importance(
    model, X_test.iloc[idx], y_test.iloc[idx],
    scoring="neg_mean_absolute_error", n_repeats=3, random_state=42, n_jobs=-1
)
imp = pd.Series(perm.importances_mean, index=feature_cols).sort_values(ascending=False)
print("Top 10 features (MAE drop when shuffled):\n", imp.head(10).round(2))

test_df = test_df.copy()
test_df["abs_err"] = np.abs(y_test - model.predict(X_test))
print("\nMAE by release_year:\n", test_df.groupby("release_year")["abs_err"].mean().round(2))
print("\nWorst 5 manufacturers by MAE:\n", test_df.groupby("manufacturer")["abs_err"].mean().sort_values(ascending=False).head(5).round(2))
