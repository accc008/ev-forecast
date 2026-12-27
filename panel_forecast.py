from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "data" / "EV_clean.csv", low_memory=False)
df = df[df["price_usd"] > 0].copy()

panel = (
    df.groupby(["country", "release_year"], as_index=False)
    .agg(
        ev_count=("price_usd", "count"),
        mean_price_usd=("price_usd", "mean"),
        mean_battery_kwh=("battery_kwh", "mean"),
        mean_range_km=("range_km", "mean"),
    )
    .sort_values(["country", "release_year"])
    .reset_index(drop=True)
)

panel["lag1_price"] = panel.groupby("country")["mean_price_usd"].shift(1)
panel["roll3_price"] = (
    panel.groupby("country")["mean_price_usd"]
    .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
)
panel["lag1_count"] = panel.groupby("country")["ev_count"].shift(1)

valid = panel.dropna(subset=["lag1_price"]).copy()
train = valid[valid["release_year"] <= 2023].copy()
test = valid[valid["release_year"] >= 2024].copy()

features = ["release_year", "lag1_price", "roll3_price", "lag1_count", "mean_battery_kwh", "mean_range_km"]
target = "mean_price_usd"

train_mean = float(train[target].mean())
mean_preds = np.full(len(test), train_mean)

print(f"Panel rows -> Train: {len(train)} | Test: {len(test)} | Train mean: {train_mean:.2f}")
print(
    f"Train-mean baseline -> MAE: {mean_absolute_error(test[target], mean_preds):.2f}, "
    f"RMSE: {root_mean_squared_error(test[target], mean_preds):.2f}, "
    f"R2: {r2_score(test[target], mean_preds):.4f}"
)
print(
    f"Lag-1 baseline      -> MAE: {mean_absolute_error(test[target], test['lag1_price']):.2f}, "
    f"RMSE: {root_mean_squared_error(test[target], test['lag1_price']):.2f}, "
    f"R2: {r2_score(test[target], test['lag1_price']):.4f}"
)

model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_depth=5, random_state=42)
model.fit(train[features], train[target])
preds = model.predict(test[features])

print(
    f"Panel HistGBR       -> MAE: {mean_absolute_error(test[target], preds):.2f}, "
    f"RMSE: {root_mean_squared_error(test[target], preds):.2f}, "
    f"R2: {r2_score(test[target], preds):.4f}"
)

out_dir = base_dir / "reports"
out_dir.mkdir(exist_ok=True)
test_out = test[["country", "release_year", target, "lag1_price"]].copy()
test_out["train_mean_price"] = round(train_mean, 2)
test_out["pred_price_usd"] = np.round(preds, 2)
test_out.to_csv(out_dir / "panel_summary.csv", index=False)
print("Saved reports/panel_summary.csv")
