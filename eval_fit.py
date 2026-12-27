import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("data/EV_clean.csv", low_memory=False)
df = df[df["price_usd"] > 0]

panel = (
    df.groupby(["country", "release_year"], as_index=False)
    .agg(
        ev_count=("price_usd", "count"),
        mean_price_usd=("price_usd", "mean"),
        mean_battery_kwh=("battery_kwh", "mean"),
        mean_range_km=("range_km", "mean"),
    )
    .sort_values(["country", "release_year"])
)
panel["lag1_price"] = panel.groupby("country")["mean_price_usd"].shift(1)
panel["roll3_price"] = panel.groupby("country")["mean_price_usd"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).mean()
)
panel["lag1_count"] = panel.groupby("country")["ev_count"].shift(1)

valid = panel.dropna(subset=["lag1_price"])
tr = valid[valid["release_year"] <= 2023]
te = valid[valid["release_year"] >= 2024]
feats = ["release_year", "lag1_price", "roll3_price", "lag1_count", "mean_battery_kwh", "mean_range_km"]

model = HistGradientBoostingRegressor(random_state=42)
model.fit(tr[feats], tr["mean_price_usd"])

tr_p = model.predict(tr[feats])
te_p = model.predict(te[feats])

print(f"Train MAE: {mean_absolute_error(tr['mean_price_usd'], tr_p):.2f} | R2: {r2_score(tr['mean_price_usd'], tr_p):.4f}")
print(f"Test  MAE: {mean_absolute_error(te['mean_price_usd'], te_p):.2f} | R2: {r2_score(te['mean_price_usd'], te_p):.4f}")
