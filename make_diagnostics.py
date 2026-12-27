from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base_dir = Path(__file__).resolve().parent
ev_path = base_dir / "data" / "EV_clean.csv"
panel_path = base_dir / "reports" / "panel_summary.csv"
out_path = base_dir / "reports" / "diagnostics.png"

df = pd.read_csv(ev_path, usecols=["battery_kwh", "price_usd"], low_memory=False)
df = df[df["price_usd"] > 0].dropna()
corr = df["battery_kwh"].corr(df["price_usd"])
sample = df.sample(n=min(5000, len(df)), random_state=42)

slope, intercept = np.polyfit(sample["battery_kwh"], sample["price_usd"], 1)
x_line = np.linspace(sample["battery_kwh"].min(), sample["battery_kwh"].max(), 100)

panel = pd.read_csv(panel_path).copy()
panel["abs_err_model"] = (panel["mean_price_usd"] - panel["pred_price_usd"]).abs()
panel["abs_err_lag1"] = (panel["mean_price_usd"] - panel["lag1_price"]).abs()
panel["label"] = panel["country"].str.slice(0, 3) + " '" + panel["release_year"].astype(str).str.slice(-2)
panel = panel.sort_values(["release_year", "country"]).reset_index(drop=True)

mae_mean = (panel["mean_price_usd"] - panel["train_mean_price"]).abs().mean()
mae_lag1 = panel["abs_err_lag1"].mean()
mae_model = panel["abs_err_model"].mean()

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
})

fig = plt.figure(figsize=(14.5, 4.9), dpi=180)
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.55, 0.85], wspace=0.28)

ax1 = fig.add_subplot(gs[0])
ax1.scatter(sample["battery_kwh"], sample["price_usd"], s=9, alpha=0.18, color="#1f4e78", edgecolors="none")
ax1.plot(x_line, slope * x_line + intercept, color="#0f766e", linewidth=2.0, label="Linear fit")
ax1.set_title(f"Row Signal (r = {corr:.4f})", fontweight="bold", pad=10)
ax1.set_xlabel("battery_kwh")
ax1.set_ylabel("price_usd")
ax1.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

ax2 = fig.add_subplot(gs[1])
x = np.arange(len(panel))
ax2.fill_between(x, panel["mean_price_usd"], panel["pred_price_usd"], color="#0f766e", alpha=0.14, label="|Actual - Model|")
ax2.plot(x, panel["mean_price_usd"], marker="o", markersize=4, linewidth=1.7, color="#111827", label="Actual")
ax2.plot(x, panel["pred_price_usd"], marker="s", markersize=3.8, linewidth=1.5, color="#0f766e", label="HistGBR")
ax2.plot(x, panel["lag1_price"], linestyle="--", linewidth=1.1, alpha=0.75, color="#b45309", label="Lag-1")

worst_idx = int(panel["abs_err_lag1"].idxmax())
ax2.annotate(
    f"Lag-1 spike: {panel.loc[worst_idx, 'label']}",
    xy=(worst_idx, panel.loc[worst_idx, "lag1_price"]),
    xytext=(max(0, worst_idx - 5), panel["lag1_price"].max() * 0.96),
    arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.0),
    fontsize=8,
    color="#92400e",
)
ax2.set_title("2024-2025 Panel Holdout", fontweight="bold", pad=10)
ax2.set_ylabel("mean_price_usd")
ax2.set_xticks(x)
ax2.set_xticklabels(panel["label"], rotation=55, ha="right", fontsize=7.8)
ax2.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
ax2.legend(frameon=False, loc="upper right", fontsize=8)

ax3 = fig.add_subplot(gs[2])
names = ["HistGBR", "Train-mean", "Lag-1"]
vals = [mae_model, mae_mean, mae_lag1]
colors = ["#0f766e", "#64748b", "#b45309"]
bars = ax3.barh(names, vals, color=colors, height=0.55)
ax3.invert_yaxis()
ax3.set_title("Panel MAE (USD)", fontweight="bold", pad=10)
ax3.set_xlabel("Lower is better")
ax3.set_xlim(0, max(vals) * 1.22)
ax3.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.45)
for bar, v in zip(bars, vals):
    ax3.text(v + max(vals) * 0.03, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.5)

fig.tight_layout()
out_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out_path, dpi=180)
print(f"Saved {out_path}")
