import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── 1. Generate Synthetic California Housing Data ─────────────────────────
np.random.seed(42)
n = 1000

regions = np.random.choice(
    ['Bay Area', 'Los Angeles', 'San Diego', 'Sacramento', 'Central Valley', 'Inland Empire'],
    n, p=[0.20, 0.25, 0.15, 0.15, 0.10, 0.15]
)

# Realistic base prices per region
region_base = {
    'Bay Area':      1_200_000,
    'Los Angeles':     850_000,
    'San Diego':       750_000,
    'Sacramento':      480_000,
    'Central Valley':  320_000,
    'Inland Empire':   450_000,
}

size       = np.random.randint(700, 5000, n)
bedrooms   = np.random.randint(1, 6, n)
bathrooms  = np.clip(bedrooms - 1 + np.random.randint(0, 2, n), 1, 5)
age        = np.random.randint(0, 80, n)
garage     = np.random.randint(0, 3, n)
pool       = np.random.choice([0, 1], n, p=[0.7, 0.3])
condition  = np.random.choice([1,2,3,4,5], n, p=[0.05,0.15,0.40,0.30,0.10])

# Coastal regions are closer to the ocean
dist_coast = np.where(
    np.isin(regions, ['Bay Area', 'Los Angeles', 'San Diego']),
    np.random.uniform(0.5, 30, n),
    np.random.uniform(50, 300, n)
)

base_price = np.array([region_base[r] for r in regions])
noise = np.random.normal(0, 40_000, n)

price = (
    base_price
    + 180    * size
    + 15_000 * bedrooms
    + 22_000 * bathrooms
    - 1_500  * age
    + 12_000 * garage
    + 35_000 * pool
    + 18_000 * condition
    - 2_500  * dist_coast
    + noise
).clip(150_000, None)

df = pd.DataFrame(dict(
    region=regions, size=size, bedrooms=bedrooms, bathrooms=bathrooms,
    age=age, garage=garage, pool=pool, condition=condition,
    dist_coast=dist_coast.round(1), price=price.round(-3)
))

# Save dataset
df.to_csv("ca_synthetic_housing.csv", index=False)
print("Dataset saved: ca_synthetic_housing.csv")

# ── 2. Region stats ────────────────────────────────────────────────────────
stats = df.groupby('region')['price'].agg(['mean','min','max'])
for col in ['mean','min','max']:
    stats[col] = stats[col].map(lambda x: f"${x:,.0f}")
print("\nAverage prices by region:")
print(stats)

# ── 3. Train / Test Split ─────────────────────────────────────────────────
le = LabelEncoder()
df['region_enc'] = le.fit_transform(df['region'])

X = df.drop(['price', 'region'], axis=1)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 4. Train Gradient Boosting Regressor ──────────────────────────────────
model = GradientBoostingRegressor(
    n_estimators=300, max_depth=5, learning_rate=0.08, random_state=42
)
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)
mae = mean_absolute_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)
print(f"\nMAE : ${mae:,.0f}")
print(f"R2  : {r2:.4f}")

# ── 5. Visualizations ─────────────────────────────────────────────────────
ACCENT="#00d4ff"; GOLD="#ffd700"; GREEN="#00ff88"; PINK="#ff6b9d"
DARK="#1a1a2e";  TEXT="#e0e0e0";  BG="#0f0f1a"

fig = plt.figure(figsize=(16, 11), facecolor=BG)
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

def style_ax(ax, title):
    ax.set_facecolor(DARK)
    ax.tick_params(colors=TEXT, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor("#333355")
    ax.set_title(title, color=ACCENT, fontsize=10, fontweight="bold", pad=8)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)

# Plot 1: Actual vs Predicted
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test/1e6, y_pred/1e6, alpha=0.5, color=ACCENT, s=20, edgecolors="none")
mn, mx = min(y_test.min(), y_pred.min())/1e6, max(y_test.max(), y_pred.max())/1e6
ax1.plot([mn, mx], [mn, mx], color=GOLD, lw=1.5, ls="--")
ax1.set_xlabel("Actual ($M)"); ax1.set_ylabel("Predicted ($M)")
ax1.text(0.05, 0.92, f"R2={r2:.3f}", transform=ax1.transAxes, color=GREEN, fontsize=10, fontweight="bold")
style_ax(ax1, "Actual vs Predicted")

# Plot 2: Avg Price by Region
ax2 = fig.add_subplot(gs[0, 1])
region_avg = df.groupby('region')['price'].mean().sort_values() / 1e6
colors_r = [ACCENT if v > region_avg.median() else "#5566aa" for v in region_avg]
ax2.barh(region_avg.index, region_avg.values, color=colors_r, edgecolor="none")
ax2.set_xlabel("Avg Price ($M)")
style_ax(ax2, "Avg Price by Region")

# Plot 3: Feature Importance
ax3 = fig.add_subplot(gs[0, 2])
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
colors_i = [ACCENT if v > imp.median() else "#5566aa" for v in imp]
ax3.barh(imp.index, imp.values, color=colors_i, edgecolor="none")
ax3.set_xlabel("Importance")
style_ax(ax3, "Feature Importance")

# Plot 4: Price distribution by region
ax4 = fig.add_subplot(gs[1, 0:2])
region_order = df.groupby('region')['price'].median().sort_values().index
palette = [ACCENT, GREEN, GOLD, PINK, "#aa88ff", "#ff9944"]
for i, reg in enumerate(region_order):
    vals = df[df['region'] == reg]['price'].values / 1e6
    ax4.scatter(np.random.normal(i, 0.08, len(vals)), vals,
                alpha=0.3, s=10, color=palette[i], label=reg, edgecolors="none")
ax4.set_xticks(range(len(region_order)))
ax4.set_xticklabels(region_order, rotation=20, ha='right', color=TEXT, fontsize=8)
ax4.set_ylabel("Price ($M)")
ax4.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT, framealpha=0.5)
style_ax(ax4, "Price Distribution by Region")

# Plot 5: Error Distribution
ax5 = fig.add_subplot(gs[1, 2])
residuals = (y_test.values - y_pred) / 1e3
ax5.hist(residuals, bins=35, color=GREEN, alpha=0.8, edgecolor="none")
ax5.axvline(0, color=GOLD, lw=1.5, ls="--")
ax5.set_xlabel("Error ($k)"); ax5.set_ylabel("Count")
style_ax(ax5, "Error Distribution")

fig.suptitle("California House Price Prediction (Synthetic Data) — Gradient Boosting",
             color="white", fontsize=13, fontweight="bold", y=0.99)

plt.tight_layout()
plt.savefig("ca_house_price.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.show()
print("Chart saved: ca_house_price.png")