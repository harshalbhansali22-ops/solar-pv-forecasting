import os
import warnings
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import shap

from sklearn.model_selection    import train_test_split
from sklearn.preprocessing      import StandardScaler
from sklearn.linear_model       import LinearRegression
from sklearn.ensemble           import RandomForestRegressor
from sklearn.svm                import SVR
from sklearn.neural_network     import MLPRegressor
from sklearn.gaussian_process   import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.metrics            import (mean_squared_error,
                                        mean_absolute_error, r2_score)
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

DATA_PATH   = r"d:\Project\solar-dataset-cleaned.csv"
OUTPUT_DIR  = r"d:\Project\outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE    = 0.20          

FEATURES = [
    "shortwave_radiation_backwards_sfc",   
    "clearness_index",                     
    "temperature_2_m_above_gnd",           
    "relative_humidity_2_m_above_gnd",     
    "total_cloud_cover_sfc",               
    "high_cloud_cover_high_cld_lay",       
    "medium_cloud_cover_mid_cld_lay",
    "low_cloud_cover_low_cld_lay",
    "wind_speed_10_m_above_gnd",           
    "angle_of_incidence",                  
    "zenith",                              
    "azimuth",
    "total_precipitation_sfc",             
    "mean_sea_level_pressure_MSL",
]
TARGET = "generated_power_kw"

def mape(y_true, y_pred, eps=1.0):
    """Mean Absolute Percentage Error — guards against near-zero targets."""
    mask = np.abs(y_true) > eps
    return 100.0 * np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))


def wmae(y_true, y_pred):
    """Weighted MAE: weights proportional to actual power (penalises peak errors)."""
    w = y_true / y_true.sum()
    return float(np.sum(w * np.abs(y_true - y_pred)))


def compute_metrics(name, y_true, y_pred, elapsed=None):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape_val = mape(y_true, y_pred)
    wmae_val = wmae(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    row  = dict(Model=name, RMSE=rmse, MAE=mae,
                MAPE=mape_val, WMAE=wmae_val, R2=r2)
    if elapsed is not None:
        row["Train_s"] = round(elapsed, 2)
    return row


def save_fig(fig, fname):
    path = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved → {path}")

print("=" * 65)
print("SOLAR PV POWER PREDICTION — ML COMPARATIVE STUDY")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
print(f"\nDataset: {df.shape[0]} rows × {df.shape[1]} columns")

X = df[FEATURES].values
y = df[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

scaler  = StandardScaler()
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)

print(f"\nFeatures ({len(FEATURES)}): {FEATURES}")

print("\n" + "─" * 65)
print("BASELINES")
print("─" * 65)

results = []

y_persistence = np.roll(y_test, 1)
y_persistence[0] = y_train[-1]     
results.append(compute_metrics("Persistence", y_test, y_persistence))
print("  Persistence model        : done")

y_avg = np.full_like(y_test, fill_value=y_train.mean())
results.append(compute_metrics("Historical Average", y_test, y_avg))
print("  Historical average model  : done")

print("\n" + "─" * 65)
print("ML MODELS")
print("─" * 65)

predictions = {}    

print("\n[1] Linear Regression")
t0 = time.time()
lr = LinearRegression()
lr.fit(Xs_train, y_train)
elapsed = time.time() - t0
y_pred_lr = lr.predict(Xs_test)
predictions["Linear Regression"] = y_pred_lr
results.append(compute_metrics("Linear Regression", y_test, y_pred_lr, elapsed))
print(f"    Trained in {elapsed:.2f}s")

print("\n[2] Random Forest")
t0 = time.time()
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=RANDOM_STATE
)
rf.fit(X_train, y_train)        
elapsed = time.time() - t0
y_pred_rf = rf.predict(X_test)
predictions["Random Forest"] = y_pred_rf
results.append(compute_metrics("Random Forest", y_test, y_pred_rf, elapsed))
print(f"    Trained in {elapsed:.2f}s")

print("\n[3] Support Vector Regression (SVR)")
t0 = time.time()
svr = SVR(kernel="rbf", C=1000, gamma="scale", epsilon=50)
svr.fit(Xs_train, y_train)
elapsed = time.time() - t0
y_pred_svr = svr.predict(Xs_test)
predictions["SVR"] = y_pred_svr
results.append(compute_metrics("SVR", y_test, y_pred_svr, elapsed))
print(f"    Trained in {elapsed:.2f}s")

print("\n[4] MLP (ANN)")
t0 = time.time()
mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=1e-3,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=RANDOM_STATE
)
mlp.fit(Xs_train, y_train)
elapsed = time.time() - t0
y_pred_mlp = mlp.predict(Xs_test)
predictions["MLP (ANN)"] = y_pred_mlp
results.append(compute_metrics("MLP (ANN)", y_test, y_pred_mlp, elapsed))
print(f"    Trained in {elapsed:.2f}s  |  Iterations: {mlp.n_iter_}")

print("\n[5] XGBoost")
t0 = time.time()
xgb = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=RANDOM_STATE,
    verbosity=0
)
xgb.fit(X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False)
elapsed = time.time() - t0
y_pred_xgb = xgb.predict(X_test)
predictions["XGBoost"] = y_pred_xgb
results.append(compute_metrics("XGBoost", y_test, y_pred_xgb, elapsed))
print(f"    Trained in {elapsed:.2f}s")

print("\n[6] GPR (Gaussian Process Regression)")
GPR_TRAIN_LIMIT = 500          
idx_gpr = np.random.RandomState(RANDOM_STATE).choice(
    len(Xs_train), size=min(GPR_TRAIN_LIMIT, len(Xs_train)), replace=False
)
Xs_gpr = Xs_train[idx_gpr]
y_gpr  = y_train[idx_gpr]

kernel = C(1.0, (1e-2, 1e4)) * RBF(1.0, (1e-2, 1e3)) + WhiteKernel(1e-1)
gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=2,    
    normalize_y=True,
    random_state=RANDOM_STATE
)
t0 = time.time()
gpr.fit(Xs_gpr, y_gpr)
elapsed = time.time() - t0
y_pred_gpr = gpr.predict(Xs_test)
predictions["GPR"] = y_pred_gpr
results.append(compute_metrics("GPR", y_test, y_pred_gpr, elapsed))
print(f"    Trained in {elapsed:.2f}s  (on {len(idx_gpr)} subsample)")

print("\n" + "=" * 65)
print("RESULTS")
print("=" * 65)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("RMSE").reset_index(drop=True)

print(results_df.to_string(
    index=False,
    float_format=lambda x: f"{x:,.3f}"
))

csv_path = os.path.join(OUTPUT_DIR, "metrics_comparison.csv")
results_df.to_csv(csv_path, index=False)
print(f"\nMetrics saved → {csv_path}")

print("\n" + "─" * 65)
print("GENERATING PLOTS")
print("─" * 65)

COLORS = {
    "Persistence":         "#b0bec5",
    "Historical Average":  "#90a4ae",
    "Linear Regression":   "#64b5f6",
    "Random Forest":       "#81c784",
    "SVR":                 "#ffb74d",
    "MLP (ANN)":           "#ce93d8",
    "XGBoost":             "#ef5350",
    "GPR":                 "#4dd0e1",
}

metrics_to_plot = ["RMSE", "MAE", "MAPE", "R2"]
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Model Comparison — Evaluation Metrics", fontsize=14, fontweight="bold")

for ax, metric in zip(axes.flat, metrics_to_plot):
    vals   = results_df[metric].values
    models = results_df["Model"].values
    colors = [COLORS.get(m, "#78909c") for m in models]
    bars   = ax.barh(models, vals, color=colors, edgecolor="white", height=0.6)
    ax.set_xlabel(metric)
    ax.set_title(metric)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.01 * abs(vals).max(),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.4)

plt.tight_layout()
save_fig(fig, "metrics_comparison.png")

for name, y_pred in predictions.items():
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.35, s=15,
               color=COLORS.get(name, "#78909c"), edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()) * 0.95,
            max(y_test.max(), y_pred.max()) * 1.02]
    ax.plot(lims, lims, "k--", lw=1, label="Perfect fit")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual Power (kW)")
    ax.set_ylabel("Predicted Power (kW)")
    ax.set_title(f"{name} — Actual vs Predicted")
    row = results_df[results_df["Model"] == name]
    if len(row):
        r2   = row["R2"].values[0]
        rmse = row["RMSE"].values[0]
        ax.legend(title=f"R²={r2:.3f}  RMSE={rmse:.1f} kW", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.3)
    save_fig(fig, f"actual_vs_predicted_{name.replace(' ', '_').replace('/', '')}.png")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Residual Distributions (Predicted − Actual)", fontsize=13, fontweight="bold")
for ax, (name, y_pred) in zip(axes.flat, predictions.items()):
    residuals = y_pred - y_test
    ax.hist(residuals, bins=50, color=COLORS.get(name, "#78909c"),
            edgecolor="white", alpha=0.85)
    ax.axvline(0, color="black", linestyle="--", lw=1)
    ax.axvline(residuals.mean(), color="red", linestyle="-", lw=1,
               label=f"mean={residuals.mean():.1f}")
    ax.set_title(name)
    ax.set_xlabel("Residual (kW)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
save_fig(fig, "residuals_all_models.png")

fi_rf = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 6))
fi_rf.plot(kind="barh", ax=ax, color="#81c784", edgecolor="white")
ax.set_title("Random Forest — Feature Importances (MDI)", fontweight="bold")
ax.set_xlabel("Mean Decrease in Impurity")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
save_fig(fig, "feature_importance_rf.png")

fi_xgb = pd.Series(xgb.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 6))
fi_xgb.plot(kind="barh", ax=ax, color="#ef5350", edgecolor="white")
ax.set_title("XGBoost — Feature Importances (gain)", fontweight="bold")
ax.set_xlabel("Feature Importance (gain)")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
save_fig(fig, "feature_importance_xgb.png")

print("\n" + "─" * 65)
print("SHAP ANALYSIS")
print("─" * 65)

feature_names = FEATURES
SHAP_EXPLAIN  = 300   

np.random.seed(RANDOM_STATE)
idx_explain = np.random.choice(len(X_test), size=min(SHAP_EXPLAIN, len(X_test)), replace=False)
X_explain   = X_test[idx_explain]
Xs_explain  = Xs_test[idx_explain]

shap_mean_abs = {}     

print("\n  XGBoost SHAP (TreeExplainer)...")
explainer_xgb = shap.TreeExplainer(xgb)
shap_vals_xgb = explainer_xgb(X_explain)

shap_mean_abs["XGBoost"] = np.abs(shap_vals_xgb.values).mean(axis=0)

fig, ax = plt.subplots(figsize=(9, 6))
shap.plots.beeswarm(shap_vals_xgb, max_display=14, show=False)
plt.title("SHAP Beeswarm — XGBoost", fontweight="bold")
plt.tight_layout()
save_fig(fig, "shap_beeswarm_XGBoost.png")

best_idx = int(np.argmax(y_test[idx_explain]))
fig, ax = plt.subplots(figsize=(10, 6))
shap.plots.waterfall(shap_vals_xgb[best_idx], max_display=14, show=False)
plt.title("SHAP Waterfall — XGBoost (highest-power sample)", fontweight="bold")
plt.tight_layout()
save_fig(fig, "shap_waterfall_xgb_sample.png")
print("    XGBoost SHAP done")

print("  Random Forest SHAP (TreeExplainer)...")
explainer_rf = shap.TreeExplainer(rf)
shap_vals_rf = explainer_rf(X_explain)

shap_mean_abs["Random Forest"] = np.abs(shap_vals_rf.values).mean(axis=0)

fig, ax = plt.subplots(figsize=(9, 6))
shap.plots.beeswarm(shap_vals_rf, max_display=14, show=False)
plt.title("SHAP Beeswarm — Random Forest", fontweight="bold")
plt.tight_layout()
save_fig(fig, "shap_beeswarm_RandomForest.png")
print("    Random Forest SHAP done")

print("  Linear Regression SHAP (LinearExplainer)...")
explainer_lr = shap.LinearExplainer(lr, Xs_train, feature_names=feature_names)
shap_vals_lr = explainer_lr(Xs_explain)

shap_mean_abs["Linear Regression"] = np.abs(shap_vals_lr.values).mean(axis=0)

fig, ax = plt.subplots(figsize=(9, 6))
shap.plots.beeswarm(shap_vals_lr, max_display=14, show=False)
plt.title("SHAP Beeswarm — Linear Regression", fontweight="bold")
plt.tight_layout()
save_fig(fig, "shap_beeswarm_LinearRegression.png")
print("    Linear Regression SHAP done")

for model_name, model in [("SVR", svr), ("MLP (ANN)", mlp)]:
    print(f"  {model_name} SHAP (XGBoost surrogate + TreeExplainer)...")

    surrogate_labels = model.predict(Xs_train)

    surrogate = XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        n_jobs=-1, random_state=RANDOM_STATE, verbosity=0
    )
    surrogate.fit(Xs_train, surrogate_labels)

    expl_s = shap.TreeExplainer(surrogate)
    sv_s   = expl_s(Xs_explain)
    sv_s.feature_names = feature_names

    shap_mean_abs[model_name] = np.abs(sv_s.values).mean(axis=0)

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.plots.beeswarm(sv_s, max_display=14, show=False)
    plt.title(f"SHAP Beeswarm — {model_name} (via surrogate)", fontweight="bold")
    plt.tight_layout()
    save_fig(fig, f"shap_beeswarm_{model_name.replace(' ', '_').replace('/', '')}.png")
    print(f"    {model_name} SHAP done")

print("\n  Building aggregated SHAP comparison plot...")

shap_df = pd.DataFrame(shap_mean_abs, index=feature_names)

shap_df_norm = shap_df.div(shap_df.sum(axis=0), axis=1)
shap_df_norm["mean"] = shap_df_norm.mean(axis=1)
shap_df_norm = shap_df_norm.sort_values("mean", ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))
model_cols = [c for c in shap_df_norm.columns if c != "mean"]
colors_bar = [COLORS.get(m, "#78909c") for m in model_cols]
bottom = np.zeros(len(shap_df_norm))
for col, color in zip(model_cols, colors_bar):
    ax.barh(shap_df_norm.index, shap_df_norm[col],
            left=bottom, color=color, label=col, edgecolor="white", height=0.6)
    bottom += shap_df_norm[col].values
ax.set_xlabel("Normalised Mean |SHAP| (contribution share)")
ax.set_title("Feature Importance via SHAP — Aggregated Across Models",
             fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
save_fig(fig, "shap_summary_bar_aggregated.png")

shap_df_norm.to_csv(os.path.join(OUTPUT_DIR, "shap_feature_importance.csv"))
print("    Aggregated SHAP plot saved")

print("\n" + "=" * 65)
print("FINAL RESULTS SUMMARY")
print("=" * 65)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

best_model = results_df.iloc[0]["Model"]
print(f"\nBest model by RMSE : {best_model}")

print("\nTop 5 features by mean SHAP importance:")
top5 = shap_df_norm["mean"].sort_values(ascending=False).head(5)
for feat, val in top5.items():
    print(f"  {feat:<45s} {val:.4f}")

print("\n" + "=" * 65)
print(f"All outputs saved to: {OUTPUT_DIR}")
print("=" * 65)
