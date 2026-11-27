"""Starter NASA C-MAPSS RUL pipeline. Run from repository root."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

COLS = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
SETTINGS = ["setting1", "setting2", "setting3"]

def load_file(path):
    df = pd.read_csv(path, sep=r"\\s+", header=None).dropna(axis=1, how="all")
    if df.shape[1] != 26:
        raise ValueError(f"{path}: expected 26 columns, got {df.shape[1]}")
    df.columns = COLS
    return df

def add_labels(df, cap=125):
    last_cycle = df.groupby("unit")["cycle"].max()
    out = df.copy()
    out["RUL"] = (out["unit"].map(last_cycle) - out["cycle"]).clip(upper=cap)
    return out

def make_features(df, sensors):
    result = df[["unit", "cycle"]].copy()
    for sensor in sensors:
        smooth = df.groupby("unit", sort=False)[sensor].transform(
            lambda x: x.rolling(5, min_periods=1).mean())
        result[f"{sensor}_current"] = smooth
        result[f"{sensor}_mean"] = smooth.groupby(df["unit"]).transform(
            lambda x: x.rolling(30, min_periods=1).mean())
        def slope(x):
            a = x.to_numpy()
            out = np.zeros(len(a))
            for i in range(len(a)):
                j = max(0, i - 29)
                out[i] = (a[i] - a[j]) / max(1, i - j)
            return pd.Series(out, index=x.index)
        result[f"{sensor}_slope"] = smooth.groupby(df["unit"]).transform(slope)
    return result

def normalize(train, test, sensors, multi):
    tr, te = train.copy(), test.copy()
    if multi:
        scaler = StandardScaler()
        tr_set = scaler.fit_transform(tr[SETTINGS])
        te_set = scaler.transform(te[SETTINGS])
        km = KMeans(n_clusters=6, random_state=42, n_init=10)
        tr["_regime"] = km.fit_predict(tr_set)
        te["_regime"] = km.predict(te_set)
        global_mean = tr[sensors].mean()
        global_std = tr[sensors].std().replace(0, 1).fillna(1)
        for regime in sorted(tr["_regime"].unique()):
            a, b = tr["_regime"] == regime, te["_regime"] == regime
            means = tr.loc[a, sensors].mean()
            stds = tr.loc[a, sensors].std().replace(0, 1).fillna(1)
            tr.loc[a, sensors] = (tr.loc[a, sensors] - means) / stds
            if b.any():
                te.loc[b, sensors] = (te.loc[b, sensors] - means) / stds
        unseen = ~te["_regime"].isin(tr["_regime"].unique())
        if unseen.any():
            te.loc[unseen, sensors] = (te.loc[unseen, sensors] - global_mean) / global_std
        tr.drop(columns="_regime", inplace=True)
        te.drop(columns="_regime", inplace=True)
    else:
        mean = tr[sensors].mean()
        std = tr[sensors].std().replace(0, 1).fillna(1)
        tr[sensors] = (tr[sensors] - mean) / std
        te[sensors] = (te[sensors] - mean) / std
    return tr, te

def phm08(y, pred):
    d = np.asarray(pred) - np.asarray(y)
    return float(np.where(d < 0, np.exp(-d/10)-1, np.exp(d/13)-1).sum())

def run_one(data_dir, out_dir, subset):
    train = load_file(data_dir / f"train_{subset}.txt")
    test = load_file(data_dir / f"test_{subset}.txt")
    rul_file = data_dir / f"RUL_{subset}.txt"
    if not rul_file.exists():
        raise FileNotFoundError(rul_file)
    y_true = pd.read_csv(rul_file, sep=r"\\s+", header=None).iloc[:, 0].to_numpy()
    train = add_labels(train, 125)
    sensors = [c for c in COLS[5:] if train[c].std() > 1e-8]
    train, test = normalize(train, test, sensors, subset in ("FD002", "FD004"))
    X_train = make_features(train, sensors).drop(columns="unit")
    X_test_all = make_features(test, sensors)
    final_rows = test.groupby("unit")["cycle"].idxmax()
    X_test = X_test_all.loc[final_rows].sort_values("unit").drop(columns="unit")
    if len(X_test) != len(y_true):
        raise ValueError("Test engine count and RUL file length do not match.")
    models = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=30, min_samples_leaf=10,
            max_features=0.30, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=80, max_depth=4,
            learning_rate=0.1, subsample=0.5, max_features=0.40, random_state=42)
    }
    metrics, predictions = [], pd.DataFrame({"true_RUL": y_true})
    y_train = train["RUL"].to_numpy()
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 0, 125)
        predictions[name+"_pred"] = pred
        metrics.append({"subset": subset, "model": name,
            "RMSE": np.sqrt(mean_squared_error(y_true, pred)),
            "MAE": mean_absolute_error(y_true, pred),
            "R2": r2_score(y_true, pred), "PHM08_score": phm08(y_true, pred)})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(out_dir/f"{subset}_metrics.csv", index=False)
    predictions.to_csv(out_dir/f"{subset}_predictions.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--subset", choices=["FD001","FD002","FD003","FD004","all"], default="FD001")
    a = p.parse_args()
    subsets = ["FD001","FD002","FD003","FD004"] if a.subset == "all" else [a.subset]
    for s in subsets:
        run_one(Path(a.data_dir), Path(a.output_dir), s)

if __name__ == "__main__":
    main()
