import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def generate_synthetic_network_logs(n_normal: int = 1000, n_anomalies: int = 35, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_time = pd.Timestamp("2026-12-13 00:00:00")

    normal_offsets = np.cumsum(rng.exponential(scale=2.5, size=n_normal))
    normal_timestamps = [base_time + pd.Timedelta(seconds=float(s)) for s in normal_offsets]

    normal_df = pd.DataFrame({
        "timestamp": normal_timestamps,
        "src_ip": rng.choice(["10.0.1.10", "10.0.1.11", "10.0.1.12", "10.0.1.15", "10.0.1.20"], size=n_normal),
        "dst_port": rng.choice([80, 443, 53, 8080], size=n_normal, p=[0.3, 0.45, 0.15, 0.1]),
        "bytes_sent": rng.lognormal(mean=7.2, sigma=0.5, size=n_normal).round(1),
        "bytes_received": rng.lognormal(mean=8.0, sigma=0.6, size=n_normal).round(1),
        "duration_ms": rng.gamma(shape=2.0, scale=40.0, size=n_normal).round(1),
        "status_code": rng.choice([200, 200, 200, 204, 304, 404], size=n_normal),
    })

    anom_timestamps = rng.choice(normal_timestamps[50:-50], size=n_anomalies, replace=False)
    anom_df = pd.DataFrame({
        "timestamp": anom_timestamps,
        "src_ip": rng.choice(["192.168.50.99", "172.16.88.14", "10.0.1.15"], size=n_anomalies),
        "dst_port": rng.choice([22, 23, 3389, 4444, 9001], size=n_anomalies),
        "bytes_sent": rng.lognormal(mean=11.0, sigma=0.7, size=n_anomalies).round(1),
        "bytes_received": rng.lognormal(mean=5.2, sigma=0.8, size=n_anomalies).round(1),
        "duration_ms": rng.choice([1.5, 4500.0, 6200.0], size=n_anomalies),
        "status_code": rng.choice([401, 403, 500, 503], size=n_anomalies),
    })

    df = pd.concat([normal_df, anom_df], ignore_index=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def engineer_features(df: pd.DataFrame, window: str = "1min") -> tuple[pd.DataFrame, list[str]]:
    feat_df = df.copy()
    feat_df["timestamp"] = pd.to_datetime(feat_df["timestamp"])

    feat_df["total_bytes"] = feat_df["bytes_sent"] + feat_df["bytes_received"]
    feat_df["byte_ratio"] = feat_df["bytes_sent"] / (feat_df["bytes_received"] + 1.0)
    feat_df["bytes_per_ms"] = feat_df["total_bytes"] / (feat_df["duration_ms"] + 1.0)
    feat_df["is_error_status"] = (feat_df["status_code"] >= 400).astype(int)

    feat_df = feat_df.sort_values(["src_ip", "timestamp"]).reset_index(drop=True)
    rolled = (
        feat_df.groupby("src_ip", group_keys=False)
        .apply(
            lambda g: g.set_index("timestamp")[["total_bytes", "bytes_sent", "is_error_status"]]
            .rolling(window)
            .agg({"total_bytes": ["count", "sum", "mean"], "bytes_sent": "sum", "is_error_status": "sum"})
        )
    )
    rolled.columns = [
        "win_req_rate",
        "win_total_bytes",
        "win_avg_bytes",
        "win_bytes_sent",
        "win_error_count",
    ]
    rolled = rolled.reset_index(drop=True)

    combined = pd.concat([feat_df.reset_index(drop=True), rolled], axis=1)
    combined["hour_of_day"] = combined["timestamp"].dt.hour

    feature_cols = [
        "dst_port",
        "bytes_sent",
        "bytes_received",
        "duration_ms",
        "total_bytes",
        "byte_ratio",
        "bytes_per_ms",
        "is_error_status",
        "win_req_rate",
        "win_total_bytes",
        "win_avg_bytes",
        "win_bytes_sent",
        "win_error_count",
        "hour_of_day",
    ]
    combined[feature_cols] = combined[feature_cols].fillna(0.0)
    return combined, feature_cols


def fit_anomaly_models(X_scaled: np.ndarray, contamination: float = 0.035) -> dict:
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
    iso_pred = iso.fit_predict(X_scaled)
    iso_raw = -iso.decision_function(X_scaled)
    iso_score = (iso_raw - iso_raw.min()) / (iso_raw.max() - iso_raw.min() + 1e-9)

    lof = LocalOutlierFactor(n_neighbors=25, contamination=contamination, novelty=False)
    lof_pred = lof.fit_predict(X_scaled)
    lof_raw = -lof.negative_outlier_factor_
    lof_score = (lof_raw - lof_raw.min()) / (lof_raw.max() - lof_raw.min() + 1e-9)

    consensus_score = 0.5 * iso_score + 0.5 * lof_score
    return {
        "iso_pred": iso_pred,
        "iso_score": iso_score,
        "lof_pred": lof_pred,
        "lof_score": lof_score,
        "consensus_score": consensus_score,
    }


def explain_top_anomalies(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    feature_cols: list[str],
    scores: dict,
    top_n: int = 10,
) -> pd.DataFrame:
    result = df.copy()
    result["iso_score"] = np.round(scores["iso_score"], 4)
    result["lof_score"] = np.round(scores["lof_score"], 4)
    result["anomaly_score"] = np.round(scores["consensus_score"], 4)

    abs_z = np.abs(X_scaled)
    explanations = []
    for idx in range(len(result)):
        top_idx = np.argsort(abs_z[idx])[::-1][:3]
        explanations.append("; ".join(f"{feature_cols[i]} (z={X_scaled[idx, i]:+.2f})" for i in top_idx))

    result["contributing_features"] = explanations
    cols = [
        "timestamp",
        "src_ip",
        "dst_port",
        "total_bytes",
        "win_req_rate",
        "iso_score",
        "lof_score",
        "anomaly_score",
        "contributing_features",
    ]
    return result.sort_values("anomaly_score", ascending=False).head(top_n)[cols].reset_index(drop=True)


def visualize_anomalies(X_scaled: np.ndarray, consensus_pred: np.ndarray, out_path: str = "anomaly_clusters.png") -> None:
    pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
    perplexity = min(30, max(5, len(X_scaled) // 10))
    tsne_2d = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=42).fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    is_anom = consensus_pred == -1

    for ax, coords, title in zip(axes, [pca_2d, tsne_2d], ["PCA Projection (2D)", "t-SNE Projection (2D)"]):
        ax.scatter(coords[~is_anom, 0], coords[~is_anom, 1], c="#2b7bba", alpha=0.55, s=18, label="Normal")
        ax.scatter(coords[is_anom, 0], coords[is_anom, 1], c="#d95f02", alpha=0.9, s=36, marker="^", label="Anomaly")
        ax.set_title(title)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    raw_df = generate_synthetic_network_logs()
    featured_df, feature_cols = engineer_features(raw_df, window="1min")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(featured_df[feature_cols].to_numpy())

    scores = fit_anomaly_models(X_scaled, contamination=0.035)
    consensus_pred = np.where((scores["iso_pred"] == -1) | (scores["lof_pred"] == -1), -1, 1)

    print(f"Total records: {len(featured_df)}")
    print(f"Isolation Forest anomalies: {(scores['iso_pred'] == -1).sum()}")
    print(f"LOF anomalies: {(scores['lof_pred'] == -1).sum()}")
    print(f"Combined anomalies: {(consensus_pred == -1).sum()}\n")

    top_df = explain_top_anomalies(featured_df, X_scaled, feature_cols, scores, top_n=10)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(top_df.to_string(index=False))

    visualize_anomalies(X_scaled, consensus_pred, out_path="anomaly_clusters.png")
    print("\nSaved visualization to anomaly_clusters.png")


if __name__ == "__main__":
    main()
