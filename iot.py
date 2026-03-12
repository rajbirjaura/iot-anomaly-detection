from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


def generate_sensor_data(
    n_samples: int = 1500,
    anomaly_fraction: float = 0.06,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate synthetic IoT sensor telemetry and inject anomalies."""
    rng = np.random.default_rng(random_state)

    timestamps = pd.date_range("2025-01-01", periods=n_samples, freq="min")
    idx = np.arange(n_samples)

    # Baseline periodic behavior with noise.
    temperature = 24 + 2.5 * np.sin(2 * np.pi * idx / 180) + rng.normal(0, 0.7, n_samples)
    humidity = 48 + 8 * np.sin(2 * np.pi * idx / 260 + 0.8) + rng.normal(0, 1.8, n_samples)
    pressure = 1012 + 3.5 * np.cos(2 * np.pi * idx / 320) + rng.normal(0, 0.8, n_samples)
    vibration = 0.35 + 0.08 * np.sin(2 * np.pi * idx / 90) + rng.normal(0, 0.03, n_samples)

    data = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature": temperature,
            "humidity": humidity,
            "pressure": pressure,
            "vibration": vibration,
            "is_anomaly": 0,
        }
    )

    n_anomalies = int(n_samples * anomaly_fraction)
    anomaly_idx = rng.choice(n_samples, size=n_anomalies, replace=False)

    # Inject unusual spikes/drifts across features.
    data.loc[anomaly_idx, "temperature"] += rng.choice([-1, 1], size=n_anomalies) * rng.uniform(
        7, 12, n_anomalies
    )
    data.loc[anomaly_idx, "humidity"] += rng.choice([-1, 1], size=n_anomalies) * rng.uniform(
        15, 28, n_anomalies
    )
    data.loc[anomaly_idx, "pressure"] += rng.choice([-1, 1], size=n_anomalies) * rng.uniform(
        10, 18, n_anomalies
    )
    data.loc[anomaly_idx, "vibration"] += rng.uniform(0.22, 0.5, n_anomalies)
    data.loc[anomaly_idx, "is_anomaly"] = 1

    return data


def detect_anomalies(data: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Fit Isolation Forest and add anomaly predictions and scores."""
    feature_cols = ["temperature", "humidity", "pressure", "vibration"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data[feature_cols])

    model = IsolationForest(
        n_estimators=300,
        contamination=data["is_anomaly"].mean(),
        random_state=random_state,
    )

    # IsolationForest output: -1 anomaly, 1 normal.
    pred = model.fit_predict(X_scaled)
    data = data.copy()
    data["predicted_anomaly"] = (pred == -1).astype(int)
    data["anomaly_score"] = -model.decision_function(X_scaled)
    return data


def save_visualizations(data: pd.DataFrame, outputs_dir: Path) -> tuple[Path, Path]:
    """Create and save anomaly visualizations."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    scatter_path = outputs_dir / "anomaly_scatter.png"
    trends_path = outputs_dir / "sensor_trends.png"

    # Scatter plot: Temperature vs vibration with anomaly highlighting.
    plt.figure(figsize=(10, 6))
    normal = data[data["predicted_anomaly"] == 0]
    anomaly = data[data["predicted_anomaly"] == 1]
    plt.scatter(normal["temperature"], normal["vibration"], alpha=0.55, s=22, label="Normal")
    plt.scatter(anomaly["temperature"], anomaly["vibration"], alpha=0.9, s=40, label="Detected Anomaly")
    plt.title("Detected IoT Sensor Anomalies")
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Vibration (g)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(scatter_path, dpi=150)
    plt.close()

    # Time-series trend plots.
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    plot_cols = ["temperature", "humidity", "pressure", "vibration"]
    plot_titles = [
        "Temperature",
        "Humidity",
        "Pressure",
        "Vibration",
    ]

    for ax, col, title in zip(axes, plot_cols, plot_titles):
        ax.plot(data["timestamp"], data[col], color="tab:blue", linewidth=1)
        anomaly_points = data[data["predicted_anomaly"] == 1]
        ax.scatter(anomaly_points["timestamp"], anomaly_points[col], color="red", s=12, label="Anomaly")
        ax.set_title(title)
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Timestamp")
    plt.tight_layout()
    plt.savefig(trends_path, dpi=150)
    plt.close(fig)

    return scatter_path, trends_path


def main() -> None:
    data_dir = Path("data")
    outputs_dir = Path("outputs")
    data_dir.mkdir(exist_ok=True)

    dataset = generate_sensor_data()
    result = detect_anomalies(dataset)

    csv_path = data_dir / "iot_sensor_data.csv"
    result.to_csv(csv_path, index=False)

    cm = confusion_matrix(result["is_anomaly"], result["predicted_anomaly"])
    report = classification_report(result["is_anomaly"], result["predicted_anomaly"], digits=4)

    scatter_path, trends_path = save_visualizations(result, outputs_dir)

    print("IoT Sensor Anomaly Detection Results")
    print("-" * 45)
    print(f"Dataset size: {result.shape[0]} rows, {result.shape[1]} columns")
    print(f"Actual anomaly ratio: {result['is_anomaly'].mean():.4f}")
    print(f"Predicted anomaly ratio: {result['predicted_anomaly'].mean():.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)
    print(f"Saved dataset: {csv_path}")
    print(f"Saved scatter plot: {scatter_path}")
    print(f"Saved trend plot: {trends_path}")


if __name__ == "__main__":
    main()
