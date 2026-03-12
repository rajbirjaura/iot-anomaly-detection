ABOUT:
It generates realistic synthetic sensor data (temperature, humidity, pressure, vibration), injects anomalies, trains an **Isolation Forest** model, and visualizes detected anomalies.



SETUP:
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

HOW TO RUN:

python iot.py



WHAT THIS SCRIPT DOES
1. Simulates 1,500 IoT sensor readings with timestamped telemetry.
2. Injects anomalous patterns into a subset of points.
3. Trains an Isolation Forest model to detect outliers.
4. Computes precision/recall/F1 against synthetic ground-truth labels.
5. Saves:
   - data/iot_sensor_data.csv`
   - outputs/anomaly_scatter.png`
   - outputs/sensor_trends.png`


EXAMPLE OUTPUT:
The script prints:

- Dataset dimensions and anomaly ratio
- Confusion matrix
- Classification report
- Paths to saved artifacts


HOW TO CUSTOMIZE IT
- Replace synthetic data with real sensor streams.
- Add rolling-window features and lag features.
- Compare additional algorithms (e.g., One-Class SVM, Local Outlier Factor).
- Deploy inference as a microservice for real-time monitoring.
