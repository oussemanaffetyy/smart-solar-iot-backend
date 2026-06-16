# Smart Solar IoT - Backend & AI Engine

This repository contains the backend engine for the **Smart Solar IoT** project. It processes real-world photovoltaic (PV) telemetry data, performs financial and performance analytics based on the **IEC 61724-1** standard, detects anomalies using Machine Learning, and streams the results via **MQTT**.

## Key Features

- **IEC 61724-1 Analytics:** Calculates exact PR (Performance Ratio), thermal losses, and soiling impact.
- **Financial Report:** Automatically calculates LCOE, NPV (VAN), and Payback time over 25 years.
- **Machine Learning:**
  - *Random Forest Regressor* for energy prediction.
  - *Isolation Forest* for real-time anomaly detection (Overheating, Shading, Soiling, Sensor faults).
- **MQTT Telemetry:** Streams real-time data and financial payloads to be consumed by the Flutter Dashboard.
- **Test Scenarios:** Built-in scenarios to simulate specific events (e.g., Sandstorms, Urgent Cleaning) for UI testing.

## Repository Structure

- `energy_3kw.csv`, `Weather1.csv`, `dustIQ.csv`: Historical datasets used for the ML models and calculations.
- `mqtt_simulator.py`: The main engine. Reads data, trains the models, calculates financials, and streams live data.
- `test_scenarios.py`: A lightweight script used to trigger specific edge-case scenarios on the Flutter UI.
- `requirements.txt`: Python dependencies.

## How to Run the Project

### 1. Clone the repository

```bash
git clone [https://github.com/oussemanaffetyy/smart-solar-iot-backend.git](https://github.com/oussemanaffetyy/smart-solar-iot-backend.git)
cd smart-solar-iot-backend
```
