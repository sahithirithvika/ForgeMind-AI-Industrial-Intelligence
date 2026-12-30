# ForgeMind AI

### Autonomous Industrial Intelligence for Monitoring Heavy-Machinery Health

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**ForgeMind AI** is an industrial machine-health analytics platform designed to help maintenance engineers identify abnormal operating conditions, compare observed equipment behavior with model predictions, and prioritize decisions using measured test-rig data.

The current dashboard provides a reproducible research interface for three public equipment datasets. It uses random-forest models, independent validation partitions, integrity-checked Parquet data, interactive sensor plots, prediction review, and CSV export.

> **Scope:** This repository is a software prototype and research dashboard. It does not provide live plant telemetry, confirmed field failure probabilities, service-life guarantees, or production maintenance dispatch.

---

## Why ForgeMind AI?

Unexpected machinery failures can cause downtime, expensive repairs, missed production targets, and operational inefficiency. Reactive and calendar-based maintenance can miss early degradation signals because they do not continuously evaluate operating conditions.

ForgeMind AI explores a software-led predictive maintenance workflow:

- Analyze equipment sensor and condition data
- Compare actual and predicted equipment states
- Detect unexpected anomalies or component degradation
- Review validation performance without mixing in test data
- Export model outputs for further engineering review
- Keep source measurements and experimental limitations visible

## Key Capabilities

- **Three measured equipment datasets** — pump operations, hydraulic systems, and bearing tests
- **Six predictive targets** — anomaly state, four hydraulic conditions, and nominal bearing lifetime
- **Random-forest modeling** — 150 estimators with a fixed seed for reproducible results
- **Independent validation review** — held-out observations remain separate from training
- **Interactive measurements** — inspect recorded signals and reference/prediction values
- **Clear model metrics** — macro F1 for classification and mean absolute error for regression
- **Detailed prediction review** — class reports, misclassified observations, and absolute-error ranking
- **CSV export** — download the complete validation table for the selected dataset and target
- **Data integrity checks** — SHA-256 validation blocks missing or modified measured files
- **Dark industrial UI** — Streamlit interface styled for monitoring and analytics workflows

---

## Dashboard Preview

The app is organized around three guided areas:

| Area | Purpose |
| --- | --- |
| **Measurements** | Explore a selected sensor channel and compare observed values with model predictions |
| **Prediction review** | Inspect class-level scores or the largest bearing prediction errors |
| **Export** | Review and download validation predictions as CSV |

The sidebar controls the dataset and prediction target:

```text
Measured dataset
├── SKAB · Pump valves
├── ZeMA · Hydraulics
└── PRONOSTIA · Bearings

Model target
├── Pump anomaly
├── Cooler condition
├── Valve condition
├── Leakage grade
├── Accumulator pressure
└── Time to final snapshot
```

---

## Supported Measurements

| Dataset | Validation unit | Prediction target | Validation metric |
| --- | --- | --- | --- |
| [SKAB pump](data/measured/README.md) | Pump valve run | Current anomaly state | Macro F1 |
| [ZeMA hydraulics](data/measured/README.md) | Complete 60-second cycle | Cooler, valve, leakage, or accumulator condition | Macro F1 |
| [PRONOSTIA bearings](data/measured/BEARINGS.md) | Bearing snapshot | Nominal seconds to the final snapshot | Mean absolute error |

The pump data contains **22,472 readings** and the hydraulic data contains **2,205 cycles**. Bearing modeling uses the supplied bearing snapshot subset and clearly labels its test-rig limitations.

---

## Technology Stack

| Component | Technology |
| --- | --- |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Data processing | Pandas and NumPy |
| Machine learning | scikit-learn Random Forest |
| Storage | Apache Parquet through PyArrow |
| Data validation | SHA-256 checks and schema/partition guards |
| Testing | Python `unittest` and Streamlit AppTest |

---

## System Workflow

```mermaid
flowchart LR
    A["Measured rig data"] --> B["Integrity and schema validation"]
    B --> C["Independent train / validation / test partitions"]
    C --> D["Random Forest training"]
    D --> E["Validation inference"]
    E --> F["Metrics and prediction review"]
    F --> G["Interactive Plotly dashboard"]
    F --> H["CSV export"]
```

The application trains only on the `train` partition, predicts for the `validation` partition, and reserves the `test` partition for final assessment. It does not expose test labels to model training or dashboard inference.

---

## Getting Started

### Prerequisites

- Python 3.12
- `pip`
- A virtual environment is recommended

### Installation

```bash
git clone https://github.com/sahithirithvika/ForgeMind-AI-Industrial-Intelligence.git
cd ForgeMind-AI-Industrial-Intelligence

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### Run the Dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed by Streamlit, normally:

```text
http://localhost:8501
```

### Run Tests

```bash
python -m unittest -v test_measured
```

The test suite verifies data partitions, missing-file handling, dashboard execution, and validation predictions.

---

## Repository Structure

```text
.
├── app.py                  # Streamlit dashboard
├── engine/
│   └── measured.py         # Data loading and model evaluation
├── data/
│   └── measured/
│       ├── pump.parquet
│       ├── hydraulic.parquet
│       ├── bearings.parquet
│       ├── schema.json
│       ├── bearing_schema.json
│       └── SHA256SUMS
├── test_measured.py        # Data and dashboard tests
├── requirements.txt
└── README.md
```

Additional legacy scoring modules remain in `engine/` for prototype reference. The current dashboard uses the measured-data engine and does not use the retired simulated fleet workflow.

---

## Evaluation Principles

- Training features are read only from approved measurement schemas
- Labels, IDs, split columns, timestamps, and future measurements are excluded from features
- Pump runs and hydraulic conditions remain separated across partitions
- Classification performance uses balanced random forests and macro F1
- Bearing regression uses mean absolute error on its held-out bearing
- Test partitions remain reserved and are not used for dashboard evaluation
- Dataset integrity is checked through SHA-256 hashes

These baselines demonstrate controlled equipment analysis. They do not establish industrial failure prevalence, plant-level downtime impact, or real-world remaining useful life.

---

## Original Project Scope

The Mini Project concept proposed a broader industrial intelligence platform with 30 virtual machines across six machine types and seven sensor channels. The presentation organized the solution into sensor monitoring, data processing, anomaly detection, explainable fault diagnosis, health and risk assessment, alerts, edge/IoT integration, and industrial reporting.

The current implementation intentionally uses recorded laboratory and test-rig datasets instead of fabricated fleet readings. This makes the current dashboard more reproducible and auditable; fleet simulation, live IoT ingestion, work-order integration, and physical Edge AI deployment remain future work.

### Target Users

- Maintenance engineers
- Production managers
- Plant supervisors
- Industrial technicians
- System administrators

### Target Industries

- Automotive manufacturing
- CNC machining
- Heavy machinery
- Steel and metal processing
- General industrial manufacturing

---

## Data and Licensing

The repository code is distributed under the [GNU General Public License v3](LICENSE).

The measured datasets retain their respective source terms:

- **SKAB pump data:** source snapshot distributed under the GPL as stated in the repository data notes
- **ZeMA hydraulic data:** source dataset under CC BY 4.0
- **PRONOSTIA bearing data:** commercial rights in the project sources remain unresolved

See [data/measured/README.md](data/measured/README.md) and [data/measured/BEARINGS.md](data/measured/BEARINGS.md) before redistributing or deploying the data.

---

## Team

**Team No. 5**

Department of CSE — AIML

BVRIT Hyderabad College of Engineering for Women

| Team Member | Roll Number |
| --- | --- |
| Katakam Sahithi Rithvika | 24WH1A6615 |
| Sai Spoorthy Eturu | 24WH1A6633 |
| Kommera Harihansika | 25WH1A6601 |

---

## Project Resources

| Resource | Link |
| --- | --- |
| Demo video | [Watch demo](https://drive.google.com/file/d/1jNz-bE_ieMWNWcXRPYZp_JH1s0fDf2gA/view?usp=sharing) |
| Presentation | [View PPT](https://drive.google.com/file/d/1QWKnbLyhb1Y3wDlxHqAYkKZhyskBzBKX/view?usp=sharing) |
| Project files | [Open Drive folder](https://drive.google.com/drive/folders/1vA5NphjBqNW6HphrO5ix6wKoz5CqyJZ6?usp=sharing) |

---

## Roadmap

- [ ] Add live sensor and PLC/SCADA ingestion
- [ ] Extend support for 30-machine fleet monitoring
- [ ] Add per-machine health scores and remaining useful-life estimates
- [ ] Integrate work orders and maintenance-alert workflows
- [ ] Deploy an Edge AI inference service
- [ ] Validate models on site-specific labeled field data
- [ ] Add role-based access and report scheduling
