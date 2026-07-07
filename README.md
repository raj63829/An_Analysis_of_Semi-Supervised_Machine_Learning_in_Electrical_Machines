# ElectroSense ML — Electrical Machine Fault Diagnosis Platform

**Semi-Supervised Machine Learning Framework for Fault Diagnosis and Predictive Maintenance of Electrical Machines**

> B.Tech / MCA Final Year Project | Django 4.x | scikit-learn | Python 3.11+

---

## 📋 Project Overview

ElectroSense ML is a full-stack Django web application that implements **Semi-Supervised Machine Learning** for diagnosing faults in electrical machines (DC Motors, PMSM, Induction Motors) using real sensor data.

The system uses **SelfTrainingClassifier** — a scikit-learn semi-supervised algorithm — where only a portion of the training data is labeled (simulating real industrial scenarios where labeling is expensive), and the model iteratively labels confident unlabeled predictions.

---

## 🏗️ System Architecture

```
Sensor Dataset (CSV, 50,000 rows)
         │
         ▼
  Data Preprocessing
  (Encoding + Scaling)
         │
         ▼
  Semi-Supervised ML
  SelfTrainingClassifier
  (RandomForest / DecisionTree /
   GradientBoosting / KNN)
         │
         ▼
  Trained Model (.pkl)
         │
         ▼
  Django Web Backend
         │
    ┌────┴────┐
    ▼         ▼
Dashboard  Prediction API
Charts     Fault Output
           Maintenance Alerts
```

---

## 🗂️ Project Structure

```
ElectricalMachineSSML/
├── manage.py
├── setup.py                    ← One-click setup
├── requirements.txt
├── README.md
│
├── ElectricalMachineSSML/      ← Django config
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── accounts/                   ← Auth (login/register/logout)
├── dashboard/                  ← Overview + charts
├── training/                   ← ML training + comparison
│   └── ml_utils.py             ← Core ML logic
├── prediction/                 ← Fault prediction interface
│
├── templates/
│   ├── base/layout.html        ← Shared sidebar layout
│   ├── accounts/
│   ├── dashboard/
│   ├── training/
│   └── prediction/
│
├── static/                     ← CSS / JS assets
├── media/datasets/             ← Dataset CSV
└── models_store/               ← Saved .pkl models + metadata
```

---

## ⚙️ Software Requirements

| Category   | Technology                        |
|------------|-----------------------------------|
| Backend    | Django 4.2, Python 3.11+          |
| ML         | scikit-learn, pandas, numpy, joblib |
| Viz        | matplotlib, seaborn, Chart.js 4.x |
| Frontend   | Bootstrap 5.3, HTML/CSS/JS        |
| Database   | SQLite (default) / MySQL optional |

---

## 💻 Hardware Requirements

| Component | Minimum      | Recommended  |
|-----------|-------------|--------------|
| Processor | Intel i3     | Intel i5/i7  |
| RAM       | 8 GB         | 16 GB        |
| Storage   | 10 GB free   | SSD 20 GB    |
| OS        | Windows / Linux / macOS |      |

---

## 🚀 Quick Start

### Step 1 — Clone / Extract project

```bash
cd ElectricalMachineSSML
```

### Step 2 — Create virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### Step 3 — Run setup script

```bash
python setup.py
```

This installs all dependencies, runs migrations, and creates an admin user.

### Step 4 — Start server

```bash
python manage.py runserver
```

### Step 5 — Open browser

```
http://127.0.0.1:8000/
```

**Default credentials:**
- Username: `admin`  
- Password: `admin123`

Or register a new account at `/accounts/register/`

---

## 📦 Manual Installation (Alternative)

```bash
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

---

## 🧠 Machine Learning Modules

### Semi-Supervised Learning

The core algorithm is **Self-Training** (sklearn's `SelfTrainingClassifier`):

1. Only `labeled_ratio` % of training data is labeled
2. The remaining data has labels masked as `-1` (unlabeled)
3. Base classifier trains on labeled data
4. Iteratively labels unlabeled samples with confidence ≥ 0.75
5. Model improves without requiring full annotation

### Available Models

| Model Key          | Algorithm                         |
|--------------------|-----------------------------------|
| `random_forest`    | RandomForestClassifier (n=100)    |
| `decision_tree`    | DecisionTreeClassifier (depth=12) |
| `gradient_boosting`| GradientBoostingClassifier (n=100)|
| `knn`              | KNeighborsClassifier (k=7)        |

### Features Used (15 + motor_type)

```
voltage_v, current_a, power_kw, temperature_c,
vibration_x, vibration_y, vibration_z,
speed_rpm, torque_nm, bearing_temp_c,
ambient_temp_c, humidity_pct, noise_db,
operating_hours, load_pct, motor_type
```

### Target Classes (10)

```
Healthy, Bearing_Fault, Rotor_Fault, Stator_Fault,
Misalignment, Imbalance, Overheating,
Lubrication_Issue, Voltage_Anomaly, Sensor_Failure
```

---

## 📊 Application Modules

### Module 1: Authentication
- Register / Login / Logout
- Session-based access control
- All ML pages require authentication

### Module 2: Dashboard (`/dashboard/`)
- Dataset statistics (50K rows, 10 fault classes)
- Pie chart — fault distribution
- Bar chart — motor type breakdown
- Doughnut chart — healthy vs faulty ratio
- Line chart — temperature trend
- Model accuracy comparison bar chart
- Recent prediction feed

### Module 3: Model Training (`/training/`)
- Train any of 4 models with configurable parameters
- Adjust labeled data ratio (10%–90%)
- Adjust sample size (2K–20K)
- View per-class Precision / Recall / F1
- Confusion matrix visualization (matplotlib)
- Actual vs Predicted distribution chart

### Module 4: Model Comparison (`/training/compare/`)
- Grouped bar chart (Accuracy / Precision / Recall / F1)
- Radar chart overlay for all models
- Multi-model line graph
- Accuracy leaderboard with progress bars

### Module 5: Fault Prediction (`/prediction/`)
- 15 sensor input fields with sliders
- Sample data loaders (Healthy / Fault presets)
- Real-time gauge visualization
- Maintenance alert rules engine
- Prediction history log

---

## 🔧 Maintenance Alert Rules

| Condition                   | Alert                              |
|-----------------------------|------------------------------------|
| Temperature > 75°C          | Cooling inspection required        |
| Bearing Temp > 80°C         | Lubrication / replacement needed   |
| Vibration X/Y > 0.5g        | Bearing / alignment inspection     |
| Current > 30A               | Electrical fault investigation     |
| Humidity > 85%              | Insulation failure risk            |
| Load > 90%                  | Overload — reduce or inspect drive |
| Operating Hours > 8,000     | Scheduled maintenance overdue      |

---

## 🗄️ Database Tables

| Table           | Description                        |
|-----------------|------------------------------------|
| `auth_user`     | Django auth (accounts)             |
| `TrainingRun`   | Model training history & metrics   |
| `PredictionLog` | Per-user fault prediction logs     |

---

## 📈 Expected Model Accuracy

Using 50,000-row dataset with 30% labeled ratio:

| Model              | Expected Accuracy |
|--------------------|-------------------|
| Random Forest      | 88% – 95%         |
| Gradient Boosting  | 85% – 93%         |
| Decision Tree      | 80% – 88%         |
| KNN                | 78% – 88%         |

---

## 🔗 URL Reference

| URL                        | View                    |
|----------------------------|-------------------------|
| `/`                        | Redirect → Dashboard    |
| `/accounts/login/`         | Login page              |
| `/accounts/register/`      | Registration page       |
| `/dashboard/`              | Main dashboard          |
| `/training/`               | Training home           |
| `/training/train/`         | POST — train model      |
| `/training/results/<key>/` | Model results           |
| `/training/compare/`       | Model comparison        |
| `/prediction/`             | Fault prediction form   |
| `/prediction/run/`         | POST — run prediction   |
| `/prediction/history/`     | Prediction history      |
| `/admin/`                  | Django admin panel      |

---

## 🎓 Academic Information

**Project Title:**  
*Semi-Supervised Machine Learning Framework for Fault Diagnosis and Predictive Maintenance of Electrical Machines Using Django*

**Domain:** Machine Learning, IoT, Predictive Maintenance  
**Level:** B.Tech / MCA Final Year  
**Dataset:** 50,000 sensor readings, 3 motor types, 10 fault classes  
**Algorithm:** Self-Training Semi-Supervised Classifier  

---

## 📝 License

For academic use only. Not intended for production deployment without additional security hardening.
