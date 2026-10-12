# Battery Remaining Useful Life (RUL) — Data Engineering Project

## Overview

This project builds an end-to-end data engineering pipeline for electric vehicle battery data, with a machine learning component to estimate battery Remaining Useful Life (RUL).

The project combines Python-based data ingestion, cleaning, feature engineering, exploratory data analysis (EDA), MySQL storage, SQL-based data validation, and regression modeling.

The primary goal is to transform raw battery observations and metadata into a structured, validated dataset suitable for analysis and RUL prediction.

## Tech Stack

* **Python** — pipeline development and machine learning
* **Pandas and NumPy** — data manipulation and feature engineering
* **MySQL 8.0** — relational storage and SQL analysis
* **SQLAlchemy and MySQL Connector/Python** — database connectivity
* **Scikit-learn** — preprocessing, regression models, and evaluation
* **Matplotlib and Seaborn** — exploratory data visualizations
* **python-dotenv** — environment-based configuration

## Project Architecture

The pipeline follows these main stages:

1. **Data ingestion** — load battery metadata and cycle-level observations.
2. **Data cleaning** — handle data quality issues and prepare consistent records.
3. **Feature engineering** — derive lifecycle, State of Health (SOH), degradation, equivalent full cycle (EFC), power, temperature, and utilization features.
4. **Exploratory data analysis** — examine battery lifecycle, degradation, climate, chemistry, and usage patterns.
5. **Database loading** — store metadata, raw observations, and processed observations in MySQL.
6. **SQL analytics and validation** — use database views and validation queries to check the processed data and prepare model inputs.
7. **RUL modeling** — preprocess features, train regression models, and evaluate performance on validation data.

## Repository Structure

```text
Battery-RUL-DE/
├── datasets/
├── database/
│   └── schema.sql
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── cleaning.py
│   ├── feature_engineering.py
│   ├── eda.py
│   ├── database.py
│   ├── database_loading.py
│   ├── load_metadata.py
│   ├── load_observations.py
│   ├── load_processed_data.py
│   ├── model_data.py
│   ├── model_preprocessing.py
│   ├── train_model.py
│   └── ...
├── tests/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The dataset contains:

* **200 batteries**
* **172,779 cycle-level observations**
* Battery metadata, including chemistry, manufacturer, climate zone, nominal capacity, and usage strategy
* Operational measurements, including temperature, voltage, current, State of Health, and charge/discharge characteristics

Batteries are assigned to disjoint training, validation, and test splits: 140 for training, 30 for validation, and 30 for testing. Only batteries with an observed end-of-life cycle contribute labeled RUL observations, resulting in 129,523 labeled observations from 171 batteries.

## Database Design

The MySQL database is named `battery_rul_db`.

The core tables are:

| Table                            | Purpose                                       |
| -------------------------------- | --------------------------------------------- |
| `battery_metadata`               | Battery-level descriptive information         |
| `battery_observations`           | Original cycle-level observations             |
| `battery_processed_observations` | Cleaned observations with engineered features |

SQL views provide lifecycle summaries, group-level analyses, RUL distributions, and model-ready data through `vw_rul_model_data`.

## Data Quality and Feature Engineering

Validation checks cover record counts, missing values, cycle ordering, feature calculations, and RUL target consistency.

Key validated properties include:

* The processed dataset contains 172,779 observations.
* The model-ready view contains 129,523 labeled observations from 171 batteries that reached end of life.
* The RUL target is calculated as the final observed end-of-life cycle minus the current cycle index.
* The RUL target was verified against the database records, with no mismatches in the labeled observations.
* Battery-level training, validation, and test splits are disjoint.
* The cycle interval and SOH degradation-rate calculations were checked against timestamp differences.

End of life is defined using a State of Health threshold of 70%. Batteries that have not reached the threshold do not have an observed end-of-life cycle and are excluded from the labeled RUL modeling view.

Features that rely on future lifecycle information, such as the maximum observed cycle and cycle progress relative to that maximum, are excluded from model inputs.

## Exploratory Data Analysis

The EDA examines relationships between battery lifecycle and:

* Climate zone
* Usage strategy
* Battery chemistry
* Depth of discharge
* SOH degradation rate
* Operating conditions

The visualizations are generated by `src/eda.py`. Selected figures can be added to this README as portfolio illustrations.

## Machine Learning

The modeling workflow uses a scikit-learn preprocessing pipeline with numeric imputation and scaling, categorical imputation, and one-hot encoding.

Models evaluated include:

* Dummy regression baseline
* Random Forest Regressor
* HistGradientBoosting Regressor

### Validation results

The HistGradientBoosting model achieved the following validation metrics:

| Metric                         | Validation result |
| ------------------------------ | ----------------: |
| Mean Absolute Error (MAE)      |      46.26 cycles |
| Root Mean Squared Error (RMSE) |      68.84 cycles |
| R²                             |            0.9389 |

For comparison, the DummyRegressor baseline achieved an MAE of 233.71 cycles, an RMSE of 280.16 cycles, and an R² of -0.0122.

These results indicate that the trained model substantially outperforms a simple mean-prediction baseline on the validation set. Performance varies across RUL ranges, so aggregate metrics should not be interpreted as uniform accuracy across the battery lifecycle.

The test set is reserved for final evaluation and should not be used for iterative feature or model selection.

## Setup

### Requirements

* Python 3.12
* MySQL Server 8.0
* Git

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Battery-RUL-DE
```

Replace `<your-repository-url>` with the HTTPS or SSH URL of your GitHub repository.

### 2. Create and activate a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure database credentials

Create a `.env` file in the project root with your MySQL connection details:

```dotenv
DB_HOST=localhost
DB_PORT=3306
DB_NAME=battery_rul_db
DB_USER=your_mysql_username
DB_PASSWORD=your_mysql_password
```

Replace the username and password with your own MySQL credentials. Do not commit `.env` or real credentials to GitHub.

### 5. Initialize the database

Run `sql/schema.sql` in MySQL Workbench or another MySQL client. The script creates the `battery_rul_db` database and the following tables:

* `battery_metadata` — battery-level metadata and dataset split assignments.
* `battery_observations` — raw cycle-level battery observations.
* `battery_processed_observations` — observations enriched with merged metadata and engineered features.

The schema script is intended for initial setup. It does not recreate tables that already exist.

### 6. Run the pipeline

After installing the dependencies, configuring `.env`, and initializing the database, run the main pipeline from the project root:

```powershell
python main.py
```
The main pipeline handles ingestion, cleaning, feature engineering, and exploratory data analysis. Database loading and model training are performed by separate scripts in `src/` and must be run according to their dependencies.

## Limitations and Future Improvements

* Improve documentation of the dataset's original feature definitions and provenance.
* Confirm the point-in-time availability and definition of cumulative high-temperature exposure before considering it as a model input.
* Add selected EDA figures to the README.
* Expand automated tests and document how to execute them.
* Evaluate performance by lifecycle range and investigate systematic prediction bias.
* Improve reproducibility by documenting the exact execution order of the database-loading scripts.

## Notes

This is a portfolio data engineering and machine learning project. The model results are experimental and should not be interpreted as a validated battery safety assessment or production-ready prediction service.
