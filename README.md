# AI-Based Insider Threat Detection System

## Overview

This project is an AI-based anomaly detection system designed to identify potentially suspicious activities from raw log data.

The application allows users to upload a CSV log file and dynamically analyzes the data using multiple machine learning-based anomaly detection techniques. The results are presented through an interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- Seaborn

## Machine Learning Techniques

- Isolation Forest
- One-Class SVM
- Autoencoder using MLPRegressor

## Key Features

- Upload raw CSV log files
- Automatic preprocessing of numerical and categorical data
- Categorical feature encoding
- Multiple anomaly detection algorithms
- Severity scoring
- Anomaly ranking
- Interactive filtering
- Interactive Plotly visualization
- Matplotlib visualization
- Download filtered anomaly results as CSV
- Identification of critical anomalies

## How It Works

1. Upload a CSV log file through the Streamlit interface.
2. The application preprocesses numerical and categorical features.
3. Categorical values are encoded for machine learning processing.
4. Isolation Forest, One-Class SVM, and an autoencoder-based model analyze the data.
5. The outputs from the models are combined into a severity score.
6. Records meeting the anomaly threshold are identified as potential anomalies.
7. Results are ranked and displayed through an interactive dashboard.
8. Filtered results can be downloaded as a CSV file.

## Installation

Clone the repository and install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the following command:

```bash
streamlit run dynamic_raw_log_dashboard.py
```

The application will open in the browser.

## Project Type

Academic Cybersecurity Project

## Author

Manan Munjal
