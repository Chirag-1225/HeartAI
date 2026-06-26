# ❤️ HeartAI – AI-Powered Heart Disease Prediction System

HeartAI is an AI-powered web application that predicts the likelihood of heart disease using **Machine Learning**. The project is built with **Python**, **Flask**, **Scikit-learn**, and **SQLite**, providing real-time predictions through an intuitive web interface along with a comprehensive model performance dashboard.

---

## 🚀 Features

### 🤖 Machine Learning

* Heart Disease Risk Prediction
* Multiple ML Models Comparison

  * Logistic Regression
  * Random Forest
  * Support Vector Machine (SVM)
* Best Model Selection using Recall & ROC-AUC
* Feature Importance Analysis

### 📊 Dashboard & Analytics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix
* ROC Curve
* Model Comparison Charts

### 🌐 Web Application

* Responsive Home Page
* Prediction Form
* Real-time Prediction Results
* Low Risk / High Risk Classification
* Dashboard for Model Performance

### 📄 Reports & APIs

* PDF Training Report
* Metrics API
* Health Check API
* Monitoring Script

---

## 🛠️ Tech Stack

### Backend

* Python
* Flask

### Machine Learning

* Scikit-learn
* Pandas
* NumPy
* Matplotlib

### Frontend

* HTML5
* CSS3
* JavaScript

### Database & Storage

* SQLite
* Pickle (.pkl)

---

## 💡 Concepts Used

* Machine Learning Classification
* Data Preprocessing
* Feature Engineering
* Model Evaluation
* Flask REST APIs
* Model Serialization
* Data Visualization
* Exception Handling
* Modular Project Structure

---

## 📂 Project Structure

```text
HeartAI/
├── data/
│   └── heart.csv
│
├── models/
│   ├── best_model.pkl
│   └── feature_columns.pkl
│
├── reports/
│   ├── metrics.json
│   └── training_report.pdf
│
├── src/
│   └── preprocessing.py
│
├── static/
│   ├── css/
│   ├── js/
│   ├── graphs/
│   └── screenshots/
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   └── dashboard.html
│
├── app.py
├── train.py
├── monitor.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Chirag-1225/heartai-heart-disease-prediction.git
```

Move into the project directory

```bash
cd heartai-heart-disease-prediction
```

Create Virtual Environment

```bash
python -m venv venv
```

Activate Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

Install Dependencies

```bash
pip install -r requirements.txt
```

Train the Model

```bash
python train.py
```

Run the Flask Application

```bash
python app.py
```

Open your browser

```text
http://127.0.0.1:5000
```

---

## 🌐 API Endpoints

| Endpoint     | Description                 |
| ------------ | --------------------------- |
| `/`          | Home Page                   |
| `/predict`   | Heart Disease Prediction    |
| `/dashboard` | Model Performance Dashboard |
| `/metrics`   | Model Metrics API           |
| `/health`    | Health Check API            |
| `/report`    | Download Training Report    |

---

## 📸 Screenshots

### 🏠 Home Page

### 📝 Prediction Form

### ✅ Low Risk Prediction

### ⚠️ High Risk Prediction

### 📊 Model Dashboard

### 📄 Training Report

> Place all screenshots inside the **screenshots/** folder and update the image paths in this README.

---

## 🎯 Future Improvements

* Deep Learning Model Integration
* XGBoost & LightGBM Support
* User Authentication
* Patient History Management
* Cloud Deployment
* Docker Support
* CI/CD Pipeline
* Explainable AI (SHAP/LIME)

---

## 👨‍💻 Author

**Chirag Saini**

⭐ If you found this project useful, consider giving it a star on GitHub.

