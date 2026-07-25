# Customer Churn Prediction Platform

## Project Overview

The Customer Churn Prediction Platform is an end-to-end Machine Learning application that predicts whether a customer is likely to leave a company based on customer information. The project combines machine learning, REST APIs, and Docker containerization to provide real-time predictions through a FastAPI backend.

---

## Features

* Customer churn prediction using Machine Learning
* RESTful API built with FastAPI
* Interactive API documentation with Swagger UI
* Docker containerization
* Input validation using Pydantic
* Real-time prediction endpoint
* Easy deployment to cloud platforms

---

## Technologies Used

### Programming Language

* Python 3.11

### Machine Learning

* Scikit-learn
* XGBoost
* Joblib

### Backend

* FastAPI
* Uvicorn
* Pydantic

### Data Processing

* Pandas
* NumPy

### Containerization

* Docker

### Version Control

* Git
* GitHub

---

## Project Structure

```text
Customer-churn-platform/
│
├── src/
│   ├── api/
│   ├── models/
│   └── ...
│
├── models/
├── data/
├── notebooks/
├── tests/
│
├── Dockerfile
├── requirements.txt
├── README.md
├── .gitignore
└── .dockerignore
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/mishalfatima1144/Customer-churn-platform.git
```

Move into the project folder

```bash
cd Customer-churn-platform
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate it

Windows

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the API

Start the FastAPI server

```bash
uvicorn src.api.app:app --reload
```

Open your browser

```
http://localhost:8000
```

Swagger Documentation

```
http://localhost:8000/docs
```

---

## Running with Docker

Build the Docker image

```bash
docker build -t customer-churn-api .
```

Run the Docker container

```bash
docker run -p 8000:8000 customer-churn-api
```

API URL

```
http://localhost:8000
```

Swagger

```
http://localhost:8000/docs
```

---

## API Endpoints

### Home

GET /

Returns a welcome message.

### Prediction

POST /predict

Predicts whether a customer is likely to churn.

---

## Example Prediction Request

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 85.5,
  "TotalCharges": 1026.0
}
```

---

## Example Response

```json
{
  "prediction": "Churn",
  "probability": 0.91
}
```

---

## Future Improvements

* User authentication
* Batch predictions
* CSV upload
* Model monitoring
* Cloud deployment
* CI/CD pipeline
* React dashboard
* Database integration

---

## Author

**Mishal Fatima**

GitHub:
https://github.com/mishalfatima1144

---

## License

This project is intended for educational and research purposes.

## Deployment

This project is containerized using Docker and can be run locally.

Due to free hosting limitations for Docker-based applications, a public deployment is not included. The API can be started locally using Docker or Python.

Run locally:

```bash
docker build -t customer-churn-api .
docker run -p 8000:8000 customer-churn-api

