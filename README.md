# Customer Churn Prediction | ML + ANN + FastAPI

A customer churn prediction project that compares a **PyCaret Gradient Boosting Classifier (GBC)** with a **TensorFlow/Keras Artificial Neural Network (ANN)**. The trained models are exposed through a FastAPI application and can be tested from the browser using the interactive API documentation.

## Links

- **GitHub repository:** https://github.com/nijalathiya/customer-churn-api
- **Web application:** https://customer-churn-api-4gos.onrender.com/
- **API documentation (Swagger UI):** https://customer-churn-api-4gos.onrender.com/docs
- **Prediction endpoint:** `POST https://customer-churn-api-4gos.onrender.com/predict`

> The hosted service may take a short time to respond after an idle period on a free hosting instance.

## Project Overview

The goal is to predict whether a bank customer is likely to leave the bank.

- `Exited = 1` — Churn
- `Exited = 0` — Not Churn

The original CSV used in the notebook contains **10,000 rows and 14 columns**. The notebook removes the identifier columns `RowNumber`, `CustomerId`, and `Surname`, leaving 10 input features and the target column `Exited`.

## Workflow

1. **Data loading and exploration** — load `Customer_Churn_Modelling.csv` with Pandas and inspect its shape, descriptive statistics, feature distributions, and age outliers.
2. **Data cleaning and preparation** — remove identifier columns and encode `Gender` and `Geography` for the ML workflow.
3. **Machine Learning** — compare classification algorithms with PyCaret and select the Gradient Boosting Classifier from the experiment leaderboard.
4. **Deep Learning** — build and evaluate a binary-classification ANN using TensorFlow/Keras.
5. **Model persistence** — save the GBC model, ANN model, and ANN preprocessing pipeline.
6. **API development** — load the saved artifacts in FastAPI and expose a prediction endpoint.
7. **Deployment** — host the application on Render.

## Model Details

### Machine Learning — Gradient Boosting Classifier

The GBC was selected using a PyCaret `ClassificationExperiment` with `Exited` as the target. The saved GBC artifact includes the preprocessing pipeline used by the selected PyCaret model.

| Metric | Score |
|---|---:|
| Accuracy | 85.83% |
| AUC | 0.8575 |
| Precision | 77.18% |
| Recall | 43.13% |
| F1-score | 55.21% |

### Deep Learning — ANN

The ANN uses 13 preprocessed input features and the following architecture:

- Input: 13 features
- Hidden layer 1: 16 neurons, ReLU
- Hidden layer 2: 8 neurons, ReLU
- Output layer: 1 neuron, Sigmoid
- Optimizer: Adam (`learning_rate=0.001`)
- Loss: Binary cross-entropy
- Training: 100 epochs, batch size 32, 20% validation split

The ANN preprocessing pipeline uses median imputation and standard scaling for numeric features, most-frequent imputation and one-hot encoding for categorical features, and most-frequent imputation for binary features.

| Metric | Score |
|---|---:|
| Accuracy | 86.20% |
| ROC-AUC | 0.8628 |
| Precision | 74.72% |
| Recall | 48.65% |
| F1-score | 58.93% |

These are the notebook's recorded evaluation results. The metrics are reported for the project's evaluated test set; they are not a guarantee of performance on future customers.

## API Usage

The FastAPI application provides:

- `GET /` — serves the web interface (if `index.html` is present in the application directory and the root route is configured to return it).
- `POST /predict` — returns separate GBC and ANN predictions, plus the ANN probability.
- `GET /docs` — interactive Swagger UI for testing the API.

Example request body:

```json
{
  "CreditScore": 650,
  "Geography": "Germany",
  "Gender": "Female",
  "Age": 42,
  "Tenure": 5,
  "Balance": 120000,
  "NumOfProducts": 2,
  "HasCrCard": 1,
  "IsActiveMember": 1,
  "EstimatedSalary": 100000
}
```

Example response shape:

```json
{
  "GBC_Prediction": "Not Churn",
  "ANN_Prediction": "Not Churn",
  "ANN_Probability": 0.121
}
```

The response above is an illustrative example, not a guaranteed result for the sample request.

## Repository Structure

```text
customer-churn-api/
├── customer_ann.ipynb
├── main.py
├── index.html
├── requirements.txt
├── .python-version
├── customer_churn_gbc.pkl
├── customer_churn_ann.keras
└── customer_churn_preprocessor.pkl
```

`Customer_Churn_Modelling.csv` is used by the notebook but is not listed above as a repository file. Add the CSV only if its source and redistribution terms permit public sharing. Otherwise, obtain the dataset from its authorized source and place it beside the notebook before running the notebook.

## Run Locally

Use Python 3.13, then install the dependencies and start the API from the directory containing `main.py`:

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Open these local addresses:

- Web application: `http://127.0.0.1:8000/`
- Swagger UI: `http://127.0.0.1:8000/docs`

Keep the saved model files and `index.html` in the same directory as `main.py`, as expected by the application paths.

## Tech Stack

- Python 3.13
- Pandas, NumPy, Scikit-learn
- PyCaret
- TensorFlow / Keras
- FastAPI and Pydantic
- Joblib
- HTML, CSS, JavaScript
- GitHub and Render

## Notes

- Predictions are model estimates for educational and demonstration purposes; they should not be treated as financial or business guarantees.
- Confirm the dataset's original source and license before redistributing the CSV.
- The ANN and GBC use their saved preprocessing/model pipelines. Keep the model artifacts and preprocessing file together when deploying.

---

**Project by Nija Lathiya**
