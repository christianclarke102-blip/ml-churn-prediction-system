# ml-churn-prediction-system
End-to-end machine learning system for customer churn prediction
## Model Performance

**Confusion Matrix**
![Confusion Matrix](reports/figures/confusion_matrix.png)

**ROC Curve**
![ROC Curve](reports/figures/roc_curve.png)

## Prediction API

The trained churn model is served via a FastAPI application.

**Endpoints**
- `GET /health`
- `GET /features`
- `POST /predict`

**Example Response**
```json
{
  "churn_probability": 0.65,
  "churn_prediction": 1
}
