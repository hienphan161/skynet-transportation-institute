# Baseline Model Deployment Guide
Generated: 2025-12-30 11:22:05

## Champion Models

### Price Prediction Model
- **Model**: LightGBM 
- **File**: `price_prediction_lightgbm.joblib`
- **Performance**: RMSE $4.45, MAPE 22.33%
- **Target**:  ACHIEVED (<$9.32 RMSE)

### Demand Forecasting Model  
- **Model**: LightGBM
- **File**: `demand_prediction_lightgbm.joblib`
- **Performance**: MAPE 24.61%
- **Target**:  MISSED (<15% MAPE)

## Usage Example

```python
import joblib
import pandas as pd

# Load baseline models
price_model = joblib.load('models_baseline/module2_price_prediction_lightgbm.joblib')
demand_model = joblib.load('models_baseline/module2_demand_prediction_lightgbm.joblib') 

# Make predictions
price_pred = price_model.predict(price_features)
demand_pred = demand_model.predict(demand_features)
```

## Features Required

### Price Prediction (43 features):
- hour
- day_of_week
- month
- day_of_month
- is_weekend
- is_rush_hour
- is_late_night
- is_business_hours
- is_weekend_night
- is_luxury_hour
...

### Demand Forecasting (14 features):
- hour
- day_of_week
- is_weekend
- is_rush_hour
- is_business_hours
- temperature
- precipIntensity
- humidity
- windSpeed
- visibility
...
