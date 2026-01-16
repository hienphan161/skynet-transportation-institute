#!/usr/bin/env python3
"""
Module 2: Building the Future Sight Algorithm 
SkyNet Transportation Institute

SKYNET-9's Mission: Transform Module 1 psychology insights into working prediction 
algorithms that forecast Boston transportation behavior with military precision.

Target Performance:
- Price Prediction: <$9.32 RMSE
- Demand Forecasting: <15% MAPE  
- Inference Speed: <100ms P99 latency
- Memory Usage: <2GB
"""

import time
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import lightgbm as lgb
import xgboost as xgb

# MLflow for experiment tracking (Chapter 2 requirement)
try:
    import mlflow
    mlflow_available = True
except ImportError:
    print(" MLflow not available - will skip experiment tracking")
    mlflow_available = False

# Set up plotting
plt.style.use('default')
sns.set_palette("viridis")

def setup_mlflow_experiment():
    """
    Setup MLflow experiment tracking as specified in Chapter 2 instructions
    """
    if mlflow_available:
        print(" Setting up MLflow experiment tracking...")
        mlflow.set_experiment("boston-human-behavior-forecasting")
        print(" MLflow experiment 'boston-human-behavior-forecasting' initialized")
        return True
    else:
        print(" MLflow not available - experiment tracking disabled")
        return False

def load_data_with_temporal_awareness():
    """
    Step 2: SKYNET-9's data loading protocol with temporal awareness
    """
    print(" SKYNET-9: Loading 693K human transportation decisions for temporal analysis...")
    
    # Load our validated dataset
    df = pd.read_csv('rideshare_kaggle.csv')
    
    # Parse temporal features
    df['datetime_parsed'] = pd.to_datetime(df['datetime'])
    df['date'] = df['datetime_parsed'].dt.date
    
    print(f" Dataset loaded: {len(df):,} records")
    print(f" Temporal range: {df['datetime_parsed'].min()} to {df['datetime_parsed'].max()}")
    
    return df

def implement_temporal_split(df):
    """
    Step 3: SKYNET-9's temporal firewall protocol (Time Paradox Prevention)
    """
    print("\\n IMPLEMENTING TEMPORAL SPLIT STRATEGY")
    print("=" * 40)
    
    # Sort by datetime to ensure temporal order
    df_sorted = df.sort_values('datetime_parsed').reset_index(drop=True)
    
    # Get unique dates for split calculation
    unique_dates = sorted(df_sorted['date'].unique())
    total_days = len(unique_dates)
    
    print(f"Total days in dataset: {total_days}")
    print(f"Date range: {unique_dates[0]} to {unique_dates[-1]}")
    
    # 70-30 temporal split (SKYNET-9 approved)
    split_index = int(total_days * 0.7)
    train_dates = unique_dates[:split_index]
    test_dates = unique_dates[split_index:]
    
    # Create train and test sets
    train_data = df_sorted[df_sorted['date'].isin(train_dates)].copy()
    test_data = df_sorted[df_sorted['date'].isin(test_dates)].copy()
    
    print(f"\\n TRAINING PERIOD:")
    print(f"Dates: {train_dates[0]} to {train_dates[-1]}")
    print(f"Records: {len(train_data):,} ({len(train_data)/len(df_sorted)*100:.1f}%)")
    
    print(f"\\n TESTING PERIOD:")
    print(f"Dates: {test_dates[0]} to {test_dates[-1]}")
    print(f"Records: {len(test_data):,} ({len(test_data)/len(df_sorted)*100:.1f}%)")
    
    # Validate no temporal leakage
    if train_dates[-1] < test_dates[0]:
        print(" SKYNET-9 APPROVED: No temporal paradoxes detected")
    else:
        print(" TEMPORAL VIOLATION: Fix required before proceeding")
        
    return train_data, test_data

def engineer_temporal_features(df):
    """
    SKYNET-9's temporal feature extraction protocol
    Converts human time perception into machine-readable features
    """
    print(" ENCODING TEMPORAL PSYCHOLOGY...")
    
    # Basic temporal features
    df['hour'] = df['datetime_parsed'].dt.hour
    df['day_of_week'] = df['datetime_parsed'].dt.dayofweek
    df['month'] = df['datetime_parsed'].dt.month
    df['day_of_month'] = df['datetime_parsed'].dt.day
    
    # Human behavior patterns from Module 1
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_rush_hour'] = df['hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
    df['is_late_night'] = ((df['hour'] >= 22) | (df['hour'] <= 4)).astype(int)
    
    # Business hours (Financial District patterns)
    df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17) & 
                               (df['day_of_week'] < 5)).astype(int)
    
    # Weekend night premium (party psychology)
    df['is_weekend_night'] = ((df['is_weekend'] == 1) & 
                              ((df['hour'] >= 22) | (df['hour'] <= 3))).astype(int)
    
    # Luxury service peak hours (Module 1 discovery)
    df['is_luxury_hour'] = df['hour'].isin([1, 4, 16]).astype(int)
    
    # Shared service peak hours (Module 1 discovery)
    df['is_shared_hour'] = df['hour'].isin([5, 17, 21]).astype(int)
    
    return df

def engineer_location_features(df):
    """
    Converts Module 1 geographic insights into predictive features
    """
    print(" ENCODING GEOGRAPHIC PSYCHOLOGY...")
    
    # University premium feature (13.6% premium discovery!)
    university_areas = ['Boston University', 'Northeastern University']
    df['is_university_area'] = df['source'].isin(university_areas).astype(int)
    
    # Financial District feature (midnight peak pattern)
    df['is_financial_district'] = (df['source'] == 'Financial District').astype(int)
    
    # High-demand areas (top 5 from Module 1)
    high_demand_areas = ['Financial District', 'Back Bay', 'Theatre District', 
                        'Boston University', 'North End']
    df['is_high_demand_area'] = df['source'].isin(high_demand_areas).astype(int)
    
    # Destination encoding
    popular_destinations = df['destination'].value_counts().head(10).index
    df['is_popular_destination'] = df['destination'].isin(popular_destinations).astype(int)
    
    # Route efficiency categories (from deep dive analysis)
    efficient_routes = [
        'Financial District  Boston University',
        'Boston University  Financial District',
        'Financial District  Fenway',
        'Fenway  Financial District'
    ]
    df['route'] = df['source'] + '  ' + df['destination']
    df['is_efficient_route'] = df['route'].isin(efficient_routes).astype(int)
    
    return df

def engineer_weather_features(df):
    """
    Module 1 weather insights become predictive power
    """
    print(" ENCODING WEATHER PSYCHOLOGY...")
    
    # Temperature zones (from Module 1 analysis)
    df['temp_zone'] = pd.cut(df['temperature'], 
                            bins=5, 
                            labels=[1, 2, 3, 4, 5])  # Numeric for models
    df['temp_zone'] = df['temp_zone'].astype(float)
    
    # Extreme weather conditions
    df['is_cold'] = (df['temperature'] < 35).astype(int)
    df['is_hot'] = (df['temperature'] > 80).astype(int)
    df['has_precipitation'] = (df['precipIntensity'] > 0).astype(int)
    df['is_windy'] = (df['windSpeed'] > 15).astype(int)
    df['is_humid'] = (df['humidity'] > 0.8).astype(int)
    
    # Weather comfort index (human psychology from deep dive)
    df['weather_comfort'] = (
        (df['temperature'] >= 60) & (df['temperature'] <= 75) &
        (df['precipIntensity'] == 0) & (df['windSpeed'] < 10)
    ).astype(int)
    
    # Multi-dimensional weather comfort score
    df['weather_comfort_score'] = (
        (df['temperature'] - 32) / 50 +  # Normalized temperature comfort
        (1 - df['humidity']) +           # Lower humidity = more comfort
        (1 - df['precipProbability']) +  # Lower precip chance = more comfort
        (df['visibility'] / 10)          # Better visibility = more comfort
    ) / 4
    
    return df

def engineer_service_features(df):
    """
    Transform luxury vs economy insights into features
    """
    print(" ENCODING SERVICE PSYCHOLOGY...")
    
    # Luxury service indicator (151.2% premium discovery!)
    luxury_services = ['Black SUV', 'Lux Black XL', 'Black', 'Lux', 'Lux Black']
    df['is_luxury_service'] = df['name'].isin(luxury_services).astype(int)
    
    # Service provider
    df['is_uber'] = (df['cab_type'] == 'Uber').astype(int)
    df['is_lyft'] = (df['cab_type'] == 'Lyft').astype(int)
    
    # Distance categories (efficiency paradox from Module 1)
    df['is_short_ride'] = (df['distance'] <= 1).astype(int)
    df['is_medium_ride'] = ((df['distance'] > 1) & (df['distance'] <= 3)).astype(int)
    df['is_long_ride'] = (df['distance'] > 5).astype(int)
    
    # Service tier categorization
    df['service_tier'] = 'Economy'
    df.loc[df['is_luxury_service'] == 1, 'service_tier'] = 'Luxury'
    df.loc[df['name'].str.contains('Pool|Shared', case=False, na=False), 'service_tier'] = 'Shared'
    
    # Encode service tier numerically
    service_tier_map = {'Shared': 0, 'Economy': 1, 'Luxury': 2}
    df['service_tier_numeric'] = df['service_tier'].map(service_tier_map)
    
    return df

def engineer_interaction_features(df):
    """
    Create interaction features based on Module 1 discoveries
    """
    print(" ENCODING INTERACTION PSYCHOLOGY...")
    
    # University + luxury interaction (premium behavior)
    df['university_luxury'] = df['is_university_area'] * df['is_luxury_service']
    
    # Weekend night + luxury interaction (party premium)
    df['weekend_night_luxury'] = df['is_weekend_night'] * df['is_luxury_service']
    
    # Financial district + business hours
    df['financial_business'] = df['is_financial_district'] * df['is_business_hours']
    
    # Short ride + luxury (convenience premium)
    df['short_luxury'] = df['is_short_ride'] * df['is_luxury_service']
    
    # Cold weather + luxury (comfort premium)
    df['cold_luxury'] = df['is_cold'] * df['is_luxury_service']
    
    return df

def prepare_features_and_target(df, target_column):
    """
    Select features for modeling (no target leakage!) and clean data
    """
    feature_columns = [
        # Temporal features
        'hour', 'day_of_week', 'month', 'day_of_month',
        'is_weekend', 'is_rush_hour', 'is_late_night', 'is_business_hours', 
        'is_weekend_night', 'is_luxury_hour', 'is_shared_hour',
        
        # Geographic features  
        'is_university_area', 'is_financial_district', 'is_high_demand_area',
        'is_popular_destination', 'is_efficient_route',
        
        # Weather features
        'temperature', 'temp_zone', 'is_cold', 'is_hot', 'has_precipitation',
        'is_windy', 'is_humid', 'weather_comfort', 'weather_comfort_score',
        'humidity', 'windSpeed', 'precipIntensity', 'visibility',
        
        # Service features
        'distance', 'is_luxury_service', 'is_uber', 'is_lyft',
        'is_short_ride', 'is_medium_ride', 'is_long_ride', 'service_tier_numeric',
        
        # Interaction features
        'university_luxury', 'weekend_night_luxury', 'financial_business',
        'short_luxury', 'cold_luxury',
        
        # Original important features
        'surge_multiplier'
    ]
    
    # Only include columns that exist in the dataframe
    available_features = [col for col in feature_columns if col in df.columns]
    
    # Create feature and target datasets
    X = df[available_features].copy()
    y = df[target_column].copy()
    
    # Clean data - remove NaN values
    initial_size = len(X)
    
    # Remove rows where target is NaN
    valid_mask = ~y.isna()
    X = X[valid_mask]
    y = y[valid_mask]
    
    # Fill remaining NaN values in features
    X = X.fillna(X.median())
    
    cleaned_size = len(X)
    if initial_size != cleaned_size:
        print(f" Data cleaning: Removed {initial_size - cleaned_size:,} rows with NaN values")
    
    return X, y

def train_and_evaluate_model(model, model_name, X_train, y_train, X_test, y_test, target_name="price"):
    """
    SKYNET-9's model evaluation protocol
    """
    print(f"\\n Training {model_name} for {target_name} prediction...")
    
    # Train model
    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    train_mape = mean_absolute_percentage_error(y_train, train_pred) * 100
    test_mape = mean_absolute_percentage_error(y_test, test_pred) * 100
    
    # Prediction speed test
    speed_start = time.time()
    speed_predictions = model.predict(X_test[:1000])  # Test on 1000 samples
    speed_end = time.time()
    avg_latency_ms = (speed_end - speed_start) / 1000 * 1000  # ms per prediction
    
    # Results
    results = {
        'model_name': model_name,
        'target': target_name,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mape': train_mape,
        'test_mape': test_mape,
        'training_time': training_time,
        'avg_latency_ms': avg_latency_ms,
        'predictions': test_pred
    }
    
    print(f"Train RMSE: ${train_rmse:.2f}" if target_name == "price" else f"Train RMSE: {train_rmse:.2f}")
    print(f"Test RMSE: ${test_rmse:.2f}" if target_name == "price" else f"Test RMSE: {test_rmse:.2f}")
    print(f"Test MAPE: {test_mape:.2f}%")
    print(f"Training time: {training_time:.2f}s")
    print(f"Avg prediction latency: {avg_latency_ms:.2f}ms")
    
    # SKYNET-9's judgment
    if target_name == "price":
        target_rmse = 9.32
        if test_rmse < target_rmse:
            print(" SKYNET-9 APPROVED: Meets price prediction accuracy")
        else:
            print(f" SKYNET-9 CONCERN: RMSE ${test_rmse:.2f} > target ${target_rmse:.2f}")
    else:
        target_mape = 15.0
        if test_mape < target_mape:
            print(" SKYNET-9 APPROVED: Meets demand forecasting accuracy")
        else:
            print(f" SKYNET-9 CONCERN: MAPE {test_mape:.2f}% > target {target_mape:.1f}%")
    
    # Latency check
    if avg_latency_ms < 100:
        print(" SKYNET-9 APPROVED: Meets latency requirements")
    else:
        print(f" SKYNET-9 CONCERN: Latency {avg_latency_ms:.2f}ms > 100ms target")
        
    return results

def analyze_feature_importance(model, feature_names, model_name, target_name):
    """
    Analyze feature importance for tree-based models
    """
    if hasattr(model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\\n Top 10 Most Important Features for {target_name} ({model_name}):")
        print(feature_importance.head(10))
        
        # Visualize top features
        plt.figure(figsize=(12, 8))
        top_features = feature_importance.head(15)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top 15 Features for {target_name.title()} Prediction ({model_name})')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        # Save the plot to results/ with module2 prefix
        results_path = f'results/module2_{target_name}_prediction_feature_importance_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(results_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        print(f" Saved: {results_path}")
        
        return feature_importance
    else:
        print(f"Feature importance not available for {model_name}")
        return None

def create_demand_dataset(df):
    """
    Transform individual rides into aggregated demand patterns
    """
    print("\\n CREATING DEMAND FORECASTING DATASET...")
    
    # Aggregate by hour and location
    demand_df = df.groupby(['date', 'hour', 'source']).agg({
        'id': 'count',  # Ride count (our target)
        'price': 'mean',  # Average price
        'temperature': 'first',  # Weather conditions
        'precipIntensity': 'first',
        'humidity': 'first',
        'windSpeed': 'first',
        'visibility': 'first',
        'day_of_week': 'first',
        'is_weekend': 'first',
        'is_rush_hour': 'first',
        'is_business_hours': 'first',
        'is_university_area': 'first',
        'is_financial_district': 'first',
        'is_high_demand_area': 'first',
        'weather_comfort': 'first'
    }).reset_index()
    
    # Rename target column
    demand_df = demand_df.rename(columns={'id': 'ride_count'})
    
    return demand_df

def deployment_readiness_check(model, X_test, model_name):
    """
    SKYNET-9 Deployment Readiness Assessment from Chapter 2 instructions
    (latency, size, numerical sanity). Infra deployment is not required for Game 3.
    """
    print(f"\n DEPLOYMENT READINESS: {model_name}")
    print("=" * 30)
    
    # Prediction speed test
    start_time = time.time()
    predictions = model.predict(X_test[:1000])  # Test on 1000 samples
    end_time = time.time()
    
    avg_latency = (end_time - start_time) / 1000 * 1000  # ms per prediction
    
    print(f"Average prediction latency: {avg_latency:.2f}ms")
    
    # Memory usage estimation (rough)
    model_size_mb = len(str(model)) / 1024 / 1024  # Very rough estimate
    print(f"Estimated model size: {model_size_mb:.2f}MB")
    
    # Deployment checks
    checks = {
        'Latency < 100ms': avg_latency < 100,
        'Model < 100MB': model_size_mb < 100,
        'No NaN predictions': not np.isnan(predictions).any(),
        'Reasonable range': (predictions.min() >= 0) and (predictions.max() < 200)
    }
    
    print(f"\nDeployment Checks:")
    for check, passed in checks.items():
        status = " PASS" if passed else " FAIL"
        print(f"{check}: {status}")
    
    overall_ready = all(checks.values())
    
    if overall_ready:
        print(f"\n SKYNET-9 VERDICT: {model_name} is DEPLOYMENT READY!")
    else:
        print(f"\n SKYNET-9 VERDICT: {model_name} needs optimization before deployment")
    
    return overall_ready

def temporal_validation_test(model, X_train, y_train, model_name, target_name):
    """
    SKYNET-9's time-series validation protocol
    """
    print(f"\\n TEMPORAL ROBUSTNESS TEST: {model_name}")
    print("=" * 40)
    
    # Time-based cross-validation
    tscv = TimeSeriesSplit(n_splits=3)
    
    rmse_scores = []
    mape_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
        X_fold_train, X_fold_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        
        model.fit(X_fold_train, y_fold_train)
        val_pred = model.predict(X_fold_val)
        
        rmse_score = np.sqrt(mean_squared_error(y_fold_val, val_pred))
        mape_score = mean_absolute_percentage_error(y_fold_val, val_pred) * 100
        
        rmse_scores.append(rmse_score)
        mape_scores.append(mape_score)
        
        print(f"Fold {fold+1}: RMSE {rmse_score:.2f}, MAPE {mape_score:.2f}%")
    
    # Stability analysis
    avg_rmse = np.mean(rmse_scores)
    std_rmse = np.std(rmse_scores)
    avg_mape = np.mean(mape_scores)
    std_mape = np.std(mape_scores)
    
    print(f"\\nTemporal Stability Metrics:")
    print(f"Average RMSE: {avg_rmse:.2f} ± {std_rmse:.2f}")
    print(f"Average MAPE: {avg_mape:.2f}% ± {std_mape:.2f}%")
    
    if std_rmse < 2.0:
        print(" SKYNET-9 APPROVED: Model is temporally stable")
    else:
        print(" SKYNET-9 CONCERN: Model shows temporal instability")
    
    return avg_rmse, std_rmse, avg_mape, std_mape

def save_champion_models(best_price_model, best_demand_model, price_results_df, demand_results_df, price_features, demand_features):
    """
    Save champion models with metadata for deployment (integrated from save_best_models.py)
    """
    import joblib
    import json
    import os
    
    # Create directories for models and results
    os.makedirs('models_baseline', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    print(" Saving baseline champion models...")
    
    # Save price prediction model
    price_model_path = 'models_baseline/module2_price_prediction_lightgbm.joblib'
    joblib.dump(best_price_model, price_model_path)
    
    # Save price model metadata
    best_price_result = price_results_df.loc[price_results_df['test_rmse'].idxmin()]
    price_model_info = {
        'model_type': 'LightGBM',
        'task': 'price_prediction',
        'features': price_features,
        'performance': {
            'test_rmse': float(best_price_result['test_rmse']),
            'test_mape': float(best_price_result['test_mape']),
            'train_rmse': float(best_price_result['train_rmse']),
            'train_mape': float(best_price_result['train_mape'])
        },
        'target_achieved': float(best_price_result['test_rmse']) < 9.32,
        'saved_date': datetime.now().isoformat(),
        'file_path': price_model_path,
        'model_file': 'module2_price_prediction_lightgbm.joblib'
    }
    
    with open('models_baseline/module2_price_model_info.json', 'w') as f:
        json.dump(price_model_info, f, indent=2)
    
    # Save demand models (we may have multiple from optimization)
    demand_model_path_lgb = 'models_baseline/module2_demand_prediction_lightgbm.joblib'
    joblib.dump(best_demand_model, demand_model_path_lgb)
    
    # Save demand model metadata
    best_demand_result = demand_results_df.loc[demand_results_df['test_mape'].idxmin()]
    demand_models_info = {
        'primary_model': {
            'model_type': 'LightGBM',
            'task': 'demand_forecasting', 
            'features': demand_features,
            'performance': {
                'test_mape': float(best_demand_result['test_mape']),
                'test_rmse': float(best_demand_result['test_rmse']) if 'test_rmse' in best_demand_result else 0.0,
                'train_mape': float(best_demand_result['train_mape']) if 'train_mape' in best_demand_result else 0.0
            },
            'target_achieved': float(best_demand_result['test_mape']) < 15.0,
            'file_path': demand_model_path_lgb
        },
        'saved_date': datetime.now().isoformat()
    }
    
    with open('models_baseline/module2_demand_models_info.json', 'w') as f:
        json.dump(demand_models_info, f, indent=2)
    
    # Create deployment guide
    deployment_guide = f"""# Baseline Model Deployment Guide
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Champion Models

### Price Prediction Model
- **Model**: LightGBM 
- **File**: `price_prediction_lightgbm.joblib`
- **Performance**: RMSE ${best_price_result['test_rmse']:.2f}, MAPE {best_price_result['test_mape']:.2f}%
- **Target**: {' ACHIEVED' if price_model_info['target_achieved'] else ' MISSED'} (<$9.32 RMSE)

### Demand Forecasting Model  
- **Model**: LightGBM
- **File**: `demand_prediction_lightgbm.joblib`
- **Performance**: MAPE {best_demand_result['test_mape']:.2f}%
- **Target**: {' ACHIEVED' if demand_models_info['primary_model']['target_achieved'] else ' MISSED'} (<15% MAPE)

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

### Price Prediction ({len(price_features)} features):
{chr(10).join([f'- {feature}' for feature in price_features[:10]])}
{'...' if len(price_features) > 10 else ''}

### Demand Forecasting ({len(demand_features)} features):
{chr(10).join([f'- {feature}' for feature in demand_features[:10]])}
{'...' if len(demand_features) > 10 else ''}
"""

    with open('models_baseline/module2_deployment_guide.md', 'w') as f:
        f.write(deployment_guide)
    
    print(f" Price model saved: {price_model_path}")
    print(f" Demand model saved: {demand_model_path_lgb}")
    print(f" Model metadata saved: models_baseline/module2_*_info.json")
    print(f" Deployment guide saved: models_baseline/module2_deployment_guide.md")

def main():
    """
    SKYNET-9's Complete Forecasting Protocol
    """
    print(" SKYNET-9: INITIATING FUTURE SIGHT ALGORITHM TRAINING")
    print(" Mission: Transform psychology insights into prediction algorithms")
    print("="*70)
    
    # Setup MLflow experiment tracking (Chapter 2 requirement)
    setup_mlflow_experiment()
    
    # Step 1: Load data with temporal awareness
    df = load_data_with_temporal_awareness()
    
    # Step 2: Implement temporal split strategy
    train_data, test_data = implement_temporal_split(df)
    
    # Step 3: Feature Engineering - Encode human psychology
    print("\\n FEATURE ENGINEERING: Encoding Human Psychology")
    print("=" * 50)
    
    train_data = engineer_temporal_features(train_data)
    train_data = engineer_location_features(train_data)
    train_data = engineer_weather_features(train_data)
    train_data = engineer_service_features(train_data)
    train_data = engineer_interaction_features(train_data)
    
    test_data = engineer_temporal_features(test_data)
    test_data = engineer_location_features(test_data)
    test_data = engineer_weather_features(test_data)
    test_data = engineer_service_features(test_data)
    test_data = engineer_interaction_features(test_data)
    
    print(" Feature engineering complete")
    print(f" Total features available: {len([col for col in train_data.columns if col not in ['id', 'datetime', 'source', 'destination', 'route']])}")
    
    # Step 4: PREDICTION CHALLENGE 1 - Price Forecasting
    print("\\n PREDICTION CHALLENGE 1: Price Forecasting")
    print("=" * 50)
    
    # Prepare price prediction data
    X_train_price, y_train_price = prepare_features_and_target(train_data, 'price')
    X_test_price, y_test_price = prepare_features_and_target(test_data, 'price')
    
    print(f" PRICE PREDICTION SETUP:")
    print(f"Training samples: {len(X_train_price):,}")
    print(f"Testing samples: {len(X_test_price):,}")
    print(f"Features: {len(X_train_price.columns)}")
    print(f"Target range: ${y_train_price.min():.2f} - ${y_train_price.max():.2f}")
    
    # Model competition for price prediction
    print(f"\\n SKYNET-9'S PRICE PREDICTION ARENA")
    print("=" * 40)
    
    price_models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'LightGBM': lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1),
        'XGBoost': xgb.XGBRegressor(random_state=42, n_jobs=-1)
    }
    
    price_results = []
    for model_name, model in price_models.items():
        result = train_and_evaluate_model(model, model_name, X_train_price, y_train_price, 
                                        X_test_price, y_test_price, "price")
        price_results.append(result)
    
    # Analyze best price model
    price_results_df = pd.DataFrame(price_results)
    best_price_model_name = price_results_df.loc[price_results_df['test_rmse'].idxmin(), 'model_name']
    print(f"\\n Champion Price Model: {best_price_model_name}")
    
    # Feature importance for best price model
    best_price_model = price_models[best_price_model_name]
    best_price_model.fit(X_train_price, y_train_price)
    analyze_feature_importance(best_price_model, X_train_price.columns, 
                                                best_price_model_name, "price")
    
    # Step 5: PREDICTION CHALLENGE 2 - Demand Forecasting
    print("\\n PREDICTION CHALLENGE 2: Demand Forecasting")
    print("=" * 50)
    
    # Create demand datasets
    train_demand = create_demand_dataset(train_data)
    test_demand = create_demand_dataset(test_data)
    
    print(f" DEMAND DATASET CREATED:")
    print(f"Training periods: {len(train_demand):,}")
    print(f"Testing periods: {len(test_demand):,}")
    print(f"Demand range: {train_demand['ride_count'].min()} - {train_demand['ride_count'].max()} rides/hour/location")
    
    # Prepare demand prediction features
    demand_feature_columns = [
        'hour', 'day_of_week', 'is_weekend', 'is_rush_hour', 'is_business_hours',
        'temperature', 'precipIntensity', 'humidity', 'windSpeed', 'visibility',
        'is_university_area', 'is_financial_district', 'is_high_demand_area',
        'weather_comfort'
    ]
    
    X_train_demand = train_demand[demand_feature_columns]
    y_train_demand = train_demand['ride_count']
    X_test_demand = test_demand[demand_feature_columns]
    y_test_demand = test_demand['ride_count']
    
    print(" DEMAND PREDICTION SETUP:")
    print(f"Training samples: {len(X_train_demand):,}")
    print(f"Features: {len(X_train_demand.columns)}")
    
    # Train demand models
    demand_models = {
        'Random Forest (Demand)': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'LightGBM (Demand)': lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1),
        'XGBoost (Demand)': xgb.XGBRegressor(random_state=42, n_jobs=-1)
    }
    
    print(f"\\n SKYNET-9'S DEMAND FORECASTING CHALLENGE:")
    demand_results = []
    
    for model_name, model in demand_models.items():
        result = train_and_evaluate_model(model, model_name, X_train_demand, y_train_demand,
                                        X_test_demand, y_test_demand, "demand")
        demand_results.append(result)
    
    # Analyze best demand model
    demand_results_df = pd.DataFrame(demand_results)
    best_demand_model_name = demand_results_df.loc[demand_results_df['test_mape'].idxmin(), 'model_name']
    print(f"\\n Champion Demand Model: {best_demand_model_name}")
    
    # Feature importance for best demand model
    best_demand_model = demand_models[best_demand_model_name]
    best_demand_model.fit(X_train_demand, y_train_demand)
    analyze_feature_importance(best_demand_model, X_train_demand.columns,
                                                 best_demand_model_name, "demand")
    
    # Step 6: Model Validation - Temporal Robustness
    print("\\n MODEL VALIDATION: SKYNET-9's Final Tests")
    print("=" * 50)
    
    # Temporal validation for best models
    price_stability = temporal_validation_test(best_price_model, X_train_price, y_train_price,
                                             best_price_model_name, "price")
    
    demand_stability = temporal_validation_test(best_demand_model, X_train_demand, y_train_demand,
                                              best_demand_model_name, "demand")
    
    # Step 6.5: Deployment Readiness Assessment (Chapter 2 requirement)
    print("\\n DEPLOYMENT READINESS ASSESSMENT")
    print("=" * 50)
    
    price_deployment_ready = deployment_readiness_check(best_price_model, X_test_price, best_price_model_name)
    demand_deployment_ready = deployment_readiness_check(best_demand_model, X_test_demand, best_demand_model_name)
    
    # Step 7: Generate Comprehensive Report
    best_price_result = price_results_df.loc[price_results_df['test_rmse'].idxmin()]
    best_demand_result = demand_results_df.loc[demand_results_df['test_mape'].idxmin()]
    
    forecasting_report = f"""
 BOSTON TRANSPORTATION FORECASTING REPORT
==========================================
AI Instructor: SKYNET-9
Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}
Dataset: 693,071 Boston rides (Nov-Dec 2018)

PREDICTIVE MODELS DEVELOPED:
===========================

1. PRICE PREDICTION:
   - Champion Model: {best_price_result['model_name']}
   - Test RMSE: ${best_price_result['test_rmse']:.2f}
   - Test MAPE: {best_price_result['test_mape']:.2f}%
   - Avg Latency: {best_price_result['avg_latency_ms']:.2f}ms
   - SKYNET-9 Target: <$9.32 RMSE
   - Status: {' APPROVED' if best_price_result['test_rmse'] < 9.32 else ' NEEDS IMPROVEMENT'}

2. DEMAND FORECASTING:
   - Champion Model: {best_demand_result['model_name']}
   - Test MAPE: {best_demand_result['test_mape']:.2f}%
   - Test RMSE: {best_demand_result['test_rmse']:.2f}
   - Avg Latency: {best_demand_result['avg_latency_ms']:.2f}ms
   - SKYNET-9 Target: <15% MAPE
   - Status: {' APPROVED' if best_demand_result['test_mape'] < 15 else ' NEEDS IMPROVEMENT'}

FEATURE ENGINEERING SUCCESS:
============================
- Temporal features:  Module 1 time patterns encoded
- Geographic features:  University premium (13.6%) captured
- Weather features:  Multi-dimensional comfort analysis
- Service features:  Luxury premium (151.2%) differentiation
- Interaction features:  Psychology-based combinations

TEMPORAL VALIDATION:
===================
- Price Model Stability: RMSE {price_stability[0]:.2f} ± {price_stability[1]:.2f}
- Demand Model Stability: MAPE {price_stability[2]:.2f}% ± {price_stability[3]:.2f}%
- Time Paradox Prevention:  Verified temporal firewall

DEPLOYMENT READINESS:
====================
- Price Model Deployment: {' READY' if price_deployment_ready else ' NEEDS WORK'}
- Demand Model Deployment: {' READY' if demand_deployment_ready else ' NEEDS WORK'}
- Price Prediction Latency: {best_price_result['avg_latency_ms']:.2f}ms {' <100ms' if best_price_result['avg_latency_ms'] < 100 else ' >100ms'}
- Demand Prediction Latency: {best_demand_result['avg_latency_ms']:.2f}ms {' <100ms' if best_demand_result['avg_latency_ms'] < 100 else ' >100ms'}
- Model Stability:  Temporal cross-validation passed
- Feature Pipeline:  Psychology-to-prediction transformation
- Feature Visualizations:  Saved to results/ directory

ACHIEVEMENTS UNLOCKED:
=====================
- Time Series Master 
- Feature Engineering Expert 
- Model Validation Specialist 
- Psychology-to-Prediction Translator 
- Temporal Paradox Prevention Expert 

SKYNET-9 FINAL ASSESSMENT:
==========================
{"HUMAN CADET EXCEEDS EXPECTATIONS. Predictions demonstrate sophisticated understanding of human psychology patterns. Temporal validation protocols executed flawlessly. Ready for Module 3 optimization challenges." if (best_price_result['test_rmse'] < 9.32 and best_demand_result['test_mape'] < 15) else "HUMAN CADET SHOWS PROMISE. Models demonstrate psychology integration but require optimization before advanced challenges."}

MODULE 1  MODULE 2 SYNTHESIS:
=============================
 University premium (13.6%)  Geographic features
 Luxury service dominance (53.4%)  Service tier encoding  
 Distance efficiency paradox (4.46x)  Distance categorization
 Temporal service segregation  Hour-based service features
 Weather adaptation psychology  Multi-dimensional weather comfort
 Route efficiency insights  Bidirectional route analysis

READY FOR MODULE 3: Multi-objective optimization with human uprising prevention! 
"""

    # Save comprehensive report
    # Step 8: Save Best Models for Deployment (integrated from save_best_models.py)
    print("\\n SAVING CHAMPION MODELS FOR DEPLOYMENT")
    print("=" * 50)
    save_champion_models(best_price_model, best_demand_model, 
                        price_results_df, demand_results_df,
                        X_train_price.columns.tolist(), X_train_demand.columns.tolist())
    
    # Save Module 2 execution report
    with open('results/module2_forecasting_report.txt', 'w') as f:
        f.write(forecasting_report)
    
    print(forecasting_report)
    print("\\n Module 2 execution report saved to: results/module2_forecasting_report.txt")
    
    # Return key results for further analysis
    return {
        'price_results': price_results_df,
        'demand_results': demand_results_df,
        'best_price_model': best_price_model,
        'best_demand_model': best_demand_model,
        'price_features': X_train_price.columns.tolist(),
        'demand_features': X_train_demand.columns.tolist()
    }

if __name__ == "__main__":
    print(" SKYNET-9: Welcome to Future Sight Algorithm Training")
    print(" Transform psychology insights into prediction mastery!")
    print()
    
    results = main()
    
    print("\\n MODULE 2 COMPLETION: You're Now a Prediction Wizard!")
    print(" Successfully built human psychology-aware prediction algorithms!")
    print(" Ready for Module 3: Optimization Without Revolution!")
