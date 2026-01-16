# SkyNet Transportation Institute

A comprehensive ML pipeline for Boston rideshare transportation analysis, forecasting, and multi-objective optimization.

## Overview

This project analyzes 693,071 Boston rideshare trips to:
1. **Decode human transportation psychology** - Understanding behavioral patterns
2. **Build predictive models** - Price and demand forecasting
3. **Optimize operations** - Budget allocation, dynamic pricing, and multi-constraint optimization

## Project Structure

```
skynet-transportation-institute/
├── src/                          # Source code modules
│   ├── module1_boston_psychology.py    # Basic transportation psychology analysis
│   ├── module1_deep_dive.py            # Advanced pattern discovery
│   ├── module2_future_sight.py         # Baseline forecasting models
│   ├── module2_demand_optimization.py  # Demand model optimization
│   ├── module2_price_optimization.py   # Price model optimization
│   ├── module3_prediction_service.py   # High-performance prediction API
│   ├── module3_optimization_engine.py  # Multi-objective optimizer
│   └── module3_boston_simulator.py     # 30-day simulation framework
├── models/                       # Optimized model artifacts
├── models_baseline/              # Baseline model artifacts
├── results/                      # Analysis reports and visualizations
├── rideshare_kaggle.csv          # Boston rideshare dataset
└── requirements.txt              # Python dependencies
```

## Module 1: Transportation Psychology Analysis

Analyzes human behavior patterns in Boston transportation decisions.

#### `module1_boston_psychology.py`
Basic transportation psychology analysis - initial exploration of temporal patterns, weather psychology, and geographic behavior.

**Features:**
- Temporal demand patterns (hourly and daily)
- Weather impact analysis (temperature, precipitation)
- Geographic behavior (neighborhood preferences, university premium)
- Service type segmentation
- Distance efficiency analysis

#### `module1_deep_dive.py`
Advanced pattern discovery - deep dive analysis uncovering hidden psychological insights.

**Features:**
- Advanced temporal psychology (hour x day heatmaps, weekend patterns)
- Comprehensive weather psychology (humidity, wind, visibility, comfort index)
- Route and geographic psychology (bidirectional route analysis, efficiency paradoxes)
- Surge pricing psychology (tolerance patterns, hotspot analysis)
- Anomaly detection (price, distance, temporal, service anomalies)

### Key Discoveries

| Insight | Finding |
|---------|---------|
| University Premium | 13.6% higher prices in university areas |
| Luxury Service Share | 53.4% of rides are luxury tier |
| Distance Efficiency Paradox | Short rides cost 4.46x more per mile |
| Rush Hour Intensity | 1.25x average demand during peak hours |

## Module 2: Predictive Modeling

Builds ML models for price prediction and demand forecasting.

#### `module2_future_sight.py`
Baseline forecasting models - trains initial price and demand prediction models using Module 1 insights.

**Features:**
- Temporal feature engineering (hour, day, weekend, rush hours)
- Geographic feature encoding (university areas, financial district)
- Weather feature engineering (comfort index, extreme weather)
- Service feature encoding (luxury tier, distance categories)
- Interaction features (university-luxury, weekend-night)
- Model comparison (Linear Regression, Random Forest, LightGBM, XGBoost)
- Temporal validation with TimeSeriesSplit
- Feature importance analysis

#### `module2_demand_optimization.py`
Demand forecasting optimization - improves demand model to achieve <15% MAPE target.

**Features:**
- Enhanced feature engineering (lag features, moving averages, cyclical encoding)
- Hyperparameter optimization with RandomizedSearchCV
- Time series cross-validation
- Ensemble model creation (averaging predictions)
- Demand pattern analysis and visualization

#### `module2_price_optimization.py`
Price prediction optimization - enhances price model beyond baseline performance.

**Features:**
- Advanced price-specific features (cyclical time encoding, distance transformations)
- Geographic interaction features
- Weather comfort indices
- Hyperparameter tuning with RandomizedSearchCV
- Multiple algorithm comparison and ensemble methods
- Feature importance visualization

### Model Performance

| Model | Metric | Baseline | Optimized | Target |
|-------|--------|----------|-----------|--------|
| Price Prediction | RMSE | $4.45 | **$2.14** | <$9.32 ✓ |
| Demand Forecasting | MAPE | 24.61% | **2.52%** | <15% ✓ |

### Feature Engineering

- **Temporal**: Cyclical encoding (sin/cos), rush hour indicators, business hours
- **Geographic**: University area, financial district, high-demand zones
- **Weather**: Temperature comfort index, precipitation, visibility
- **Service**: Luxury tier, distance categories, surge levels
- **Interactions**: Location-time, weather-location combinations
- **Lag Features**: 1-3 hour lags, 3-6 hour moving averages

### Top Predictive Features

**Price Model:**
1. Distance (importance: 3483)
2. Distance × Surge (importance: 2390)
3. Surge Multiplier (importance: 886)

**Demand Model:**
1. Ride Count MA3 (importance: 1565)
2. Ride Count Lag1 (importance: 1361)
3. Ride Count Lag2 (importance: 1270)

## Module 3: Optimization & Simulation

Multi-objective optimization engine and 30-day simulation framework.

#### `module3_prediction_service.py`
High-performance prediction service - Flask API for serving optimized models with batch prediction capabilities.

**Features:**
- Loads optimized price and demand models
- Batch prediction support (1-10,000 samples)
- Performance benchmarking
- Memory usage monitoring
- RESTful API endpoints

**Run:**
```bash
python src/module3_prediction_service.py        # Test service locally
python src/module3_prediction_service.py --serve  # Start Flask API server
```

**API Endpoints:**
- `GET /health` - Health check
- `GET /stats` - Service statistics
- `POST /predict/price` - Price prediction
- `POST /predict/demand` - Demand prediction
- `POST /predict/batch` - Batch predictions
- `POST /benchmark` - Performance benchmark

**Performance:**
- 100-sample batch: <50ms latency
- 1000-sample batch: <500ms latency
- Memory usage: <2GB

#### `module3_optimization_engine.py`
Multi-objective optimization engine - solves three optimization challenges simultaneously.

**Features:**
- Challenge A: Budget allocation ($50K/day across 15 neighborhoods)
- Challenge B: Dynamic pricing (0.8x-2.5x multipliers, avg <1.3x)
- Challenge C: Multi-constraint optimization (satisfaction >7/10, wait <8min, profit +15%)
- Uses scipy.optimize for constraint optimization
- Integrates Module 1 psychology insights
- Vectorized operations for fast execution

#### `module3_boston_simulator.py`
30-day simulation framework - validates optimization algorithms against realistic scenarios.

**Features:**
- 30-day Boston transportation simulation
- Real-world scenario testing (weather, events, demand spikes)
- Baseline vs optimized strategy comparison
- Multi-objective performance measurement
- Business impact analysis

### Optimization Challenges

#### Challenge A: Budget Allocation
- **Budget**: $50,000/day across 15 Boston neighborhoods
- **Constraints**: Max 30% per neighborhood, min $500 each
- **Result**: 23.8% ROI improvement

#### Challenge B: Dynamic Pricing
- **Multiplier Range**: 0.8x - 2.5x
- **Average Constraint**: <1.3x
- **Result**: 12.1% revenue improvement, avg multiplier 1.10x

#### Challenge C: Multi-Constraint Optimization
| Metric | Target | Achieved |
|--------|--------|----------|
| Driver Satisfaction | >7.0/10 | 7.1/10 ✓ |
| Wait Time | <8 min | 5.9 min ✓ |
| Profit Improvement | >15% | 26.7% ✓ |

### 30-Day Simulation Results

| Metric | Baseline | Optimized | Improvement |
|--------|----------|-----------|-------------|
| Total Rides | 455,077 | 511,531 | +12.4% |
| Revenue | $7.53M | $9.99M | +32.7% |
| Profit | $1.99M | $2.11M | +6.0% |
| Driver Satisfaction | 6.4/10 | 10.0/10 | +3.6 pts |
| Wait Time | 5.6 min | 5.0 min | -10.7% |

## Dataset

The project uses the Boston rideshare dataset (`rideshare_kaggle.csv`):
- **Records**: 693,071 rides
- **Period**: November - December 2018
- **Features**: 57 columns including datetime, location, weather, price, distance

