# RiskCore™ Credit Decisioning Platform

## Repository Description

An intelligent credit risk assessment system powered by XGBoost machine learning. RiskCore provides real-time credit decisioning with AI-driven risk scoring, tier classification, and decision support. The platform ingests credit card client data, trains predictive models, and delivers a professional Streamlit dashboard for credit risk evaluation.

## Overview

RiskCore is a production-grade credit decisioning platform that:
- **Predicts credit default risk** using a trained XGBoost classifier
- **Classifies applicants** into risk tiers (Low/Mid/High Risk)
- **Provides decision support** with approve/review/reject recommendations
- **Visualizes data insights** with interactive charts and analytics
- **Scales efficiently** with preprocessing pipelines and model serialization

## Features

✅ **AI-Powered Risk Scoring** - XGBoost model trained on historical credit card default data  
✅ **Multi-Tier Classification** - Automatic risk tier assignment (Tier A/B/C)  
✅ **Real-Time Predictions** - Instant risk assessment and decision recommendations  
✅ **Interactive Dashboard** - Professional Streamlit UI with tabs and metrics  
✅ **Data Preprocessing** - Automated feature scaling and normalization  
✅ **Test Data Generation** - Sample datasets for testing and validation  

## Project Structure

```
Data_Analytics_Dashboard/
├── app.py                      # Main Streamlit dashboard application
├── single_app.py               # Alternative single-page app version
├── train_model.py              # XGBoost model training pipeline
├── create_test_data.py         # Test data generation utility
├── requirements.txt            # Python dependencies
├── models/                     # Trained ML models directory
│   ├── xgboost_model.pkl       # Trained XGBoost classifier
│   ├── scaler.pkl              # Feature scaler (StandardScaler)
│   └── features.pkl            # Feature names list
└── data/                       # Data directory
    ├── raw/                    # Raw input data
    └── samples/                # Sample/test datasets
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/Jagadeeshwaran-J/Credit-Decisioning-Platform.git
   cd Credit-Decisioning-Platform
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Option 1: Run the Main Dashboard
```bash
streamlit run app.py
```
This launches the interactive RiskCore dashboard at `http://localhost:8501`

### Option 2: Run the Single-Page App
```bash
streamlit run single_app.py
```

### Training the Model
To retrain the XGBoost model on fresh data:
```bash
python train_model.py
```
This will:
- Download UCI credit card default dataset
- Preprocess features
- Train XGBoost classifier
- Save model artifacts to `/models`

### Generate Test Data
```bash
python create_test_data.py
```
Creates sample datasets for testing and validation in `/data/samples`

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | Latest | Web dashboard framework |
| pandas | Latest | Data manipulation & analysis |
| numpy | Latest | Numerical computing |
| xgboost | Latest | ML classification model |
| scikit-learn | Latest | ML preprocessing & metrics |
| matplotlib | Latest | Data visualization |
| seaborn | Latest | Statistical visualizations |
| openpyxl | Latest | Excel file handling |

## How It Works

1. **Data Ingestion** - Loads credit card client datasets
2. **Preprocessing** - Standardizes features using StandardScaler
3. **Model Inference** - XGBoost predicts default probability (0-1)
4. **Risk Scoring** - Converts probability to 0-100 risk score
5. **Tier Assignment** - Classifies into Tier A (Low), B (Mid), or C (High)
6. **Decision Output** - Recommends APPROVE/REVIEW/REJECT actions

### Risk Tier Thresholds
- **Tier A (Low Risk)**: Score ≥ 80 → ✅ APPROVE
- **Tier B (Mid Risk)**: Score 50-79 → ⚠️ REVIEW  
- **Tier C (High Risk)**: Score < 50 → ❌ REJECT

## Dashboard Features

The Streamlit dashboard includes:
- **Metrics Display** - Real-time risk scores and classifications
- **Tabbed Navigation** - Organized interface sections
- **Professional Styling** - Custom CSS for banking-grade UI
- **Interactive Controls** - Input forms and parameter adjustment
- **Visualization** - Charts and performance metrics

## Performance Metrics

Model trained on UCI Credit Card Default Dataset:
- **Training Samples**: 20,000+ credit records
- **Features**: 23 credit-related attributes
- **Algorithm**: XGBoost (Gradient Boosting)
- **Evaluation**: Classification metrics with ROC-AUC scoring

## System Requirements

- **RAM**: Minimum 2GB (4GB+ recommended)
- **Storage**: 500MB for models and data
- **OS**: Windows, macOS, or Linux

## Troubleshooting

**Error: "Model files missing"**
- Run `python train_model.py` to generate model artifacts

**Port 8501 already in use**
- Run `streamlit run app.py --server.port 8502`

**Slow predictions**
- Ensure you're using Python 3.8+
- Consider increasing available RAM

## Future Enhancements

- [ ] Multi-model ensemble (XGBoost + LightGBM)
- [ ] Real-time model monitoring & drift detection
- [ ] API endpoint for microservices integration
- [ ] Database connectivity for production deployment
- [ ] Model explainability (SHAP values)
- [ ] A/B testing framework

## License

This project is licensed under the MIT License.

## Authors

Created for credit risk assessment and decision support systems.

## Contact & Support

For issues or questions, please open a GitHub issue or contact the development team.

---

**Version**: 1.0.0 | **Last Updated**: January 2026
