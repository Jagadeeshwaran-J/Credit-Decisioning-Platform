import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import pickle
import os

# Create folders
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

def train_pipeline():
    # 1. Load Data from UCI
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
    print("Downloading data...")
    df = pd.read_excel(url, header=1) # The first row is JUST metadata

    # 2. Preprocessing
    # Rename 'default payment next month' to 'target'
    df.rename(columns={'default payment next month': 'target'}, inplace=True)
    
    # Drop ID, use target as label, rest 23 are features. 
    X = df.drop(['ID', 'target'], axis=1)
    y = df['target']

    # 3. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 4. Feature Scaling (Essential for production consistency)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train XGBoost
    print("Training XGBoost Model...")
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    model.fit(X_train_scaled, y_train)

    # 6. Evaluate
    preds = model.predict(X_test_scaled) # Predicts class labels (0 or 1) for the test data
    
    # predict_proba - probability of default, roc_auc_score - measures how well the model separates 0 vs 1
    auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1]) 
    print(f"Model AUC: {auc:.4f}") # AUC score rounded to 4 decimals
    print(classification_report(y_test, preds)) # Shows precision, recall, F1-score

    # 7. Save Model and Scaler
    with open('models/xgboost_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Save feature names for reference in Streamlit
    with open('models/features.pkl', 'wb') as f:
        pickle.dump(list(X.columns), f)

    print("Pipeline Complete. Model saved to models/")

if __name__ == "__main__":
    train_pipeline()