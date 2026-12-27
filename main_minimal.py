import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import load_and_clean_data
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib

def main():
    print("="*60)
    print("⚡ MINIMAL PIPELINE - LOW MEMORY")
    print("="*60)
    
    # Load data
    print("\n[1/3] Loading data...")
    df = load_and_clean_data()
    print(f"✓ Data: {df.shape[0]:,} rows, {df.shape[1]} features")
    
    # Use only 5% of data
    print("\n[2/3] Sampling 5% of data for training...")
    df_sample = df.sample(frac=0.05, random_state=42)
    print(f"✓ Using {df_sample.shape[0]:,} rows")
    
    # Prepare features
    X = df_sample.drop('Global_active_power', axis=1)
    y = df_sample['Global_active_power']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train
    print("\n[3/3] Training XGBoost...")
    model = xgb.XGBRegressor(
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        verbosity=0
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nMAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    # Save
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/xgboost_model.pkl')
    print("\n✓ Model saved to models/xgboost_model.pkl")
    
    print("\n✅ COMPLETE! Run: python app.py")

if __name__ == "__main__":
    main()