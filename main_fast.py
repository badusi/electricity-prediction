import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import load_and_clean_data
from src.advanced_features import prepare_advanced_features
from src.model_training import train_xgboost
from src.compare_models import compare_models
from src.generate_report import generate_comprehensive_report

def main():
    print("="*70)
    print("⚡ ELECTRICITY CONSUMPTION PREDICTION - FAST PIPELINE")
    print("="*70)
    
    print("\n[1/4] Loading and preprocessing data...")
    df = load_and_clean_data()
    print(f"✓ Data loaded: {df.shape[0]:,} rows")
    
    print("\n[2/4] Adding advanced features...")
    X, y = prepare_advanced_features(df)
    print(f"✓ Features created: {X.shape[1]} features")
    
    print("\n[3/4] Training model (no tuning)...")
    try:
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model, y_pred = train_xgboost(X_train, y_train, X_test, y_test)
        print("✓ Model trained!")
    except Exception as e:
        print(f"⚠️ Training error: {e}")
    
    print("\n[4/4] Generating report...")
    try:
        generate_comprehensive_report()
        print("✓ Report generated!")
    except Exception as e:
        print(f"⚠️ Report error: {e}")
    
    print("\n✅ FAST PIPELINE COMPLETED!")
    print("\n📁 Output files saved in models/ folder")
    print("\n🌐 To start web interface:")
    print("  python app.py")

if __name__ == "__main__":
    main()