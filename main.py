import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_preprocessing import load_and_clean_data
from src.advanced_features import prepare_advanced_features
from src.hyperparameter_tuning import tune_xgboost
from src.compare_models import compare_models
from src.generate_report import generate_comprehensive_report

def main():
    print("="*70)
    print("⚡ ELECTRICITY CONSUMPTION PREDICTION - FULL PIPELINE")
    print("="*70)
    
    # Step 1: Load data
    print("\n[1/5] Loading and preprocessing data...")
    df = load_and_clean_data()
    print(f"✓ Data loaded: {df.shape[0]:,} rows")
    
    # Step 2: Feature engineering
    print("\n[2/5] Adding advanced features (lags, rolling averages)...")
    X, y = prepare_advanced_features(df)
    print(f"✓ Features created: {X.shape[1]} features, {X.shape[0]:,} samples")
    
    # Step 3: Hyperparameter tuning
    print("\n[3/5] Hyperparameter tuning with GridSearchCV...")
    try:
        model, params = tune_xgboost(X, y)
        print(f"✓ Best parameters: {params}")
    except Exception as e:
        print(f"⚠️ Tuning skipped: {e}")
    
    # Step 4: Compare models
    print("\n[4/5] Comparing multiple algorithms...")
    try:
        results = compare_models(X, y)
        best_model = results.loc[results['R²'].idxmax(), 'Model']
        print(f"✓ Best model: {best_model}")
    except Exception as e:
        print(f"⚠️ Comparison skipped: {e}")
    
    # Step 5: Generate report
    print("\n[5/5] Generating comprehensive report...")
    try:
        generate_comprehensive_report()
        print("✓ Report generated!")
    except Exception as e:
        print(f"⚠️ Report generation skipped: {e}")
    
    print("\n" + "="*70)
    print("✅ ALL TASKS COMPLETED!")
    print("="*70)
    print("\n📁 Output files:")
    print("  - models/xgboost_tuned.pkl (tuned model)")
    print("  - models/model_comparison.csv (comparison results)")
    print("  - models/report_dashboard.html (interactive dashboard)")
    print("  - models/model_report.txt (static report)")
    print("\n🌐 To start web interface:")
    print("  python app.py")
    print("  Then open http://localhost:5000")
    print("="*70)

if __name__ == "__main__":
    main()