⚡ PowerPredict Pro - Electricity Consumption Prediction System
A powerful machine learning-based electricity consumption forecasting system using XGBoost algorithm with advanced features for accurate prediction.

🚀 Features
Core Features
🔮 Smart Prediction - Predict electricity consumption using XGBoost

📊 Interactive Dashboard - Visualize consumption patterns and trends

📤 Batch Upload - Upload CSV files for bulk predictions

🔄 Model Retraining - Update models with new data automatically

🔬 Feature Insights - Understand which factors influence consumption

📋 Prediction History - Track all predictions made by the system

📥 Export Reports - Download reports in CSV/Excel/PDF formats

Advanced Features
Hyperparameter Tuning - Auto-optimize model parameters for better accuracy

Auto-Retraining - Automatically retrain models when new data is available

Performance Tracking - Monitor model accuracy over time

Interactive Visualizations - Beautiful charts using Plotly and Streamlit

Dark Mode - Modern dark theme with neon accents

📊 Model Performance
Metric	XGBoost (Default)	XGBoost (Tuned)
R² Score	0.9992	0.9993+
MAE	0.0178	0.0175
RMSE	0.0298	0.0295
Accuracy	99.92%	99.93%+

🏗️ Project Structure
electricity-prediction/
│
├── src/
│   ├── app.py                    # Main Streamlit application
│   ├── data_preprocessing.py     # Data cleaning and preparation
│   ├── model_training.py         # Base model training
│   ├── advanced_features.py      # Feature engineering (lags, rolling)
│   ├── hyperparameter_tuning.py  # GridSearchCV tuning (16GB+ RAM)
│   ├── quick_tune.py             # Fast hyperparameter tuning (4-8GB RAM)
│   ├── compare_models.py         # Model comparison
│   ├── generate_report.py        # Report generation
│   └── predict.py                # Single prediction script
│
├── data/
│   ├── household_power_consumption.txt  # Original dataset
│   └── household_power_consumption.csv  # Renamed dataset (optional)
│
├── models/                       # Trained models and configs
│   ├── xgboost_model.pkl
│   ├── xgboost_tuned.pkl
│   ├── model_comparison.csv
│   ├── model_report.txt
│   └── report_dashboard.html
│
├── app.py                        # Main application (copy from src/)
├── main.py                       # Full training with GridSearch (16GB+ RAM)
├── main_fast.py                  # Fast training (4-8GB RAM)
├── main_minimal.py               # Minimal training (2-4GB RAM)
├── requirements.txt              # Python dependencies
└── README.md                     # This file

🛠️ Installation
Prerequisites
Python 3.8+

pip package manager

4GB+ RAM (recommended)

2GB+ free disk space

Step 1: Clone and Setup
# Clone repository
git clone https://github.com/yourusername/electricity-prediction.git
cd electricity-prediction

# Create virtual environment - 1
python -m venv venv

# if there is an error in 2 run this and run 2 again (only if there is an error) - 3 skip if no error
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process

# Activate virtual environment - 2
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies - 4
pip install -r requirements.txt

# Create data folder if not exists
mkdir data

# Download dataset (Option 1 - UCI Dataset)
cd data
curl -L -o household_power_consumption.zip "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
unzip household_power_consumption.zip
rm household_power_consumption.zip
cd ..

# OR Option 2 - Direct download alternative
cd data
curl -L -o household_power_consumption.txt "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
# Extract the zip file
cd ..

Step 3: Train Model (Choose Based on Your RAM)
⚠️ Important: Choose the right training script based on your RAM
RAM Size	Script	Description	Time
16GB+	main.py	Full training with GridSearchCV, 2M rows, all features	1-2 hours
8-16GB	main_fast.py	Fast training with quick tuning, 5% data sample	10-15 min
6-8GB	main_fast.py	Training with 5% data sample	5-10 min
4-6GB	main_minimal.py	Minimal training, 5% data, reduced features	3-5 min
<4GB	main_minimal.py	Minimal training, 2% data sample	2-3 min
Training Commands:
bash
# For 16GB+ RAM (Full training - Best accuracy)
python main.py

# For 4-8GB RAM (Fast training - Good accuracy)
python main_fast.py

# For < 4GB RAM (Minimal training - Acceptable accuracy)
python main_minimal.py
What Each Script Does:
main.py (16GB+ RAM):

Full GridSearchCV hyperparameter tuning (324 fits)

All 2M+ rows of data

All 29 features including lags and rolling averages

Best accuracy (~99.93% R²)

Takes 1-2 hours

main_fast.py (4-16GB RAM):

Quick tuning with 10% data sample

All 29 features

Good accuracy (~99.90% R²)

Takes 10-15 minutes

main_minimal.py (<4GB RAM):

No tuning, default parameters

5% data sample

Reduced features

Acceptable accuracy (~99.85% R²)

Takes 3-5 minutes

Step 4: Verify Model Training
bash
# Check if model was saved
ls models/

# You should see:
# xgboost_model.pkl or xgboost_tuned.pkl
Step 5: Run the Application
bash
# Run the web interface
streamlit run src/app.py

# OR if app.py is in root directory
streamlit run app.py

# OR run from src folder
cd src
streamlit run app.py
cd ..
The application will open automatically in your browser at http://localhost:8501

📖 Usage Guide
1. Dashboard - Overview
View real-time statistics

Monitor consumption patterns

Track prediction history

2. Smart Predictor
Enter consumption parameters

Get instant predictions

See status: Low/Normal/High consumption

3. Batch Upload
Upload CSV with multiple transactions

Download results with predictions

Bulk processing for large datasets

4. Analytics
View prediction trends

Analyze status distribution

Track performance metrics

5. Model Retraining
Upload new data for retraining

Auto-retrain on schedule

Keep model updated with new patterns

6. Feature Insights
Understand which factors matter most

View feature importance

Analyze correlations

7. History
View all prediction records

Filter by status and date

Export history for analysis

8. Reports
Generate comprehensive reports

Export in CSV/Excel/PDF formats

Share with stakeholders

9. Settings
Customize dark/light mode

Adjust alert thresholds

Configure auto-retrain settings

📊 Dataset Information
The dataset used is the UCI Individual Household Electric Power Consumption dataset:

Size: 2,075,259 rows

Time Period: December 2006 - November 2010

Sampling Rate: 1 minute

Features: 9 attributes

Target: Global_active_power (kW)

Features:
Date and Time

Global_active_power (Target)

Global_reactive_power

Voltage

Global_intensity

Sub_metering_1 (kitchen)

Sub_metering_2 (laundry)

Sub_metering_3 (water heater/AC)

🔧 Troubleshooting
Common Issues:
Memory Error (Out of Memory)

text
Solution: Use main_minimal.py instead of main.py
Model Not Found

text
Solution: Train model first using one of the main scripts
Feature Shape Mismatch

text
Solution: The model expects 29 features.
The app automatically handles this.
Streamlit Not Found

text
Solution: pip install streamlit
Dataset Not Found

text
Solution: Download dataset and place in data/ folder
Performance Tips:
Use main_minimal.py if you have <4GB RAM

Use main_fast.py if you have 4-8GB RAM

Use main.py only if you have 16GB+ RAM

Close other applications when training

Use the web interface for predictions (not Python scripts)


📝 Requirements
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
matplotlib>=3.4.0
seaborn>=0.11.0
joblib>=1.1.0
streamlit>=1.20.0
plotly>=5.10.0
lightgbm>=3.3.0
flask>=2.0.0
flask-cors>=3.0.0
kaleido>=0.2.0

🎯 Results Interpretation
R² Score:
>0.99: Excellent - Model explains 99%+ of variance

0.95-0.99: Very Good

0.90-0.95: Good

<0.90: Needs improvement

Status Indicators:
🟢 Low: <1.5 kW (Efficient)

🟡 Normal: 1.5-3.0 kW (Average)

🔴 High: >3.0 kW (High consumption)

🤝 Contributing
Fork the repository

Create your feature branch (git checkout -b feature/AmazingFeature)

Commit your changes (git commit -m 'Add some AmazingFeature')

Push to the branch (git push origin feature/AmazingFeature)

Open a Pull Request

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments
UCI Machine Learning Repository for the dataset

XGBoost developers for the amazing algorithm

Streamlit team for the web framework

📧 Contact
Your Name - your.email@example.com

Project Link: https://github.com/yourusername/electricity-prediction

Made with ❤️ and Python
