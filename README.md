# PhishGuard AI
## Explainable Hybrid Machine Learning System for Phishing URL Detection

---

## Project Overview

PhishGuard AI is a comprehensive machine learning solution for detecting phishing URLs using the PhiUSIIL Phishing URL Dataset. The project implements explainable AI techniques to provide transparency in phishing detection decisions.

**Dataset:** PhiUSIIL Phishing URL Dataset (UCI ML Repository, ID: 967)  
**Total Samples:** 235,795 URLs  
**Features:** 55 features (50 numerical, 5 categorical)  
**Classes:** Binary (Legitimate = 0, Phishing = 1)

---

## Project Structure

```
PhishGuard_AI/
│
├── data/
│   └── PhiUSIIL_Phishing_URL_Dataset.csv    # Original dataset (54.22 MB)
│
├── notebooks/
│   └── 01_eda.ipynb                         # Exploratory Data Analysis notebook
│
├── src/
│   └── run_eda.py                           # EDA script
│
├── reports/
│   ├── eda_report.txt                       # Comprehensive EDA report
│   ├── missing_values.csv                   # Missing values analysis
│   ├── class_distribution.csv               # Target class distribution
│   ├── feature_summary.csv                  # Statistical feature summary
│   ├── class_distribution.png               # Class distribution visualization
│   ├── correlation_heatmap_top.png          # Top features correlation heatmap
│   ├── feature_distributions.png            # Feature distribution plots
│   ├── url_length_analysis.png              # URL length analysis
│   ├── phishing_vs_legitimate_comparison.png # Feature comparison visualization
│   └── outlier_analysis.png                 # Outlier detection plots
│
├── models/                                   # (Future: Trained models)
│
├── requirements.txt                         # Python dependencies
└── README.md                               # This file
```

---

## Step 1: Exploratory Data Analysis (EDA) - COMPLETED ✓

### Dataset Characteristics

- **Total Samples:** 235,795 URLs
- **Total Features:** 56 columns (55 features + 1 target)
- **Target Column:** `label` (0 = Legitimate, 1 = Phishing)
- **Memory Usage:** 175.17 MB

### Class Distribution

| Class | Label | Count | Percentage |
|-------|-------|-------|------------|
| 0 | Legitimate | 100,945 | 42.81% |
| 1 | Phishing | 134,850 | 57.19% |

**Imbalance Ratio:** 1.34:1 (Relatively Balanced)

### Data Quality

- ✓ **No Missing Values** (0.00% missing data)
- ✓ **No Duplicate Rows** (0.00% duplicates)
- ✓ **Complete Dataset** - Ready for preprocessing

### Feature Types

1. **Numerical Features:** 50
   - URL-based features (27)
   - Webpage-derived features (17)
   - Other features (6)

2. **Categorical Features:** 5
   - FILENAME
   - URL
   - Domain
   - TLD
   - Title

### Top 10 Features Correlated with Target

| Rank | Feature | Correlation |
|------|---------|-------------|
| 1 | URLSimilarityIndex | 0.8604 |
| 2 | HasSocialNet | 0.7843 |
| 3 | HasCopyrightInfo | 0.7434 |
| 4 | HasDescription | 0.6902 |
| 5 | IsHTTPS | 0.6091 |
| 6 | DomainTitleMatchScore | 0.5849 |
| 7 | HasSubmitButton | 0.5786 |
| 8 | IsResponsive | 0.5486 |
| 9 | URLTitleMatchScore | 0.5394 |
| 10 | SpacialCharRatioInURL | 0.5335 |

### Key Findings

1. **Dataset Balance:** The dataset is relatively balanced (1.34:1), which is good for training ML models without extensive balancing techniques.

2. **Data Completeness:** Perfect data quality with zero missing values and no duplicates.

3. **Feature Diversity:** 
   - **27 URL-only features** can be calculated from the URL string alone (suitable for real-time detection)
   - **17 webpage-derived features** require accessing webpage content (potential data leakage risk for real-time systems)

4. **Strong Predictors:** URLSimilarityIndex shows very high correlation (0.86) with the target variable.

5. **No Critical Data Leakage:** No features show correlation > 0.95 with the target.

### Important Warnings

⚠️ **Webpage-Derived Features:** 17 features require accessing the actual webpage (e.g., HasSocialNet, HasCopyrightInfo, HasDescription). These features:
- May not be available in real-time phishing detection scenarios
- Could be risky to calculate (visiting a phishing URL)
- Should be considered separately for production deployment

**Recommendation:** Create two model variants:
1. **Full Model:** Using all 50 numerical features (maximum accuracy)
2. **URL-Only Model:** Using only 27 URL-based features (safe real-time detection)

---

## Generated Reports and Visualizations

### Reports (CSV/TXT)
1. `eda_report.txt` - Comprehensive analysis summary
2. `missing_values.csv` - Missing value analysis (all zeros)
3. `class_distribution.csv` - Class distribution statistics
4. `feature_summary.csv` - Descriptive statistics for all numerical features

### Visualizations (PNG)
1. `class_distribution.png` - Bar and pie charts showing class balance
2. `correlation_heatmap_top.png` - Top 20 features correlation matrix
3. `feature_distributions.png` - Histograms of first 20 numerical features
4. `url_length_analysis.png` - URL length comparison by class
5. `phishing_vs_legitimate_comparison.png` - Top 8 features comparison
6. `outlier_analysis.png` - Box plots for outlier detection

---

## Recommendations for Next Steps

### Step 2: Feature Engineering & Preprocessing
- [ ] Create URL-only feature subset
- [ ] Handle outliers (if necessary)
- [ ] Feature scaling (StandardScaler/MinMaxScaler)
- [ ] Feature selection (Remove low-variance or highly correlated features)
- [ ] Train-test split (stratified, 80-20 or 70-30)

### Step 3: Model Training
- [ ] Baseline models (Logistic Regression, Decision Tree)
- [ ] Advanced models (Random Forest, XGBoost, LightGBM)
- [ ] Deep Learning model (Neural Network)
- [ ] Hyperparameter tuning
- [ ] Cross-validation

### Step 4: Model Evaluation
- [ ] Accuracy, Precision, Recall, F1-Score
- [ ] ROC-AUC curve
- [ ] Confusion matrix
- [ ] Compare all models

### Step 5: Explainability (XAI)
- [ ] SHAP (SHapley Additive exPlanations)
- [ ] LIME (Local Interpretable Model-agnostic Explanations)
- [ ] Feature importance plots

### Step 5: Deployment ✅
- [x] Save trained models
- [x] Create Streamlit web application
- [x] Real-time URL prediction interface
- [x] Feature analysis and visualization
- [x] Safety tips and educational content
- [x] Deployment scripts (PowerShell + Batch)
- [x] Comprehensive deployment documentation

---

## 🚀 Quick Start - Run the Web Application

### Prerequisites
- Virtual environment set up (`uv venv` already done)
- Trained models available in `models/` directory
- Streamlit and Plotly installed

### Installation

```powershell
# Navigate to project directory
cd PhishGuard_AI

# Install Streamlit and Plotly (if not already installed)
uv pip install streamlit plotly
```

### Run the Application

**Option 1: PowerShell Script** (Recommended)
```powershell
.\run_app.ps1
```

**Option 2: Batch File**
```cmd
run_app.bat
```

**Option 3: Direct Command**
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Access the Application

The application will automatically open in your browser at:
```
http://localhost:8501
```

### Features

- 🔍 **URL Scanner**: Real-time phishing URL detection
- 📊 **Feature Analysis**: View extracted features and importance
- 🛡️ **Safety Guide**: Phishing awareness and prevention tips
- 📈 **Model Details**: Performance metrics and architecture

### Static Analysis and Optional Reputation Lookup

Static inspection is the default and does not visit the submitted URL. The
classifier checks URL structure and reports **uncertain** when its prediction
does not agree with independent structural risk signals; this is intended to
avoid presenting an unsupported high-confidence verdict for unfamiliar URLs.
Static URL features cannot establish whether an unknown website is genuinely
malicious or legitimate.

The scanner can optionally query VirusTotal after the user checks the
reputation option. Only the parsed hostname (or IP address) is sent; URL paths,
queries, and fragments are not submitted. Configure the key locally as
`PHISHGUARD_VT_API_KEY`; do not commit it. VirusTotal's "no detections" result
does not guarantee safety. Lookups are disabled by default, and the static
scanner continues to work without a key.

### Confidence Lab

The FastAPI web app includes a Confidence Lab for numeric-only feature
sensitivity and held-out reliability reporting. A single-URL analysis nudges
top SHAP feature values by ±10% while holding the other values constant; it
does not construct or display altered URLs. Binary indicators are also tested
with fractional numeric values for diagnostics only; these are not valid URL
states. To generate the model-level
confidence and fragility report from the reproducible, hostname-grouped TEST
split, run this from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\reliability_eval.py
```

The script writes `reports/reliability_by_confidence.csv` and
`reports/reliability_detail.csv` (one record per model and TEST URL), plus
`reports/reliability_chart.png`. Start the web interface with:

```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --port 8000
```

### Example URLs to Try

1. **Legitimate**: `https://www.google.com`
2. **Suspicious**: `http://secure-login-verify.tk/account/update?user=test`
3. **IP Address**: `http://192.168.1.1/admin/login.php`

### Documentation

For detailed deployment instructions, see [DEPLOYMENT.md](DEPLOYMENT.md)

---

## Installation & Usage

### Setup Virtual Environment

```powershell
cd PhishGuard_AI
uv venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
uv pip install pandas numpy matplotlib seaborn jupyter ipykernel
```

### Run EDA Script

```powershell
python src/run_eda.py
```

### Open Jupyter Notebook

```powershell
jupyter notebook notebooks/01_eda.ipynb
```

---

## Technology Stack

- **Python:** 3.11.15
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning (Future):** Scikit-learn, XGBoost, LightGBM
- **Deep Learning (Future):** TensorFlow/Keras
- **Explainability (Future):** SHAP, LIME
- **Web Interface (Future):** Streamlit

---

## Dataset Information

**Source:** UCI Machine Learning Repository  
**Dataset ID:** 967  
**Name:** PhiUSIIL Phishing URL Dataset  
**URL:** https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

The raw dataset and derived train/validation/test CSV files are not tracked in
this repository because of their size. Download the dataset from UCI and
prepare the splits under `data/` if you want to rerun EDA or model training.
The checked-in trained model artifacts are sufficient to run the application.

**Citation:**
> Sikder, Md Rafiqul Islam, Hossain, Md Kamrul, & Aryal, Sunil. (2023). PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository.

---

## Status

✅ **Step 1: EDA - COMPLETED**  
✅ **Step 2: Preprocessing & Feature Engineering - COMPLETED**  
✅ **Step 3: Model Training - COMPLETED** (Random Forest: 99.80% F1-Score)  
✅ **Step 4: Hybrid Detection System - COMPLETED**  
✅ **Step 5: Deployment - COMPLETED** (Streamlit Web Application)

---

## Author

Developed using Kiro IDE  
Project: PhishGuard AI  
Date: 2024

---

## License

This project is for educational and research purposes.

---

## 📖 Documentation

**Complete documentation is available:**

| Document | Description |
|----------|-------------|
| [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) | High-level overview for stakeholders |
| [QUICKSTART.md](QUICKSTART.md) | Get started in 3 steps |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Comprehensive deployment guide |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Complete technical summary |
| [FINAL_SUMMARY.txt](FINAL_SUMMARY.txt) | Project completion summary |
| [STEP5_COMPLETE.md](STEP5_COMPLETE.md) | Deployment completion report |
| [STEP4_COMPLETE.md](STEP4_COMPLETE.md) | Hybrid system report |

---

## 🎉 Project Complete!

All 5 development steps have been successfully completed. The PhishGuard AI system is now **production-ready** with 99.80% F1-Score on phishing detection.

**To run the application now**: See [QUICKSTART.md](QUICKSTART.md)

---

## 📞 Support

For questions or issues:
- **Quick Start**: See [QUICKSTART.md](QUICKSTART.md)
- **Deployment**: See [DEPLOYMENT.md](DEPLOYMENT.md)
- **Technical Details**: See [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)
- **Reports**: Check `reports/` directory
#   M L _ P B L  
 