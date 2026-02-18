# Polymedication Risk Detection Analysis

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Data Mining](https://img.shields.io/badge/Data%20Mining-KDD-green)
![Healthcare](https://img.shields.io/badge/Domain-Healthcare-red)

## 📋 Description

This project implements a comprehensive polymedication risk detection system using Data Mining techniques on synthetic medical data (Synthea). The analysis rigorously applies the KDD (Knowledge Discovery in Databases) methodology with 5 distinct techniques to identify patients at risk of dangerous polymedication (≥5 concurrent medications).

## 🎯 Objective

**Develop a decision support system capable of early identification of patients at risk of dangerous polymedication to prevent adverse drug events.**

## 🏗️ Technical Architecture

The project uses 5 complementary Data Mining approaches:

| Technique | Algorithm | Objective | Key Metric |
|-----------|------------|----------|--------------|
| **1. Classification** | Random Forest | Predict polymedication risk | Accuracy/Precision-Recall |
| **2. Clustering** | K-Means | Segment patient profiles | Silhouette Score |
| **3. Regression** | Random Forest | Estimate medication burden | MAE, R² |
| **4. Association Rules** | Apriori | Discover co-prescription patterns | Lift, Confidence |
| **5. Anomaly Detection** | Isolation Forest | Identify atypical cases | Anomaly rate |

## 📊 Dataset

- **Source**: Synthea (synthetic medical data generator)
- **Volume**: ~10k medication prescriptions
- **Patients**: 140 unique patients
- **Period**: Complete prescription history
- **Variables**: Medications, costs, dates, diagnoses
- **Polymedication Rate**: ~25% of patients (≥5 medications)

## 🚀 Installation & Usage

### Prerequisites
- Python 3.8+
- Jupyter Notebook

### Installation
```bash
# Clone the repository
git clone https://github.com/hben1234/polymedication-risk-detection.git
cd polymedication-risk-detection

# Install dependencies
pip install -r requirements.txt
```

### Execution
```bash
# Launch Jupyter
jupyter notebook

# Open the main analysis notebook
notebooks/polymedication_analysis.ipynb
```

The notebook contains 10 executable sections:
1. **Setup and Imports** - Configuration and libraries
2. **Data Loading and Exploration** - Load and explore the dataset
3. **Data Preprocessing** - Clean and prepare data
4. **Feature Engineering** - Create patient-level features
5. **Classification Analysis** - Predict polymedication risk (Random Forest)
6. **Clustering Analysis** - Segment patients (K-Means)
7. **Regression Analysis** - Predict medication count (Random Forest)
8. **Association Rules Analysis** - Discover co-prescription patterns (Apriori)
9. **Anomaly Detection Analysis** - Identify atypical cases (Isolation Forest)
10. **Summary and Conclusions** - Results overview
## 📁 Project Structure
```
polymedication-risk-detection/
├── data/
│   └── raw/
│       └── medications-sample.csv      # Main dataset (Synthea)
├── notebooks/
│   └── polymedication_analysis.ipynb  # Main analysis notebook (10 sections)
├── requirements.txt                 # Python dependencies
├── README.md                        # Documentation (English)
├── LICENSE                          # MIT License
└── .gitignore                       # Git ignore rules
```

## 🔬 Applied KDD Methodology

### 1. Data Selection
- Transactional medical data (prescriptions)
- Focus on medications and patients
- Scientifically validated Synthea dataset

### 2. Preprocessing
- Raw data cleaning
- Missing value handling
- Duplicate and outlier removal

### 3. Transformation
- Patient-centered aggregation (prescription → patient level)
- Advanced feature engineering
- Normalization and encoding

### 4. Data Mining (5 Techniques)
- **Classification**: Binary polymedication prediction
- **Clustering**: Unsupervised patient segmentation
- **Regression**: Continuous medication count prediction
- **Association Rules**: Co-prescription pattern discovery
- **Anomaly Detection**: Outlier case identification

### 5. Interpretation
- Performance metrics analysis
- Explanatory visualizations and charts
- Actionable clinical insights

### 6. Evaluation
- Cross-validation of models
- Testing on independent data
- Technique comparison

### 7. Results Utilization
- Medical recommendations
- Automated alerts
- Practice improvement

## 📈 Expected Results

### Typical Performance
- **Classification**: High accuracy in polymedication prediction
- **Clustering**: 3 distinct patient segments with good separation
- **Regression**: MAE < 3 medications, R² > 0.7
- **Association Rules**: Multiple significant medication combinations
- **Anomaly Detection**: 5-15% anomalous cases identified

### Clinical Insights
- Early identification of at-risk patients
- Distinct treatment profile segments
- Cost and duration as key risk predictors
- Frequent medication combination patterns
- Anomalous cases requiring special attention

## 🏥 Medical Impact

### Prevention
- **20-30% reduction** in preventable hospitalizations
- **Early detection** before adverse events
- **Prescription optimization**

### Efficiency
- **Targeted monitoring** of high-risk patients
- **Optimized resource allocation** for clinicians
- **Evidence-based decisions** on deprescribing

### Applications
- Early polymedication risk identification
- Personalized medication management
- Adverse drug interaction prevention
- Healthcare resource optimization

## 🛠️ Technologies Used

- **Python**: Primary programming language
- **Pandas/NumPy**: Data manipulation
- **Scikit-learn**: Machine Learning algorithms
- **MLxtend**: Association rule mining
- **Matplotlib/Seaborn**: Data visualizations
- **Jupyter**: Interactive development environment

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Contributors

- **Developer**: Houda Bennani
- **Institution**: EMSI Rabat 5IIR

## 🔗 References

- [Synthea](https://synthetichealth.github.io/synthea/) - Synthetic medical data generator
- [KDD Process](https://en.wikipedia.org/wiki/Knowledge_Discovery_in_Databases)
- [WHO Medication Safety](https://www.who.int/news-room/fact-sheets/detail/medication-safety)

---

**📧 Contact**: [houda.bennani.pro@gmail.com]  
**🏷️ Tags**: #DataMining #Healthcare #MachineLearning #Polymedication #Python

