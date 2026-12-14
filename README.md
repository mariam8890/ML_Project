# ML_Project

Unified Machine Learning project covering numerical regression, classical computer vision image classification, and NLP text classification, integrated into a single Tkinter desktop GUI.

## Repository Structure

```text
ML_Project/
├── main_gui.py                     # Unified Tkinter GUI (Parts A, B, and C)
├── project_inference.py            # Shared inference & path resolution helpers
├── requirements.txt                # Project Python dependencies
├── part_a_regression/              # Part A: Medical Cost Regression
│   ├── insurance.csv
│   ├── numerical_medicalcost.ipynb
│   └── models/
│       ├── insurance_lr.joblib
│       └── insurance_knn.joblib
├── part_b_images/                  # Part B: Flowers Recognition (Classical CV + ML)
│   ├── README.md
│   ├── flower_inference.py
│   ├── gui_app.py
│   ├── preprocessing.ipynb
│   ├── models.ipynb
│   ├── bounes.ipynb
│   ├── models_part_b_v3/
│   └── processed_part_b_v3/
└── part_c_text/                    # Part C: SMS Spam Classification
    ├── data/
    │   └── sms_spam_sample_2000.csv
    ├── models/
    │   ├── linear_svm_model.pkl
    │   ├── logistic_regression_model.pkl
    │   ├── tfidf_vectorizer.pkl
    │   ├── tfidf_vectorizer_svm.pkl
    │   └── voting_classifier_model.pkl
    └── notebooks/
        └── sms_spam_classification.ipynb
```

## Setup & Usage

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Launch the unified GUI (loads pre-trained models without retraining):
   ```bash
   python main_gui.py
   ```
