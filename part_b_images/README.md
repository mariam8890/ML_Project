# Part B — Flowers Recognition (Classical Computer Vision + ML)

End-to-end classical image classification pipeline on the **Flowers Recognition** dataset (`5` classes: `daisy`, `dandelion`, `rose`, `sunflower`, `tulip` — `4,317` images total), without deep learning or neural networks.

## Project Files
- `preprocessing.ipynb`: Dataset loading, resizing (`128×128`), pixel normalization (`[0, 1]`), stratified `70/15/15` split (`random_state=42`), train-only `3×` augmentation, `7,014`-dim classical CV feature extraction (HOG, concentric HSV/LAB color histograms, multi-scale LBP, color moments, Dense RootSIFT Spatial Pyramid BoVW), scaling, and `PCA(400)`.
- `models.ipynb`: Validation-only hyperparameter tuning and single final test evaluation for:
  - **Logistic Regression** (Hybrid Linear + Multi-Scale Nystroem RBF with Flip-TTA): **`79.01%`** Test Accuracy
  - **KNN Classifier** (Supervised NCA metric space + distance weighting with Flip-TTA): **`70.99%`** Test Accuracy
  - **K-Means Clustering** (`n_clusters=5`, unsupervised, whitened PCA): **`41.98%`** Test Accuracy (`Silhouette = 0.3161`)
- `bounes.ipynb`: Bonus **Ensemble Learning** (`Bagging`, `Boosting`, `Soft Voting`, and `Stacking`) compared against all base models on the same test set (**`79.48%`** Test Accuracy, `0.7969` Macro F1).
- `flower_inference.py` & `gui_app.py`: Tkinter desktop GUI that loads saved models from `processed_part_b_v3/` and `models_part_b_v3/` (no retraining inside the GUI) to classify uploaded flower images.
- `requirements.txt`: Required Python dependencies.

## Dataset
- **Name:** Flowers Recognition (Kaggle — Alexander Mamaev)
- **Source:** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
- Place `flowers_dataset.zip` in this folder (or extract to `flowers_data/data set flowers/flowers/`) before re-running `preprocessing.ipynb`.

## Setup & Run Instructions
1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Run notebooks in order (optional if using pre-saved models):**
   - `preprocessing.ipynb` (generates `processed_part_b_v3/arrays.npz` and `objects.pkl`)
   - `models.ipynb` (trains/tunes models and saves `models_part_b_v3/`)
   - `bounes.ipynb` (runs Ensemble bonus comparison)
3. **Launch the GUI:**
   ```bash
   python gui_app.py
   ```
