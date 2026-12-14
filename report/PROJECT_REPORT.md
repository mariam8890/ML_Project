# Capital University — Faculty of Computer Science and Artificial Intelligence

## Machine Learning Project Report

- **Team No.:** 35
- **Team Leader:** Mariam Mohammed Abd ElMohsen

### Team Members & Contribution Table

| # | Student Name | Student ID | Role |
|---|-------------|------------|------|
| 1 | Mariam Mohammed Abd ElMohsen | 212401094 | Image preprocessing, KMeans model + bonus + GUI + Integration |
| 2 | Rawan Amr Mohammed | 212401426 | LinearRegression + from Scratch + Numerical data preprocessing |
| 3 | Sondos Saber Sayed | 212400947 | KNN + ensemble |
| 4 | Malak Mohammed Saber | 212401106 | Text Preprocessing part2 + Linear SVM |
| 5 | Nada Sayed Mohammed | 212401126 | Text preprocessing part1 + LogisticRegression + bonus |
| 6 | Nada Ahmed Mahmoud | 212400374 | LogisticRegression + KNN + Report |

---

## Part A: Numerical Data (Regression)

### 1. Dataset Information

For Part A we used the **Medical Cost Personal Dataset** from Kaggle. Each row in the dataset describes one person with a medical insurance record. The goal is to predict the insurance charges of a person from personal information such as age, BMI, and smoking status. The target is a continuous number, so this is a regression problem.

| Item | Details |
|------|---------|
| Dataset name | Medical Cost Personal Dataset |
| Source | Kaggle |
| Task | Regression (predict insurance charges) |
| Target variable | `charges` (continuous number) |
| Number of samples | 1,338 rows |
| Number of columns | 7 (6 input features and 1 target) |
| Missing values | 0 |
| Duplicate rows | 1 |
| Samples after removing the duplicate | 1,337 rows |

- **Source link:** https://www.kaggle.com/datasets/mirichoi0218/insurance

The dataset has 1,338 rows, which is above the minimum of 1,000 rows required for the numerical part, and its target is a continuous number. One duplicate row was found and removed, because the same record could appear in both the training set and the test set and make the results look better than they really are. This leaves 1,337 rows for the project.

We split the 1,337 rows into training, validation, and test sets using a 70% / 15% / 15% split with `random_state=42`, so the same split can be repeated.

| Set | Percentage | Number of records |
|-----|------------|-------------------|
| Training | 70% | 935 |
| Validation | 15% | 201 |
| Test | 15% | 201 |
| Total | 100% | 1,337 |

The training set is used to train the models, the validation set is used to choose hyperparameters, and the test set is used only once at the end for the final evaluation.

### 2. Preprocessing and Feature Extraction

#### 2.1 Data Cleaning
- **Duplicate row:** We found one duplicate row and removed it. The data changed from 1,338 rows to 1,337 rows.
- **Missing values:** The dataset has no missing values, so we did not need any imputation.
- **Outliers:** The IQR method found 139 possible outliers in `charges`. We kept them because high insurance charges can be real cases, not data errors.

#### 2.2 Encoding and Scaling

| Columns | Methods | Reasons |
|---------|---------|---------|
| `age`, `bmi`, `children` | `StandardScaler` | Puts the features on a similar scale, so features with large values do not control the distance in KNN. |
| `sex`, `smoker`, `region` | `OneHotEncoder(drop='first')` | Models need numbers, so each category becomes a 0/1 column. Dropping the first category removes a repeated column. |

#### 2.3 Avoiding Data Leakage
The scaling and encoding steps were placed inside pipelines. The pipelines were fitted on the training data only, then applied to the validation and test data. This way, no information from the validation or test data is used during training.

#### 2.4 Feature Engineering Experiment
We created two extra categorical features from the existing columns:
- `age_group`: groups age into 18–30, 31–40, 41–50, and 51–65.
- `bmi_category`: groups BMI into Underweight, Normal, Overweight, and Obese.

The category boundaries are fixed rules, not values learned from the data. We compared the original features with the engineered features on the validation set. The original features gave better results for both Linear Regression and KNN, so we kept the original features. The table shows the Linear Regression results.

| Feature set | MAE | RMSE | R² |
|-------------|-----|------|----|
| Original (6 features) | 4,321.717 | 6,316.682 | 0.767 |
| Engineered (8 features) | 4,542.874 | 6,384.499 | 0.762 |

#### 2.5 Final Features

| Item | Details |
|------|---------|
| Input features before preprocessing | `age`, `sex`, `bmi`, `children`, `smoker`, `region` (6 features) |
| Features after preprocessing | `age`, `bmi`, `children`, `sex_male`, `smoker_yes`, `region_northwest`, `region_southeast`, `region_southwest` |
| Final feature dimension | 8 (3 scaled numerical + 5 encoded) |

The final dimension is 8 because the 3 categorical columns became 5 encoded columns. It is not related to the 8 features in the engineered set.

### 3. Models and Hyperparameters

For Part A we trained the two required models: Linear Regression and KNN Regressor. All hyperparameters were chosen using the validation set only. The test set was not used for any choice.

#### 3.1 Linear Regression
We did not tune any hyperparameter for Linear Regression. We only used the validation set to choose between the original features and the engineered features, as shown in Section 2.4. The original six features gave better results, so they were used for the final model.

#### 3.2 KNN Regressor
For KNN we tried different values of `k` and two weight options. We selected the setting with the lowest validation RMSE.

| Hyperparameter | Values tried | Final value |
|----------------|--------------|-------------|
| `k` (number of neighbors) | 3, 5, 7, 9, 11, 15, 21, 31, 41 | 5 |
| `weights` | `uniform`, `distance` | `uniform` |

Smaller values of `k` generally gave better results in the values we tested. The best setting used the original features.

#### 3.3 Validation Results

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression | 4,321.717 | 6,316.682 | 0.767 |
| KNN (`k = 5`, `weights = uniform`) | 4,499.840 | 8,278.553 | 0.599 |

On the validation set, Linear Regression performed better than KNN.

#### 3.4 Final Training
After choosing the feature set and the KNN settings on the validation data, we trained the final models again on the training and validation sets together (1,136 records). The test set was kept separate and was used only for the final evaluation.

### 4. Results on the Test Set

We evaluated the final models once on the test set, which has 201 records.

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression | 4,057.157 | 6,118.395 | 0.781 |
| KNN Regressor | 3,737.921 | 6,745.608 | 0.733 |

*Figure 1: Predicted vs Actual — Linear Regression (left) and KNN Regressor (right).*

### 5. Comparison and Discussion

Comparing the two required models on the test set shows a clear trade-off between the evaluation metrics:
- Linear Regression achieved a better RMSE (6,118.395 vs. 6,745.608) and a higher R² (0.781 vs. 0.733).
- KNN Regressor achieved a lower MAE (3,737.921 vs. 4,057.157).

**Why Linear Regression performed better overall:** Insurance charges in this dataset have strong linear relationships with key features, especially smoking status and age, which Linear Regression captures globally across the entire feature space. In contrast, KNN relies on local distance between neighbors in an 8-dimensional space. Because RMSE penalizes large errors more heavily than MAE, KNN's higher RMSE shows that it struggled with extreme values when nearby training neighbors did not closely match high-cost cases.

**Where the models make mistakes:** Both models predict low and moderate charges (under \$15,000) fairly well, with points clustered near the diagonal line. Larger prediction errors occur in the mid-to-high charge ranges (\$15,000 to \$60,000+):
- Linear Regression splits predictions into distinct bands driven mainly by smoking status, underestimating some very high-cost cases (above \$30,000) and overestimating certain moderate cases because a single linear plane cannot fully capture non-linear interactions (such as high BMI combined with smoking).
- KNN Regressor tends to underestimate high charges (for example, actual charges above \$50,000 are predicted around \$24,000–\$25,000) because averaging the target values of `k = 5` neighbors pulls extreme predictions toward more common lower-cost neighbors.

### 6. Bonus Experiments

As optional bonus work, we implemented Linear Regression from scratch using NumPy and evaluated ensemble models on the same test set (201 records).

#### 6.1 Linear Regression from Scratch (NumPy)
We implemented Linear Regression in NumPy using two approaches—the Normal Equation and Gradient Descent—with the same preprocessing pipeline (`StandardScaler` for numerical features and `OneHotEncoder(drop='first')` for categorical features) fitted on the training data only.

| Model | Test MAE | Test RMSE | Test R² |
|-------|----------|-----------|---------|
| Normal Equation (NumPy) | 4,057.157 | 6,118.395 | 0.781 |
| Gradient Descent (NumPy) | 4,057.157 | 6,118.395 | 0.781 |
| Scikit-learn Linear Regression | 4,057.157 | 6,118.395 | 0.781 |

Both NumPy implementations matched the Scikit-learn Linear Regression results across all metrics. The Normal Equation computes the closed-form solution directly, whereas Gradient Descent iteratively updates the weights to minimize the cost function.

*Figure 2: Gradient Descent Cost and Scratch Predicted vs. Actual Plots.*

#### 6.2 Ensemble Models (Voting and Gradient Boosting)
We tested a Voting Regressor combining Linear Regression and KNN Regressor, as well as Gradient Boosting Regressor. For Gradient Boosting, we tuned hyperparameters on the validation set and selected `n_estimators = 200`, `learning_rate = 0.03`, and `max_depth = 3`.

| Model | Test MAE | Test RMSE | Test R² |
|-------|----------|-----------|---------|
| Linear Regression | 4,057.157 | 6,118.395 | 0.781 |
| KNN Regressor | 3,737.921 | 6,745.608 | 0.733 |
| Voting (LR + KNN) | 3,646.598 | 6,050.749 | 0.785 |
| Gradient Boosting | 2,493.637 | 4,586.692 | 0.877 |

- Voting (LR + KNN) slightly improved performance over Linear Regression across all three metrics by combining a global linear model with a local neighbor-based model, reducing extreme errors slightly.
- Gradient Boosting achieved the strongest overall performance because it builds trees sequentially, where each tree corrects errors made by previous trees, modeling non-linear patterns and feature interactions (such as smoker status combined with BMI and age) much better than a single linear model or unweighted neighbor averaging.

---

## Part B: Image Data (Classification)

### 1. Dataset Information

For Part B we used the **Flowers Recognition** dataset from Kaggle (uploaded by Alexander Mamaev). Each sample in the dataset is a color flower image belonging to one of five flower categories, so this is a multi-class image classification problem.

| Item | Details |
|------|---------|
| Dataset name | Flowers Recognition |
| Source | Kaggle – Alexander Mamaev |
| Task | Image Classification (5 flower classes) |
| Number of samples | 4,317 images |
| Number of classes | 5 (Daisy, Dandelion, Rose, Sunflower, Tulip) |
| Original image size | Inspected sample: 320 × 263 pixels (RGB); original dimensions vary |
| Resized image size | 128 × 128 pixels (RGB) |

- **Source link:** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition

| Class | Number of Images |
|-------|------------------|
| Daisy | 764 |
| Dandelion | 1,052 |
| Rose | 784 |
| Sunflower | 733 |
| Tulip | 984 |
| Total | 4,317 |

We split the 4,317 images into training, validation, and test sets using a stratified 70% / 15% / 15% split with `random_state = 42`, so each class keeps its original proportion across all sets.

| Set | Percentage | Number of images |
|-----|------------|------------------|
| Training (original) | 70% | 3,021 |
| Validation | 15% | 648 |
| Test | 15% | 648 |
| Total | 100% | 4,317 |

After splitting, the training set was augmented three times using original images, horizontal flipping, and center zoom (86%). Augmentation was applied to the training data only to prevent data leakage, increasing the training set from 3,021 to 9,063 images while keeping the validation and test sets unchanged.

| Set | Number of images |
|-----|------------------|
| Augmented Training | 9,063 |
| Validation | 648 |
| Test | 648 |

### 2. Preprocessing and Feature Extraction

#### 2.1 Image Preprocessing
All images were loaded in RGB format and resized to a fixed size of 128 × 128 pixels. Pixel values were converted from `uint8` `[0, 255]` to `float32` `[0, 1]` to normalize pixel intensities. After resizing and normalization, we performed the stratified 70% / 15% / 15% split and applied data augmentation (horizontal flipping and 86% center zoom) strictly to the training set.

#### 2.2 Feature Extraction
Instead of passing raw flattened pixels directly to the classifiers, we extracted five types of classical computer vision features:
1. **Histogram of Oriented Gradients (HOG):** 9 orientations, `(16, 16)` pixels per cell, `(2, 2)` cells per block, and L2-Hys normalization (3,060 features).
2. **Color Histograms:** Global and spatial color distributions from HSV and LAB color spaces, 2D color histograms, and a 2×2 spatial grid using Hellinger and L2 normalization (2,300 features).
3. **Local Binary Patterns (LBP):** Multi-scale texture patterns using `P = 8, R = 1` and `P = 16, R = 2` (28 features).
4. **Color Moments:** Mean and standard deviation across RGB, HSV, and LAB color spaces, including foreground-background color differences (90 features).
5. **Dense RootSIFT + Bag of Visual Words (BoVW):** Dense SIFT descriptors with RootSIFT normalization, clustered using MiniBatch K-Means (`vocab_size = 256`), and Spatial Pyramid representation (1,536 features).

| Feature Type | Dimensions |
|--------------|------------|
| HOG Features | 3,060 |
| Color Histograms | 2,300 |
| LBP Features | 28 |
| Color Moments | 90 |
| RootSIFT + BoVW | 1,536 |
| Total | 7,014 |

#### 2.3 Feature Scaling and Dimensionality Reduction
We applied `StandardScaler` (mean-centering only, without standard deviation scaling) followed by Principal Component Analysis (PCA) with 400 components and L2 normalization. Both the scaler and PCA were fitted on the training set only and then applied to the validation and test sets. Keeping 400 components retained approximately 88.01% of the explained variance.

### 3. Models and Hyperparameters

All hyperparameters were selected using the validation set (648 images) only.

#### 3.1 Logistic Regression
We evaluated Standard Linear Logistic Regression (`C = [1, 5, 10, 20]`, `max_iter = 1500`) and Hybrid Logistic Regression (linear features + multi-scale RBF kernel approximations via Nystroem with `gamma = 0.8` and `1.8`, `n_components = 1500` each, `C = [2, 4, 8, 12]`, `max_iter = 1500`).

| Parameter | Values Tried | Final Value |
|-----------|--------------|-------------|
| Variant | Linear, Hybrid (Linear + Multi-Scale RBF Nystroem) | Hybrid (Linear + Multi-Scale RBF Nystroem) |
| Nystroem `gamma` | 0.8, 1.8 (`n_components = 1500` each) | 0.8 + 1.8 |
| `C` | Linear: `[1, 5, 10, 20]`; Hybrid: `[2, 4, 8, 12]` | 8 |
| `max_iter` | 1500 | 1500 |

The Hybrid Logistic Regression model with `gamma = 0.8 + 1.8` and `C = 8` achieved the best validation accuracy of **77.31%**.

#### 3.2 K-Nearest Neighbors (KNN) Classifier
We tested PCA + Cosine KNN and NCA + Euclidean KNN (`max_iter = 100`).

| Parameter | Values Tried | Final Value |
|-----------|--------------|-------------|
| Feature space | PCA, NCA | NCA |
| Input dimensions | PCA: `[80, 120, 200]`; NCA: `[80, 120, 160]` | 160 |
| Output dimensions (NCA) | 30, 50, 80 | 50 |
| `k` (number of neighbors) | PCA: `[7, 11, 15]`; NCA: `[15, 25, 35, 45]` | 35 |
| Distance metric | `cosine`, `euclidean` | `euclidean` |
| Weights | `distance` | `distance` |

The NCA-KNN configuration (`in_dim = 160`, `out_dim = 50`, `k = 35`, `euclidean`, `distance`) achieved the highest validation accuracy of **74.23%**.

#### 3.3 K-Means Clustering
We fixed `n_clusters = 5`, `n_init = 40`, `random_state = 42`, and tuned PCA dimensions (`[4, 5, 6, 8, 10, 15, 20, 40]`) and whitening (`True`, `False`).

| Parameter | Values Tried | Final Value |
|-----------|--------------|-------------|
| `n_clusters` | 5 | 5 |
| PCA dimensions | 4, 5, 6, 8, 10, 15, 20, 40 | 4 |
| Whitening | `True`, `False` | `True` |
| `n_init` | 40 | 40 |
| `random_state` | 42 | 42 |

The best K-Means configuration used 4 PCA components with `whiten = True`, achieving a validation accuracy of **41.36%** and a training Silhouette score of **0.3161**.

| Cluster | Assigned Class |
|---------|----------------|
| 0 | Sunflower |
| 1 | Dandelion |
| 2 | Dandelion |
| 3 | Tulip |
| 4 | Daisy |

### 4. Results on the Test Set

All three required models were evaluated once on the unseen test set (648 images: 115 Daisy, 158 Dandelion, 117 Rose, 110 Sunflower, 148 Tulip).

| Model | Test Accuracy |
|-------|---------------|
| Logistic Regression (Hybrid) | 79.01% |
| KNN Classifier (NCA-KNN) | 70.99% |
| K-Means Clustering | 40.90% |

#### 4.1 Logistic Regression – Per-Class Results (Test Accuracy: 79.01%, Macro F1: 0.79)

| Class | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| Daisy | 0.73 | 0.71 | 0.72 |
| Dandelion | 0.75 | 0.86 | 0.80 |
| Rose | 0.87 | 0.74 | 0.80 |
| Sunflower | 0.92 | 0.81 | 0.86 |
| Tulip | 0.75 | 0.80 | 0.78 |

#### 4.2 KNN Classifier – Per-Class Results (Test Accuracy: 70.99%, Macro F1: 0.71)

| Class | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| Daisy | 0.70 | 0.67 | 0.68 |
| Dandelion | 0.66 | 0.81 | 0.73 |
| Rose | 0.69 | 0.62 | 0.65 |
| Sunflower | 0.85 | 0.75 | 0.80 |
| Tulip | 0.70 | 0.68 | 0.69 |

#### 4.3 K-Means Clustering – Per-Class Results (Test Accuracy: 40.90%, Macro F1: 0.41, Silhouette: 0.3161)

| Class | Precision | Recall | F1-score |
|-------|-----------|--------|----------|
| Daisy | 0.30 | 0.41 | 0.35 |
| Dandelion | 0.42 | 0.45 | 0.44 |
| Rose | 0.54 | 0.50 | 0.52 |
| Sunflower | 0.59 | 0.47 | 0.53 |
| Tulip | 0.29 | 0.24 | 0.26 |

### 5. Comparison and Error Analysis

- **Why Logistic Regression performed best:** Combining linear features with multi-scale RBF kernel approximations allowed Logistic Regression to build smooth, non-linear decision boundaries across the 400-dimensional feature space while controlling overfitting through L2 regularization.
- **How K-Means differs from the two classifiers:** Logistic Regression and KNN are supervised algorithms that use true class labels during training. K-Means is unsupervised and groups images solely by Euclidean distance to cluster centroids without label information.
- **Most confused class pairs:** Daisy vs. Dandelion (shared yellow-and-white color distributions and outdoor backgrounds) and Rose vs. Tulip (overlapping red/pink hues and compact petal shapes).

### 6. Bonus Experiments – Ensemble Learning

| Model | Test Accuracy | Macro F1 |
|-------|---------------|----------|
| Soft Voting (Top 3) | 79.48% | 0.7969 |
| RBF SVM (PCA) | 79.48% | 0.7970 |
| Soft Voting (All 5) | 79.32% | 0.7950 |
| Stacking (Meta-LR) | 79.17% | 0.7939 |
| Hybrid Logistic Regression | 79.01% | 0.7911 |
| Weighted Soft Voting | 78.86% | 0.7900 |
| Bagging Logistic Regression | 78.24% | 0.7830 |
| HistGradientBoosting | 74.07% | 0.7434 |
| NCA-KNN | 70.99% | 0.7101 |

Soft Voting (Top 3) averages the predicted probabilities of Hybrid Logistic Regression, RBF SVM, and Bagging Logistic Regression, achieving **79.48%** test accuracy (515/648 correct), reducing errors by 3 images over Hybrid Logistic Regression alone.

---

## Part C: Text Data (Classification)

### 1. Dataset Information

For Part C, we worked on an SMS Spam Classification dataset (`sms_spam_sample_2000.csv`, corresponding to the UCI SMS Spam Collection dataset on Kaggle: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). Starting from 2,000 raw messages, duplicate removal and text cleaning produced 1,905 unique samples with 0 missing values and 0 remaining duplicates.

| Description | Number |
|-------------|--------|
| Original Samples | 2,000 |
| Final Samples | 1,905 |
| Original Features | 2 |
| Missing Values | 0 |
| Final Duplicate Records | 0 |
| Number of Classes | 2 |

| Class | Number of Samples |
|-------|-------------------|
| Ham | 1,664 |
| Spam | 241 |
| Total | 1,905 |

We split the 1,905 samples into training (70%), validation (15%), and testing (15%) sets using `train_test_split()` with `random_state=42` and `stratify=y`.

| Dataset | Number of Samples | Percentage |
|---------|-------------------|------------|
| Training Set | 1,333 | 70% |
| Validation Set | 286 | 15% |
| Testing Set | 286 | 15% |
| Total | 1,905 | 100% |

### 2. Preprocessing and Feature Extraction

#### 2.1 Text Preprocessing
1. Duplicate removal based on labels and cleaned content.
2. Lowercasing.
3. HTML tag removal via regular expressions.
4. Punctuation removal.
5. Number/digit removal.
6. NLTK English stopword removal while explicitly retaining negation words (`not`, `no`, `nor`).
7. Final duplicate removal, yielding 1,905 clean records.

#### 2.2 Feature Extraction and Final Feature Dimension
We used `TfidfVectorizer()` fitted on the training set only and applied `.transform()` to validation and test sets, producing **3,462** features.

| Dataset | TF-IDF Shape |
|---------|--------------|
| Training | `(1333, 3462)` |
| Validation | `(286, 3462)` |
| Testing | `(286, 3462)` |

### 3. Models and Hyperparameters

Hyperparameters were selected based on the validation F1-score of the Spam class.

#### 3.1 Logistic Regression (`max_iter=1000`)

| `C` Value | Validation F1-score |
|-----------|---------------------|
| 0.01 | 0.0000 |
| 0.1 | 0.0000 |
| 1 | 0.5098 |
| 10 | 0.8182 |
| 100 | 0.8657 |

Best hyperparameter: `C = 100` (validation Spam F1 = `0.8657`).

#### 3.2 Linear Support Vector Machine (`LinearSVC`, `max_iter=10000`)

| `C` Value | Validation F1-score |
|-----------|---------------------|
| 0.01 | 0.0000 |
| 0.1 | 0.6182 |
| 1 | 0.8788 |
| 10 | 0.8485 |
| 100 | 0.8485 |

Best hyperparameter: `C = 1` (validation Spam F1 = `0.8788`).

#### 3.3 Voting Classifier (Ensemble)
Hard Voting Classifier combining Logistic Regression (`C = 100`) and Linear SVM (`C = 1`), achieving a validation Spam F1-score of `0.8788`.

### 4. Results on the Test Set

Evaluated once on the unseen test set of 286 messages (250 Ham, 36 Spam). All three models (Logistic Regression, Linear SVM, and Hard Voting Classifier) achieved identical test results:
- **Test Accuracy:** `0.9720` (278/286 correct)
- **Spam Precision:** `0.9375`
- **Spam Recall:** `0.8333`
- **Spam F1-score:** `0.8824`

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Ham | 0.98 | 0.99 | 0.98 | 250 |
| Spam | 0.94 | 0.83 | 0.88 | 36 |
| Macro Average | 0.96 | 0.91 | 0.93 | 286 |
| Weighted Average | 0.97 | 0.97 | 0.97 | 286 |

**Confusion Matrix (all three models):**

| Actual / Predicted | Ham | Spam |
|--------------------|-----|------|
| Ham | 248 | 2 |
| Spam | 6 | 30 |

### 5. Comparison and Discussion

- Linear text classifiers perform strongly on sparse, high-dimensional TF-IDF representations (3,462 features). Linear SVM (`C = 1`) is preferred among the individual models due to its higher validation Spam F1-score (`0.8788` vs. `0.8657`) under stronger regularization.
- **False Positives (2 Ham predicted as Spam):** Conversational messages containing informal phrasing or platform references (`"yahoo messenger"`, `"send the message"`).
- **False Negatives (6 Spam predicted as Ham):** Messages relying on conversational greetings, curiosity hooks, or slang/typos (`"recieve"`, `"xxx"`, `"darling"`) that overlap with everyday English or fall out-of-vocabulary after cleaning.
