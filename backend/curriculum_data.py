"""Structured curriculum data for ETMLML305 / ML Lab Studio."""

CURRICULUM = {
    "course": {
        "code": "ETMLML305",
        "title": "Introduction to Machine Learning",
        "subtitle": "3D Simulation, Easy Notes & FastAPI ML Backend",
        "textbook": "Géron, A. Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Ed. (O'Reilly, 2022)."
    },
    "units": [
        {
            "id": 1,
            "code": "UNIT 01",
            "hours": 10,
            "cos": "CO1, CO2",
            "title": "Foundations of Machine Learning",
            "subtitle": "Learn how machines extract patterns from raw data—cleaning missing cells, spotting 3D outliers, and exploring trends.",
            "simMeta": {
                "panelTitle": "UNIT 01 / 3D DATA CLEANING & OUTLIER EXPLORER",
                "viewportLabel": "3D FEATURE CLOUD & 1.5×IQR FENCE",
                "legendTitle": "Cleaning Geometry Key",
                "legendBody": "Solid Sphere: Valid Point | Wire Octahedron: Outlier | Wire Cube: Missing (NaN) | Outer Box: 1.5×IQR Fence"
            },
            "topics": [
                "Introduction to Machine Learning and ML Workflow",
                "Types of Machine Learning (Supervised, Unsupervised, Semi-supervised)",
                "Understanding Data (Structured vs. Unstructured)",
                "Data Loading and Basic Operations with Python (Pandas)",
                "Data Cleaning: Handling Missing Values, Outliers, Duplicate Values",
                "Exploratory Data Analysis (EDA): Statistical Techniques",
                "Data Visualization: Matplotlib and Seaborn"
            ],
            "lab": {
                "kicker": "Lab Task 1 / Mapped CO1, CO2",
                "title": "Foundations of Machine Learning Lab",
                "items": [
                    "Load real tabular datasets (Titanic, Iris) into Pandas DataFrames",
                    "Inspect schema, types, and summary stats (.head(), .info(), .describe())",
                    "Handle missing values via Mean, Median, Mode imputation or dropna()",
                    "Detect and filter extreme outliers using the 1.5×IQR rule and remove duplicates",
                    "Run statistical EDA (mean vs. median skew, variance, Pearson correlation)",
                    "Visualize distributions and correlations with Matplotlib and Seaborn heatmaps"
                ]
            },
            "notes": [
                {
                    "tag": "1.1 PARADIGMS & WORKFLOW",
                    "title": "ML Definition, Workflow & Learning Types",
                    "analogy": "Traditional coding is writing a strict recipe; Machine Learning is tasting 1,000 dishes to figure out the recipe automatically.",
                    "body": "<p>Instead of hard-coding <code>if/else</code> rules, an ML algorithm learns rules from historical examples across a 7-step loop: <strong>Collect → Clean → Explore (EDA) → Split → Train → Evaluate → Deploy</strong>.</p><ul><li><strong>Supervised:</strong> Every example has an answer key <code>y</code> (predict house price or spam).</li><li><strong>Unsupervised:</strong> No labels exist—the model discovers hidden clusters or compresses axes.</li><li><strong>Semi-Supervised:</strong> A tiny set of labeled seeds guides thousands of cheap unlabeled records.</li></ul>",
                    "formula": "Learn mapping  f(X) ≈ y  from Experience (E) so Performance (P) improves on unseen data.",
                    "code": "from sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\nmodel = LogisticRegression().fit(X_train, y_train)\nprint('Test Accuracy:', model.score(X_test, y_test))"
                },
                {
                    "tag": "1.2 DATA TYPES & PANDAS",
                    "title": "Structured vs. Unstructured Data & Pandas Basics",
                    "analogy": "Structured data fits neatly in an Excel grid; unstructured data (photos, text) must first be turned into lists of numbers.",
                    "body": "<p><strong>Structured Data</strong> sits in rows and columns (numbers and categories). <strong>Semi-Structured</strong> uses flexible tags like JSON. <strong>Unstructured Data</strong> (images, audio, text) gets converted into numeric feature vectors before any math runs.</p><p>In Python, <code>pandas.DataFrame</code> lets you slice, filter, and summarize tables cleanly in one line.</p>",
                    "formula": "DataFrame = Labeled 2D Table  |  28×28 Image → 784-length numeric vector",
                    "code": "import pandas as pd\ndf = pd.read_csv('housing.csv')\ndf.info()        # column types & non-null counts\ndf.describe()    # mean, std, min, quartiles, max\ndf.groupby('city')['price'].mean()"
                },
                {
                    "tag": "1.3 DATA CLEANING",
                    "title": "Handling Missing Values, Outliers & Duplicates",
                    "analogy": "Like washing vegetables before cooking—fixing blank cells, duplicate rows, and extreme typos stops your model from learning garbage.",
                    "body": "<ul><li><strong>Missing Values (NaN):</strong> Use <em>Mean</em> imputation for symmetric features, <em>Median</em> when extreme outliers exist (so one billionaire doesn't skew everyone's salary), and <em>Mode</em> for categories.</li><li><strong>Outliers:</strong> Points outside <code>[Q1 − 1.5·IQR, Q3 + 1.5·IQR]</code> are flagged as statistical anomalies.</li><li><strong>Duplicates:</strong> Remove exact copies <em>before</em> splitting so test rows never leak into training!</li></ul>",
                    "formula": "IQR = Q3 − Q1   |   Outlier if  x < Q1 − 1.5·IQR  or  x > Q3 + 1.5·IQR",
                    "code": "df = df.drop_duplicates()\ndf['income'] = df['income'].fillna(df['income'].median())\nq1, q3 = df['income'].quantile([0.25, 0.75])\niqr = q3 - q1\nclean = df[(df['income'] >= q1 - 1.5*iqr) & (df['income'] <= q3 + 1.5*iqr)]"
                },
                {
                    "tag": "1.4 EDA & VISUALIZATION",
                    "title": "Statistical EDA, Matplotlib & Seaborn",
                    "analogy": "EDA is checking a patient's vital signs—charts reveal skewness, clusters, and errors in seconds that raw tables hide.",
                    "body": "<ul><li><strong>Mean vs. Median:</strong> In right-skewed data (income), <code>Mean &gt; Median</code>.</li><li><strong>Correlation (r):</strong> Ranges from <code>-1</code> to <code>+1</code> for linear strength (note: <code>r = 0</code> can still hide curved U-shapes!).</li><li><strong>Visual Guide:</strong> <em>Histogram</em> for shape, <em>Box Plot</em> for outliers/IQR, <em>Scatter</em> for 2D relationships, <em>Heatmap</em> for correlation matrices.</li></ul>",
                    "formula": "Pearson r = Σ(xᵢ − x̄)(yᵢ − ȳ) / √[Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²]",
                    "code": "import seaborn as sns, matplotlib.pyplot as plt\nsns.histplot(df['price'], bins=20, kde=True)\nsns.heatmap(df.corr(numeric_only=True), annot=True, cmap='Greys')\nplt.show()"
                }
            ],
            "quiz": [
                {
                    "question": "Which Pandas method summarizes count, mean, std, min, quartiles, and max for numeric columns?",
                    "options": ["df.head()", "df.describe()", "df.drop_duplicates()", "df.fillna(0)"],
                    "correct": 1,
                    "explanation": "df.describe() computes descriptive summary statistics across all numerical columns automatically."
                },
                {
                    "question": "A salary column contains [40k, 42k, 45k, NaN, 48k, 950k]. Which imputation preserves typical salary best?",
                    "options": ["Mean imputation (~225k)", "Median imputation (~45k)", "Fill with 0", "Fill with 950k"],
                    "correct": 1,
                    "explanation": "Extreme outliers pull the Mean dramatically upward; the Median stays anchored near the typical middle value."
                },
                {
                    "question": "Under Tukey's IQR rule, when is a point flagged as an upper outlier?",
                    "options": ["x > Mean", "x > Q3 + 1.5 × IQR", "x > Q2", "x < 0"],
                    "correct": 1,
                    "explanation": "Points above Q3 + 1.5·IQR (or below Q1 − 1.5·IQR) lie outside the interquartile fence."
                },
                {
                    "question": "Why should duplicate rows be removed BEFORE calling train_test_split()?",
                    "options": [
                        "Because identical rows split across Train and Test cause data leakage and fake high accuracy",
                        "Because Pandas cannot store duplicates",
                        "Because duplicates make Seaborn invisible",
                        "Because models require an odd row count"
                    ],
                    "correct": 0,
                    "explanation": "If one copy lands in Train and the other in Test, the model is tested on examples it already saw."
                }
            ]
        },
        {
            "id": 2,
            "code": "UNIT 02",
            "hours": 10,
            "cos": "CO2, CO3",
            "title": "Supervised Learning: Regression & Classification",
            "subtitle": "Predict continuous quantities with Linear Regression or discrete classes with Logistic Regression and k-NN—evaluated by real metrics.",
            "simMeta": {
                "panelTitle": "UNIT 02 / SUPERVISED LEARNING LAB",
                "viewportLabel": "3D HYPERPLANE & k-NN CLASSIFICATION SPACE",
                "legendTitle": "Supervised Geometry Key",
                "legendBody": "Regression: Spheres = Data, Plane = ŷ = w₁x₁ + w₂x₂ + b, Lines = Residuals | k-NN: Dark = Class 0, Light = Class 1, Cube = Query"
            },
            "topics": [
                "Introduction to Supervised Learning",
                "Simple and Multiple Linear Regression",
                "Model Evaluation Metrics (RMSE, MAE, R²)",
                "Logistic Regression",
                "Introduction to Classification Problems",
                "k-Nearest Neighbors (k-NN)",
                "Performance Metrics for Classification (Accuracy, Precision, Recall, F1-score)"
            ],
            "lab": {
                "kicker": "Lab Task 2 / Mapped CO2, CO3",
                "title": "Supervised Learning Practical",
                "items": [
                    "Implement Simple & Multiple Linear Regression (e.g., predicting house prices)",
                    "Evaluate regression models using MAE, RMSE, and R²",
                    "Implement Logistic Regression for binary probability prediction",
                    "Apply k-NN Classifier on Iris / Breast Cancer and tune k",
                    "Evaluate classifiers using Confusion Matrix, Precision, Recall, and F1-Score"
                ]
            },
            "notes": [
                {
                    "tag": "2.1 LINEAR REGRESSION",
                    "title": "Simple & Multiple Linear Regression (OLS)",
                    "analogy": "Like placing a flat board through a 3D cloud of points so the squared vertical gaps to the board are as small as possible.",
                    "body": "<p>Linear Regression predicts a continuous number <code>ŷ</code> as a weighted sum of inputs plus a bias intercept. Ordinary Least Squares (OLS) finds the exact weights minimizing the sum of squared errors <code>Σ(yᵢ − ŷᵢ)²</code> so positive and negative gaps never cancel out.</p>",
                    "formula": "ŷ = w₁x₁ + w₂x₂ + … + wₚxₚ + b   |   Minimize J = (1/N) Σ (yᵢ − ŷᵢ)²",
                    "code": "from sklearn.linear_model import LinearRegression\nreg = LinearRegression().fit(X_train, y_train)\nprint('Weights:', reg.coef_, 'Bias:', reg.intercept_)\npreds = reg.predict(X_test)"
                },
                {
                    "tag": "2.2 REGRESSION METRICS",
                    "title": "MAE, RMSE & R² Explained Simply",
                    "analogy": "MAE is your average miss in plain units; RMSE punishes rare giant blunders extra hard; R² compares you against just guessing the average.",
                    "body": "<ul><li><strong>MAE:</strong> Average <code>|y − ŷ|</code>. Robust against occasional outliers.</li><li><strong>RMSE:</strong> Square root of mean squared error. Because errors are squared first, one huge miss spikes RMSE sharply.</li><li><strong>R² (Coefficient of Determination):</strong> <code>1.0</code> is perfection; <code>0.0</code> means no better than predicting the average <code>ȳ</code>; negative means worse than the mean!</li></ul>",
                    "formula": "RMSE = √[(1/N)Σ(yᵢ − ŷᵢ)²]   |   R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²",
                    "code": "import numpy as np\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\nrmse = np.sqrt(mean_squared_error(y_test, preds))\nr2 = r2_score(y_test, preds)"
                },
                {
                    "tag": "2.3 LOGISTIC REGRESSION",
                    "title": "Sigmoid Probabilities & Classification Boundaries",
                    "analogy": "Instead of outputting impossible values like -0.4 or +2.5, Logistic Regression squeezes scores through an S-curve meter between 0% and 100%.",
                    "body": "<p>Classification predicts discrete categories rather than numbers. <strong>Logistic Regression</strong> passes linear score <code>z = wᵀx + b</code> through the <strong>Sigmoid</strong> function <code>σ(z)</code> to output calibrated probabilities in <code>(0, 1)</code>, trained with Log-Loss so confident wrong guesses are heavily penalized.</p>",
                    "formula": "P(y=1 | x) = σ(z) = 1 / (1 + e⁻ᶻ)   |   Default boundary: P ≥ 0.50",
                    "code": "from sklearn.linear_model import LogisticRegression\nclf = LogisticRegression().fit(X_train, y_train)\nprobs = clf.predict_proba(X_test)[:, 1]\npreds = (probs >= 0.5).astype(int)"
                },
                {
                    "tag": "2.4 k-NN & CLASSIFICATION METRICS",
                    "title": "k-Nearest Neighbors & Precision / Recall / F1",
                    "analogy": "k-NN guesses your group by polling your k closest neighbors; Precision checks alarm trustworthiness while Recall checks how many real emergencies you caught.",
                    "body": "<p><strong>k-NN</strong> stores training data and classifies a query by majority vote of its <code>k</code> closest points (always scale features first!). Small <code>k=1</code> overfits noise; large <code>k</code> oversmooths.</p><ul><li><strong>Precision = TP/(TP+FP):</strong> Trustworthiness of positive flags (spam filter).</li><li><strong>Recall = TP/(TP+FN):</strong> Coverage of actual positives (cancer/fraud screening).</li><li><strong>F1-Score:</strong> Harmonic mean balancing Precision and Recall.</li></ul>",
                    "formula": "F1 = 2 · (Precision · Recall) / (Precision + Recall)",
                    "code": "from sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.metrics import classification_report\nknn = KNeighborsClassifier(n_neighbors=5).fit(X_train_scaled, y_train)\nprint(classification_report(y_test, knn.predict(X_test_scaled)))"
                }
            ],
            "quiz": [
                {
                    "question": "If a regression model achieves R² = 0.0 on the test set, what does that mean?",
                    "options": [
                        "The model has 0% error",
                        "It performs no better than always predicting the sample mean ȳ",
                        "The dataset has zero rows",
                        "Accuracy is 100%"
                    ],
                    "correct": 1,
                    "explanation": "R² compares residual squared error against predicting the mean baseline; R² = 0 means zero improvement over the mean."
                },
                {
                    "question": "In medical disease screening where missing a sick patient (False Negative) is dangerous, which metric matters most?",
                    "options": ["Recall", "Accuracy only", "R²", "MSE"],
                    "correct": 0,
                    "explanation": "Recall = TP / (TP + FN) directly measures how many actual positive cases were caught."
                },
                {
                    "question": "What happens in k-NN when you set k = 1?",
                    "options": [
                        "High bias and underfitting",
                        "Low bias and high variance (very jagged boundary sensitive to single noisy points)",
                        "It turns into Linear Regression",
                        "Training accuracy drops to 50%"
                    ],
                    "correct": 1,
                    "explanation": "k = 1 memorizes every single point (100% train accuracy) and overfits local noise on unseen data."
                },
                {
                    "question": "What is the output range of the Sigmoid function used in Logistic Regression?",
                    "options": ["(-∞, +∞)", "(0, 1)", "[-1, 1]", "Integers only"],
                    "correct": 1,
                    "explanation": "Sigmoid smoothly maps any linear score z into a valid probability strictly between 0 and 1."
                }
            ]
        },
        {
            "id": 3,
            "code": "UNIT 03",
            "hours": 11,
            "cos": "CO3, CO4",
            "title": "Unsupervised Learning",
            "subtitle": "Discover structure without target labels—step through 3D k-Means clustering, validate with Elbow & Silhouette, and project data with PCA.",
            "simMeta": {
                "panelTitle": "UNIT 03 / UNSUPERVISED LEARNING LAB",
                "viewportLabel": "3D k-MEANS CLUSTERS & PCA SUBSPACE PROJECTION",
                "legendTitle": "Unsupervised Geometry Key",
                "legendBody": "k-Means: Octahedra = Centroids, Lines = Assignments | PCA: Arrows = PC1/PC2/PC3, Grid = 2D Subspace"
            },
            "topics": [
                "Introduction to Unsupervised Learning",
                "Clustering Algorithms: k-Means and Hierarchical Clustering",
                "Cluster Validation Techniques (Silhouette Score, Elbow Method)",
                "Dimensionality Reduction (Principal Component Analysis - PCA)",
                "Case Studies on Real-world Data: Customer Segmentation and Market Analysis"
            ],
            "lab": {
                "kicker": "Lab Task 3 / Mapped CO3, CO4",
                "title": "Unsupervised Learning Practical",
                "items": [
                    "Apply k-Means clustering and inspect cluster assignments and centroids",
                    "Perform Agglomerative Hierarchical Clustering and interpret dendrograms",
                    "Validate optimal k using Elbow Curve (WCSS) and Silhouette Score",
                    "Apply PCA to compress correlated dimensions while retaining ≥ 95% variance",
                    "Conduct a Customer Segmentation case study using RFM / Income-Spend features"
                ]
            },
            "notes": [
                {
                    "tag": "3.1 k-MEANS CLUSTERING",
                    "title": "Iterative Partitioning & WCSS Objective",
                    "analogy": "Drop k flags into a crowd; everyone walks to their nearest flag, then each flag moves to the exact center of its group—repeat until nobody moves.",
                    "body": "<p><strong>Unsupervised Learning</strong> has only features <code>X</code> and zero labels <code>y</code>. <strong>k-Means</strong> partitions points into <code>k</code> clusters by alternating two steps until convergence: (1) Assign each point to its closest centroid, and (2) Recompute each centroid as the cluster mean.</p>",
                    "formula": "Inertia (WCSS) = Σₖ Σ_{xᵢ ∈ Cₖ} ‖xᵢ − μₖ‖²",
                    "code": "from sklearn.cluster import KMeans\nkm = KMeans(n_clusters=3, n_init='auto', random_state=42)\nlabels = km.fit_predict(X_scaled)\nprint('Inertia:', km.inertia_)"
                },
                {
                    "tag": "3.2 HIERARCHICAL CLUSTERING",
                    "title": "Agglomerative Trees & Dendrograms",
                    "analogy": "Like building a family tree bottom-up: start with every point alone, merge the two closest neighbors step by step, and slice the tree at any height.",
                    "body": "<p>Unlike k-Means, <strong>Agglomerative Hierarchical Clustering</strong> does not require fixing <code>k</code> upfront. It merges closest clusters using Single, Complete, Average, or <strong>Ward</strong> linkage (which minimizes variance growth) and records every merge in a <strong>Dendrogram</strong>.</p>",
                    "formula": "Slice Dendrogram at height h  →  Number of vertical branches crossed = k",
                    "code": "from sklearn.cluster import AgglomerativeClustering\nhc = AgglomerativeClustering(n_clusters=3, linkage='ward')\nlabels = hc.fit_predict(X_scaled)"
                },
                {
                    "tag": "3.3 CLUSTER VALIDATION",
                    "title": "Elbow Method & Silhouette Score",
                    "analogy": "Elbow spots when adding more groups stops helping; Silhouette measures how cozy each point feels inside its own group vs. the neighbor group.",
                    "body": "<ul><li><strong>Elbow Method:</strong> Plot WCSS Inertia vs. <code>k</code>. WCSS always falls to 0 at <code>k = N</code>, so pick the sharp bend ('elbow').</li><li><strong>Silhouette Score (−1 to +1):</strong> Near <code>+1</code> means tight, well-separated clusters; near <code>0</code> means overlap; negative means likely wrong cluster!</li></ul>",
                    "formula": "s(i) = (bᵢ − aᵢ) / max(aᵢ, bᵢ)   ∈ [−1, +1]",
                    "code": "from sklearn.metrics import silhouette_score\nscore = silhouette_score(X_scaled, km.labels_)\nprint('Silhouette:', round(score, 3))"
                },
                {
                    "tag": "3.4 PCA & CASE STUDIES",
                    "title": "Principal Component Analysis & Customer Segmentation",
                    "analogy": "Rotating a 3D object to find the camera angle whose 2D shadow preserves the most detail—then turning clusters into clear shopper personas.",
                    "body": "<p><strong>PCA</strong> finds orthogonal axes (eigenvectors of the covariance matrix) ordered by variance captured: <strong>PC1</strong> captures maximum spread, <strong>PC2</strong> is perpendicular to PC1. Always standardize before PCA!</p><p>In <strong>Customer Segmentation</strong>, clustering RFM (Recency, Frequency, Monetary) features turns abstract IDs into actionable personas like <em>VIP Loyalists</em> and <em>At-Risk Churners</em>.</p>",
                    "formula": "Σ vₖ = λₖ vₖ   |   Explained Variance Ratio = λₖ / Σⱼ λⱼ",
                    "code": "from sklearn.preprocessing import StandardScaler\nfrom sklearn.decomposition import PCA\nX_2d = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))"
                }
            ],
            "quiz": [
                {
                    "question": "In the Elbow Method, what two quantities are plotted against each other?",
                    "options": ["Accuracy vs. Epoch", "Inertia (WCSS) vs. Number of Clusters (K)", "Precision vs. Recall", "Bias vs. Variance"],
                    "correct": 1,
                    "explanation": "The Elbow curve tracks Within-Cluster Sum of Squares (WCSS) as K increases to locate diminishing returns."
                },
                {
                    "question": "What does a Silhouette Score close to +1.0 indicate?",
                    "options": [
                        "Points are well-matched to their own cluster and far from neighboring clusters",
                        "Clusters overlap completely",
                        "Points are assigned to wrong clusters",
                        "PCA failed"
                    ],
                    "correct": 0,
                    "explanation": "s(i) near +1 means intra-cluster distance aᵢ is tiny compared to nearest-neighbor cluster distance bᵢ."
                },
                {
                    "question": "Which direction does the First Principal Component (PC1) point along?",
                    "options": [
                        "The direction of minimum variance",
                        "The eigenvector with the largest eigenvalue (maximum variance)",
                        "Always parallel to the X₁ axis",
                        "Randomly chosen per run"
                    ],
                    "correct": 1,
                    "explanation": "PC1 captures the single axis with maximum projected variance (largest eigenvalue of the covariance matrix)."
                },
                {
                    "question": "Why should features be standardized before applying PCA or k-Means?",
                    "options": [
                        "To stop large-scale columns (like Salary) from dominating distance and variance calculations",
                        "To turn numbers into text",
                        "To double the dataset size",
                        "Because k-Means ignores 2D points"
                    ],
                    "correct": 0,
                    "explanation": "Unscaled columns with big ranges hijack Euclidean distances and covariance variance."
                }
            ]
        },
        {
            "id": 4,
            "code": "UNIT 04",
            "hours": 10,
            "cos": "CO3, CO4, CO5",
            "title": "Model Evaluation & Data Processing Techniques",
            "subtitle": "Master scaling, categorical encoding, k-fold CV, bias-variance balance, SMOTE for imbalanced classes, Pipelines, and joblib persistence.",
            "simMeta": {
                "panelTitle": "UNIT 04 / SCALING & BIAS-VARIANCE LAB",
                "viewportLabel": "3D FEATURE BOUNDING VOLUME & ERROR SURFACE",
                "legendTitle": "Evaluation Geometry Key",
                "legendBody": "Scaling: Solid Spheres = Samples, Box = Min/Max Extent | Bias-Variance: 3D Valley Surface, Sphere = Complexity Model"
            },
            "topics": [
                "Feature Scaling Techniques: Normalization and Standardization",
                "Encoding Categorical Variables: One-Hot Encoding and Label Encoding",
                "Train-Test Splitting",
                "Cross-validation Techniques (k-fold cross-validation)",
                "Understanding Bias and Variance",
                "Handling Imbalanced Data",
                "Introduction to Pipelines in Scikit-learn",
                "Saving and Loading Models"
            ],
            "lab": {
                "kicker": "Lab Task 4 / Mapped CO3, CO4, CO5",
                "title": "Model Evaluation & Data Processing Lab",
                "items": [
                    "Compare MinMaxScaler [0,1] vs. StandardScaler (z-score) on skewed scales",
                    "Encode nominal & ordinal categories with OneHotEncoder and OrdinalEncoder",
                    "Perform stratified train_test_split and k-fold cross_val_score",
                    "Diagnose Underfitting (High Bias) vs. Overfitting (High Variance) curves",
                    "Handle imbalanced datasets with class_weight='balanced' and SMOTE",
                    "Build a leak-proof Scikit-learn Pipeline and persist it using joblib"
                ]
            },
            "notes": [
                {
                    "tag": "4.1 FEATURE SCALING",
                    "title": "Min-Max Normalization vs. Z-Score Standardization",
                    "analogy": "Measuring one column in kilometers and another in millimeters breaks distance math—scaling puts every feature on a fair ruler.",
                    "body": "<ul><li><strong>MinMaxScaler:</strong> Squeezes values into <code>[0, 1]</code>. Great for bounded inputs, but sensitive to outliers.</li><li><strong>StandardScaler:</strong> Centers mean at <code>0</code> and std dev at <code>1</code>. Preferred default for PCA, SVM, Logistic Regression, and k-NN.</li></ul><p><em>Golden Rule:</em> Fit scalers on <strong>X_train only</strong>, then call <code>.transform(X_test)</code>.</p>",
                    "formula": "MinMax: (x − min)/(max − min)   |   Z-Score: (x − μ) / σ",
                    "code": "from sklearn.preprocessing import StandardScaler\nscaler = StandardScaler()\nX_train_s = scaler.fit_transform(X_train)\nX_test_s = scaler.transform(X_test)"
                },
                {
                    "tag": "4.2 ENCODING & IMBALANCED DATA",
                    "title": "Categorical Encoding & Resampling (SMOTE)",
                    "analogy": "One-Hot gives each city its own Yes/No switch; SMOTE invents realistic minority examples along lines between existing rare points.",
                    "body": "<p>Use <strong>One-Hot Encoding</strong> for unordered nominal categories (cities) so linear models don't assume <code>Tokyo &gt; Paris</code>, and <strong>Ordinal Encoding</strong> for ranked levels (<code>S &lt; M &lt; L</code>).</p><p>For skewed classes (95:5 fraud), use <code>class_weight='balanced'</code> or <strong>SMOTE</strong> inside training folds only.</p>",
                    "formula": "SMOTE: x_new = xᵢ + λ · (x_neighbor − xᵢ),   λ ∈ [0, 1]",
                    "code": "from sklearn.preprocessing import OneHotEncoder\nohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')\nX_cat = ohe.fit_transform(df[['city']])"
                },
                {
                    "tag": "4.3 VALIDATION & BIAS-VARIANCE",
                    "title": "k-Fold Cross-Validation & Error Trade-Off",
                    "analogy": "High Bias is skimming headings (underfits both train & test); High Variance is memorizing practice wording (aces train, fails test).",
                    "body": "<p><strong>k-Fold CV</strong> rotates <code>k</code> validation slices so every row gets evaluated once, yielding a reliable Mean ± Std score. Compare Train vs. Validation error to tune complexity right into the <strong>Bias-Variance sweet spot</strong>.</p>",
                    "formula": "Expected Error = Bias² + Variance + Irreducible Noise",
                    "code": "from sklearn.model_selection import cross_val_score\nscores = cross_val_score(model, X_train, y_train, cv=5)\nprint(f'5-Fold CV: {scores.mean():.3f} ± {scores.std():.3f}')"
                },
                {
                    "tag": "4.4 PIPELINES & PERSISTENCE",
                    "title": "Scikit-learn Pipelines & Saving Models with Joblib",
                    "analogy": "A Pipeline is a sealed factory conveyor belt; joblib saves the entire belt to disk so production APIs reload it in milliseconds.",
                    "body": "<p>Wrapping imputers, scalers, encoders, and estimators inside <code>Pipeline</code> + <code>ColumnTransformer</code> prevents data leakage during CV and lets you save the entire preprocessing+model workflow with <code>joblib.dump()</code>.</p>",
                    "formula": "joblib.dump(full_pipeline, 'model_v1.joblib') → joblib.load('model_v1.joblib')",
                    "code": "import joblib\nfrom sklearn.pipeline import make_pipeline\npipe = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)\njoblib.dump(pipe, 'model_v1.joblib')"
                }
            ],
            "quiz": [
                {
                    "question": "Why should StandardScaler be placed inside a Scikit-learn Pipeline during k-fold cross-validation?",
                    "options": [
                        "To prevent validation-fold statistics from leaking into training scaling parameters",
                        "To double dataset size",
                        "To skip training",
                        "Because joblib refuses unscaled arrays"
                    ],
                    "correct": 0,
                    "explanation": "Pipeline guarantees .fit() runs strictly on the k−1 training folds in every CV iteration."
                },
                {
                    "question": "A model gets 99% training accuracy but only 62% validation accuracy. What is happening?",
                    "options": ["High Bias (Underfitting)", "High Variance (Overfitting)", "Perfect fit", "Zero noise"],
                    "correct": 1,
                    "explanation": "A huge gap between near-perfect training score and poor validation score signals Overfitting (High Variance)."
                },
                {
                    "question": "Which resampling method creates new synthetic minority examples by interpolating between nearest neighbors?",
                    "options": ["Random Undersampling", "Label Encoding", "SMOTE", "MinMaxScaler"],
                    "correct": 2,
                    "explanation": "SMOTE generates synthetic minority samples along line segments connecting neighboring minority points."
                },
                {
                    "question": "Why should you save the entire Pipeline with joblib instead of only saving the final model weights?",
                    "options": [
                        "So new production inputs receive the exact same fitted imputation, encoding, and scaling steps",
                        "Because pickle deletes weights otherwise",
                        "To convert regression into clustering",
                        "Because CSV files cannot be read twice"
                    ],
                    "correct": 0,
                    "explanation": "Without the fitted transformers, raw production inputs won't match the scaled/encoded format the model expects."
                }
            ]
        }
    ],
    "capstone": {
        "code": "CAPSTONE PROJECT / CO4, CO5",
        "title": "Predicting Employee Attrition",
        "description": "Apply the full end-to-end ML pipeline—cleaning, encoding, scaling, cross-validation, and Scikit-learn Pipeline deployment—to predict employee attrition risk on HR analytics data.",
        "steps": [
            "1. Load and understand the IBM HR Attrition dataset (features & class balance)",
            "2. Perform full EDA and handle missing values and statistical outliers",
            "3. Encode categorical variables (One-Hot / Ordinal) and scale numeric features",
            "4. Train multiple models (Logistic Regression, k-NN, Decision Trees)",
            "5. Perform hyperparameter tuning and Stratified k-Fold cross-validation",
            "6. Evaluate final model using Accuracy, ROC-AUC, Precision, Recall, and F1-Score",
            "7. Build a leak-proof Scikit-learn Pipeline + ColumnTransformer",
            "8. Save the trained pipeline with joblib and serve live predictions via FastAPI"
        ]
    }
}
