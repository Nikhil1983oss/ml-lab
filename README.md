# Atelier ML — Interactive 3D Machine Learning Workbench

An interactive **Python FastAPI + Scikit-learn** backend paired with a **Three.js 3D WebGL** frontend for teaching and experimenting with core Machine Learning concepts (**ETMLML305**).

---

## Features

### 1. Four Interactive 3D Modules + Guided Lab Missions
- **Module 01 — Foundations of Machine Learning**
  - Synthetic dataset generator with **1.5×IQR Outlier Filtering**, **Mean/Median Imputation**, and feature noise control.
  - **CSV Upload Explorer**: upload any CSV (up to 200 rows), pick any 3 numeric columns, and clean missing cells/outliers live in 3D.
- **Module 02 — Supervised Learning**
  - **Linear Regression (OLS)**: manually adjust plane weights (`w1`, `w2`, `b`), inspect residuals, or auto-fit with Scikit-learn.
  - **k-Nearest Neighbors (k-NN)**: move the 3D query point and tune `k` to observe neighbor rays and cross-validated accuracy.
  - **Logistic Regression**: slide the probability threshold over a 3D Sigmoid decision surface.
- **Module 03 — Unsupervised Learning**
  - **k-Means Clustering**: step through iterations, watch centroids converge, and inspect the live Elbow Curve and Silhouette Score.
  - **PCA Dimensionality Reduction**: smoothly morph (`α` from `0%` to `100%`) onto the top 2 Principal Components.
  - **Ward Hierarchical Clustering**: tune `K` with a live SVG Dendrogram cut-line.
  - **Customer Segmentation 3D Case Study**: cluster 100 retail RFM customers (`Annual Income`, `Spending Score`, `Recency`) into actionable business personas.
- **Module 04 — Feature Engineering & Validation**
  - **Feature Scaling**: compare Raw vs MinMax vs StandardScaler bounding boxes in 3D.
  - **Bias-Variance Tradeoff**: sweep polynomial complexity across a 3D k-Fold CV error surface.
  - **Imbalanced Classification (90:10)**: compare Raw skew, SMOTE synthetic interpolation, and Class Weights.
  - **Encoding & Pipeline Leak Simulator**: inspect One-Hot (`k`), `drop='first'`, and Ordinal Label encoding matrices, and compare a safe `sklearn.Pipeline` against a leaky pre-split workflow.

### 2. Study Guide, Code Sandbox, Exam Mode, Capstone & Lab Report
- **Study Guide & Live Code Sandbox**: run Python / Scikit-learn snippets directly against `/api/run-snippet`.
- **Exam Mode**: timed practice assessment across curriculum units.
- **Employee Attrition Capstone**: interactive predictor (`/api/capstone/predict`) plus downloadable `attrition_pipeline_v1.joblib` model export (`/api/capstone/export`).
- **Printable Lab Report**: one-click progress summary and `window.print()` / Save PDF export.
- **Theme & Live Clock**: pure Black default theme with Light Mode toggle and live header clock.

---

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic, NumPy, Scikit-learn
- **Frontend:** Vanilla HTML5 / CSS3 / JavaScript, Three.js (`r128`)
- **Deployment:** Vercel Serverless Python (`api/index.py` + `vercel.json`)

---

## Project Structure

```text
ml-lab-fastapi/
├── api/
│   └── index.py               # Vercel serverless entrypoint (imports FastAPI app)
├── backend/
│   ├── __init__.py
│   ├── curriculum_data.py     # Unit modules, study guides, quizzes, capstone metadata
│   ├── main.py                # FastAPI routes, static file serving, progress store
│   └── ml_engine.py           # Scikit-learn simulations, snippet runner, capstone export
├── frontend/
│   ├── index.html             # Single-page workbench shell
│   ├── styles.css             # Dark/Light themes, Tech-Blue 3D HUD, print styles
│   └── app.js                 # Three.js scenes, mission logic, API client, views
├── .gitignore                 # Excludes node_modules/, .venv/, __pycache__/, progress_store.json
├── requirements.txt           # Python dependencies
├── run.ps1                    # Windows PowerShell local launch helper
├── vercel.json                # Vercel routing & serverless bundle config
└── README.md
```

---

## Run Locally (Windows PowerShell)

1. **Create and activate a virtual environment (if not already present):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Start the FastAPI server:**
   ```powershell
   .\run.ps1
   ```
   Or manually:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
   ```

3. Open `http://127.0.0.1:8000` in your browser.

---

## Deploying to GitHub & Vercel

1. **Push clean source files to GitHub** (`node_modules/` and `.venv/` are ignored by `.gitignore`):
   ```powershell
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push -u origin main
   ```

2. **Deploy on Vercel:**
   - Import the GitHub repo on [vercel.com/new](https://vercel.com/new) (Framework Preset: **Other**), or run:
     ```powershell
     npx vercel login
     npx vercel --prod
     ```
   - On Vercel, `api/index.py` serves all routes via `vercel.json`, and progress persistence automatically falls back to `/tmp/ml_lab_progress_store.json` alongside browser `localStorage`.
