# PhytoEcho AI — Data Mining Subject Presentation Guide
**Department Of Computer Science | University Of Narowal**
*Complete KDD / CRISP-DM Project Outline, Speaker Notes & Viva Q&A*

---

## 1. Quick Project Overview (Elevator Pitch)
**Title:** *PhytoEcho AI: Knowledge Discovery & Bio-Acoustic Data Mining for Early Plant Stress Detection*

Plants emit micro-acoustic vibrations (xylem cavitation clicks, thermal bursts, chewing oscillations, and physical shock spikes) before visible wilting occurs. This project converts **21,075 raw plant audio files** (`6,562` curated recordings) into a structured **6,000 × 22 numeric dataset** and executes the **complete Knowledge Discovery in Databases (KDD / CRISP-DM) pipeline**—including data quality auditing, preprocessing, correlation & feature selection, PCA, 6 supervised classifiers, unsupervised clustering, Apriori association rule mining, and Isolation Forest anomaly detection.

---

## 2. Live Web App Navigation During Presentation
* **Start on Login (`/`):** Clean institutional header (Department Of Computer Science, University Of Narowal). Sign in with your account or click **Continue as Guest**.
* **Show Data Mining Lab (`/data-mining`):** Use the **← / → arrow keys** on your keyboard to walk through all **7 interactive KDD stages** like a live presentation deck!
* **Switch to Live Analyzer (`/dashboard`):** Demonstrate uploading a plant `.wav` file, playing a sample preset, watching the **Bio-Acoustic Relevance Gate** reject non-plant audio, and inspecting cavitation clicks & spectrogram heatmap.
* **Exports:** Click **CSV** (downloads structured feature matrix for Weka/Orange/Excel/R), **JSON** (full computed analytics), or **PDF** (clean printable summary).

---

## 3. Slide-by-Slide Outline (12 Slides • ~12 Minutes)

### Slide 1 — Title Slide
- **Title:** PhytoEcho AI: Bio-Acoustic Data Mining for Plant Health Assessment
- **Subtitle:** End-to-End KDD Pipeline on Plant Stem Vibrations
- **Institution:** Department Of Computer Science, University Of Narowal

### Slide 2 — Problem Statement & Objective
- Traditional plant stress detection relies on visual wilting (too late) or destructive lab tests.
- **Data Mining Goal:** Mine hidden acoustic patterns across 5 balanced plant states (**Healthy, Drought, Heat, Pest, Injury**) to discover:
  1. Which acoustic descriptors drive plant stress? *(Feature Selection & PCA)*
  2. Can we classify plant health accurately? *(Classification & CART Rules)*
  3. Do natural clusters emerge without labels? *(K-Means & Hierarchical Clustering)*
  4. What IF–THEN acoustic rules associate with each stress? *(Apriori)*
  5. Which recordings are extreme outliers? *(Isolation Forest)*

### Slide 3 — Data Selection & Warehouse Construction *(Lab Stage 1)*
- **Raw Corpus:** 21,075 total audio files (21,074 `.wav` + 1 `.aac`); 6,562 curated botanical recordings.
- **Structured Feature Matrix:** **6,000 records × 22 numeric attributes** (132,000 cells).
- **Target Balance:** Exact **1,200 records per class (20.0% each)** — zero class imbalance bias.
- **6 Signal Domains:** Time-Domain (5), Statistical (2), Spectral (3), Frequency Bands (5), Cavitation Impulse (4), Temporal Burst (3).
- **Quality Audit:** `0` NaNs, `0` Infs, `0` duplicate rows, `0` zero-variance features (**100.0% quality score**).

### Slide 4 — Preprocessing & Exploratory Data Analysis *(Lab Stage 2)*
- Audio standardization: Mono downmix, 22,050 Hz resampling, DC offset removal, 5.0 s framing.
- **Scale disparity:** `rms_energy ~ 0.05` vs `spectral_centroid ~ 4,000 Hz`.
- Applied **Z-score Standardization (μ=0, σ=1)** *inside* CV folds (preventing data leakage!).
- Outlier diagnostics: IQR (`1.5×IQR` fence) & Z-score (`|z| > 3`) counts computed across all 22 attributes.
- **Live Demo:** Toggle `Raw` → `Z-Score` → `Min-Max` in the Data Transformation Preview table.

### Slide 5 — Correlation, Collinearity & Feature Selection *(Lab Stage 3)*
- **Key Redundancy Finding:** `13` feature pairs have `|r| ≥ 0.85`!
  - `click_count` ↔ `clicks_per_sec` has **`r = 1.000`** (all clips standardized to 5.0 s).
  - `crest_factor` ↔ `waveform_kurtosis` has **`r = 0.981`**.
- **Multi-Method Feature Selection Consensus (RF Gini + ANOVA F + Mutual Info):**
  1. `burst_temporal_ratio` (composite **93.9**, RF Gini **14.25%**)
  2. `waveform_kurtosis` (**52.2**)
  3. `frame_energy_variance` (**51.4**, RF Gini **7.63%**)
  4. `energy_high_6500hz` (**47.4**)
  5. `crest_factor` (**46.1**)
  6. `ici_mean` (**45.5**)

### Slide 6 — Dimensionality Reduction (PCA) *(Lab Stage 3)*
- **PC1:** `33.73%` variance | **PC2:** `18.49%` variance (**`52.22%`** captured in 2D!).
- **90% variance** retained in just **7 PCs** (68% reduction from 22 features).
- **95% variance** retained in just **9 PCs** (59% reduction).

### Slide 7 — Classification Benchmark (6 Algorithms, 5-Fold Stratified CV) *(Lab Stage 4)*
| Classifier | 5-Fold CV Accuracy | Macro F1 | Time | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest (Deployed)** | **87.77% (±0.72%)** | **87.72%** | 5.72s | Regularized (`depth=4, min_leaf=25`) |
| K-Nearest Neighbors (k=7) | 86.70% (±1.04%) | 86.63% | 0.30s | Distance-weighted lazy learner |
| Logistic Regression | 84.10% (±0.50%) | 84.16% | 1.89s | Multinomial linear L2 |
| SVM (RBF Kernel) | 83.42% (±1.06%) | 83.50% | 5.61s | Max-margin kernel |
| Decision Tree (CART, depth=6) | 77.85% (±0.70%) | 77.92% | 0.49s | High interpretability |
| Gaussian Naive Bayes | 61.00% (±0.89%) | 61.13% | 0.10s | Violated independence (`r=1.0`!) |

* **One-vs-Rest ROC AUC (Deployed RF):** Heat `1.000`, Pest `1.000`, Healthy `0.972`, Injury `0.972`, Drought `0.965`.
* **Speaker Point:** Notice why **Gaussian Naive Bayes scored lowest (61.0%)** — strong collinearity between frequency/impulse features violates Naive Bayes' conditional independence assumption!

### Slide 8 — Interpretable Decision Tree Rules (CART, Depth=4) *(Lab Stage 4)*
- `IF burst_temporal_ratio > 0.756 AND spectral_centroid > 4196.677` → **Heat** (`1,198` rows, **100.0%** purity)
- `IF burst_temporal_ratio <= 0.756 AND click_count > 39.500 AND energy_ultra_hz > 0.009 AND rms_energy > 0.065` → **Pest** (`1,012` rows, **100.0%** purity)
- `IF burst_temporal_ratio <= 0.756 AND click_count <= 39.500 AND waveform_kurtosis > 250.495 AND rms_energy > 0.012` → **Drought** (`400` rows, **100.0%** purity)
- `IF burst_temporal_ratio <= 0.756 AND click_count <= 39.500 AND waveform_kurtosis <= 250.495 AND waveform_kurtosis > -0.228` → **Injury** (`360` rows, **100.0%** purity)

### Slide 9 — Unsupervised Clustering Analysis *(Lab Stage 5)*
- **K-Means (k=5, n=6,000):** Silhouette `0.4958`, ARI `0.1907`, NMI `0.4101`, Purity **`43.8%`**.
- **Hierarchical Ward (k=5, n=1,000):** Silhouette `0.4811`, ARI `0.2079`, Purity **`46.8%`**.
- **Key Insight:** Unsupervised clusters cleanly find distinct acoustic energy regimes, while supervised labels distinguish subtle overlapping stress traits (Drought vs Healthy vs Injury) — proving why supervised learning adds value!
- **Live Demo:** Toggle the 2D PCA scatter plot between **True Class**, **K-Means**, and **Anomalies**.

### Slide 10 — Association Rule Mining (Apriori) *(Lab Stage 6)*
- Discretized top non-redundant features into quantile bins (`Low / Med / High`).
- Dropped `clicks_per_sec` (`r = 1.0` with `click_count`) to prevent duplicate rules.
- Mined **836 frequent itemsets**, **43 class rules**, and **578 feature rules** (`min_sup=6%`, `min_conf=65%`, `min_lift=1.25`).
- Top discovered rules:
  - `Crest=Med & FrameVar=High → Class=Heat` (Sup `11.8%`, Conf **`100.0%`**, Lift **`5.00×`**)
  - `HighBand=Low & ICI_Mean=Low → Class=Heat` (Sup `10.48%`, Conf **`100.0%`**, Lift **`5.00×`**)
  - `Clicks=High & UltraBand=High → Class=Pest` (Sup `7.27%`, Conf **`98.2%`**, Lift **`4.91×`**)
  - `FrameVar=Med & ICI_Mean=Low → Class=Healthy` (Sup `7.20%`, Conf **`93.1%`**, Lift **`4.66×`**)

### Slide 11 — Anomaly & Outlier Detection (Isolation Forest) *(Lab Stage 7)*
- `120` trees, `contamination=5%` → **`300` anomalies flagged** out of `6,000` records.
- **Per-Class Anomaly Rates:**
  - **Injury:** `229` anomalies (**`19.08%`**) — sudden mechanical shock spikes produce extreme z-score tails!
  - **Drought:** `44` (`3.67%`)
  - **Pest:** `27` (`2.25%`)
  - **Healthy & Heat:** `0` (`0.0%`)

### Slide 12 — Live System Demo, Limitations & Conclusion
- Live analyzer (`/dashboard`) with **Bio-Acoustic Relevance Gate** rejecting speech/noise/silence/clipping.
- Scientific honesty: Screening tool — field deployment requires contact piezoelectric/ultrasonic sensors & validation against soil tensiometers / porometers.
- **Future Work:** Feature pruning of collinear pairs, SMOTE/imbalanced field data handling, CNN on full Mel-spectrograms, and real-time IoT greenhouse streaming.

---

## 4. Expected Viva / Professor Q&A

**Q1: Why did you include Apriori if your data is numeric audio?**
> Apriori requires categorical/transactional items, so we applied **quantile discretization (Low/Med/High)** to the top 8 non-redundant acoustic attributes (`clicks_per_sec` removed due to `r = 1.0` collinearity). This produces human-interpretable association rules (e.g. `Clicks=High & UltraBand=High → Class=Pest`, Lift `4.91×`).

**Q2: Why is Gaussian Naive Bayes only 61% while Random Forest is 87.77%?**
> Naive Bayes assumes features are conditionally independent given the class. Our correlation matrix proves **13 feature pairs have |r| ≥ 0.85** (e.g. `click_count` ↔ `clicks_per_sec` = `1.0`, `crest_factor` ↔ `kurtosis` = `0.981`). Tree ensembles naturally handle collinear, nonlinear features without independence assumptions.

**Q3: How did you prevent data leakage during cross-validation?**
> Every classifier runs inside a `scikit-learn Pipeline([("scaler", StandardScaler()), ("clf", ...)])` so scaling parameters (μ, σ) are fit **strictly on the training fold** and applied to the validation fold.

**Q4: Why is `Injury` responsible for 19.08% of all anomalies in Isolation Forest?**
> Physical stem trauma generates sudden high-energy shock spikes with extreme `crest_factor` and `waveform_kurtosis` values (`z > +5`), naturally isolating those records in fewer random splits than smooth healthy or cyclical heat signals.

**Q5: Why is `K-Means` purity (43.8%) lower than Random Forest accuracy (87.77%)?**
> K-Means is **unsupervised** and relies on Euclidean distance across all 22 standardized features equally — dominated by overall energy/spectral spread — whereas Random Forest uses class labels to weight the most discriminative features (like `burst_temporal_ratio`).

---
*All metrics in this guide are generated directly from `demo/models/data_mining_report.json` by running `python demo/data_mining.py`.*
