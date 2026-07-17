# Actuarial Pricing & Machine Learning Engine (Auto Insurance)

## Project Context
This project was carried out as part of my engineering studies at **Télécom SudParis** to explore the intersection between traditional actuarial science (Non-Life) and modern Data Science. The objective is to design an auto insurance claim frequency prediction model by comparing the classic statistical approach with state-of-the-art supervised learning algorithms.

---

## Dataset: freMTPL2freq
The project relies on the benchmark dataset in French actuarial science: **freMTPL2freq** (available on Kaggle). It contains **678,013 third-party liability auto insurance policies** observed over one year.

### Main features:
* `ClaimNb`: Number of claims reported during the exposure period (Target variable).
* `Exposure`: Policy exposure duration in years (between 0 and 1).
* `DrivAge`: Age of the driver.
* `VehAge`: Age of the vehicle.
* `VehPower`: Fiscal horsepower of the vehicle.
* `Density`: Population density of the policyholder's municipality.
* `VehGas`: Fuel type (Diesel / Gasoline).

---

## Data Processing Pipeline

### 1. Exploratory Data Analysis & Cleaning (Data Cleaning)
Initial inspection via detailed descriptive analysis revealed several major structural anomalies inherent to real-world databases, which I cleaned to prevent any bias or overfitting:
* **Exposure (`Exposure`)**: Capped at `1.0` (the maximum observation duration of a policy per year) and floored at `0.01` to stabilize calculations.
* **Number of claims (`ClaimNb`)**: Capped at `4` to smooth the impact of corporate fleets or extreme values that are unrepresentative of a standard individual profile.
* **Ages (`DrivAge` & `VehAge`)**: Pruning of outliers (centenarians) by setting a cap of 90 years for drivers and 25 years for vehicles.

### 2. Feature Engineering & Mathematical Preparation
* **Skewed distribution**: Applied a logarithmic transformation to the `Density` variable (`LogDensity`) to normalize its highly spread geometric distribution.
* **Categorical Variables**: Binary encoding via `OneHotEncoder` for the `VehGas` variable, dropping the first modality (`drop='first'`) to avoid multicollinearity in the linear model.
* **Exposure time management (Offset)**: For the statistical model, introduced the `LogExposure` variable as an **Offset** (constant term without a coefficient) to model a strict annual frequency while adjusting the risk pro rata to the time the policyholder spent in the portfolio.

---

## Modeling & Confrontation

The project confronts two mathematical paradigms on a rigorously isolated test set (80% train / 20% test):

1.  **The Traditional Actuarial Approach: Poisson GLM**
    * Generalized Linear Model (GLM) with a Poisson distribution and a logarithmic link function.
    * Tool used: `statsmodels`.
2.  **The Modern Data Science Approach: Gradient Boosting (GBM)**
    * Iterative decision tree algorithm optimized for Poisson distributions (`HistGradientBoostingRegressor`).
    * Tool used: `scikit-learn` (using the raw exposure as `sample_weight`).

---

## Results & Comparative Analysis

Model evaluation is performed on the test set using the industry benchmark metric: the **Mean Poisson Deviance** (a lower value indicates a better fit to the actual risk).

| Model | Poisson Deviance (on Test) | Regulatory Status | Explainability |
| :--- | :--- | :--- | :--- |
| **Poisson GLM (Traditional)** | `0.66803` | ACPR Compliant | High (Direct coefficients) |
| **Gradient Boosting (Machine Learning)** | `0.59964` | Complex to validate | Black box (Complex interactions) |

### AI Performance Gain: +10.24 %

### Business Interpretations (Actuarial Analysis):
* **Variable significance**: All selected variables showed a highly statistically significant p-value (P > |z| = 0.000).
* **The fuel paradox (`VehGas_Regular`)**: The GLM revealed a positive coefficient of `+0.0881` for gasoline vehicles (meaning a risk 9% higher than Diesel). This is explained by the intense urban use of gasoline city cars (generating a high frequency of minor claims), whereas Diesel cars go on long road or highway trips, which are statistically much safer.
* **Interpretability vs. Performance Trade-off**: The massive **10.24%** gain of Gradient Boosting is explained by its ability to natively capture non-linear interactions (e.g., the multiplier effect of a young driver in a high-power vehicle). In production, a modern actuary will use the GBM as a benchmark estimator to detect segments inaccurately priced by the traditional GLM.

---

## How to run the project

### 1. Prerequisites and Installation
Clone the repository to your local machine, then install the required libraries for data analysis and Machine Learning:

```bash
git clone https://github.com/YOUR_USERNAME/auto-insurance-pricing-engine.git
cd auto-insurance-pricing-engine
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```

### 2. Data Retrieval (Required Step)
To comply with versioning best practices (Git) and avoid overloading the repository, the initial dataset is not included. You must download it manually before running the script.

1. Create a folder named `data` at the root of the project.
2. Download the **freMTPL2freq** benchmark dataset (CSV format) via [OpenML](https://www.openml.org/) or [Kaggle](https://www.kaggle.com/).
3. Place the downloaded file directly into the `data/` folder and name it `freMTPL2freq.csv`.

Your local directory structure should look like this:
```text
auto-insurance-pricing-engine/
├── data/
│   └── freMTPL2freq.csv
├── main.py
└── README.md
```

### 3. Running the Analysis
Once the data is in place, run the main script. This will handle the cleaning, display exploratory charts, and then train and compare the models (GLM vs GBM).

```bash
python main.py
```
