# House Price Prediction using a Feedforward Neural Network (FNN)

## Description

This project predicts house sale prices in King County, USA (the Seattle area) using a regression model built with a Feedforward Neural Network (FNN) in TensorFlow/Keras. The dataset contains 21,613 home sales between May 2014 and May 2015, with 21 columns describing each property: size, rooms, grade, condition, view, location and more.

The notebook walks through the full workflow: data cleaning, feature scaling, building two FNN architectures, training, and comparing them using R² score.

## Project Structure

```
.
├── Regression_Using_HousePrice.ipynb   # Main notebook
├── kc_house_data.csv                   # Dataset
└── README.md
```

## Dataset

**File:** `kc_house_data.csv` (21,613 rows × 21 columns)

| Column | Description |
|---|---|
| `id` | Unique ID for each home sold |
| `date` | Date of the home sale |
| `price` | Sale price (**target variable**) |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms (.5 = toilet but no shower) |
| `sqft_living` | Interior living space (sq ft) |
| `sqft_lot` | Land space (sq ft) |
| `floors` | Number of floors |
| `waterfront` | 1 if the property overlooks the waterfront, else 0 |
| `view` | View quality index (0–4) |
| `condition` | Condition index (1–5) |
| `grade` | Construction and design quality index (1–13) |
| `sqft_above` | Interior space above ground level |
| `sqft_basement` | Interior space below ground level |
| `yr_built` | Year the house was built |
| `yr_renovated` | Year of last renovation |
| `zipcode` | Zipcode area |
| `lat`, `long` | Latitude and longitude |
| `sqft_living15` | Living space of the nearest 15 neighbors |
| `sqft_lot15` | Lot size of the nearest 15 neighbors |

## Methodology

1. **Data loading and inspection**: shape, data types, null values.
2. **Data cleaning**
   - Dropped `id`, `date`, `zipcode` and `yr_renovated`.
   - Converted `bathrooms` and `floors` to integers.
   - Removed duplicate rows.
3. **Feature / target split**: `price` is the target and the remaining 16 columns are features.
4. **Scaling**: features standardized with `StandardScaler`.
5. **Train/test split**: 75% training, 25% testing (`random_state=42`).
6. **Model building** (Keras `Sequential`, ReLU activations, linear output):

   | Model | Architecture |
   |---|---|
   | Model 1 | Dense(100) → 50 → 50 → 50 → Dense(1) |
   | Model 2 | Dense(100) → 50 → 50 → 50 → 150 → Dense(1) |

7. **Training**: loss is Mean Squared Error, 100 epochs, tracking the R² metric.
8. **Evaluation**: `model.evaluate` and `sklearn.metrics.r2_score` on the test set.

## Requirements

- Python 3.9+
- numpy
- pandas
- scikit-learn
- tensorflow

```bash
pip install numpy pandas scikit-learn tensorflow jupyter
```

## How to Run

1. Clone or download this repository.
2. Keep `kc_house_data.csv` in the same folder as the notebook.
3. Launch Jupyter:
   ```bash
   jupyter notebook Regression_Using_HousePrice.ipynb
   ```
4. Run all cells from top to bottom.

## Results

Run the notebook to see the R² score for each model on the test set, then add them here:

| Model | Test R² |
|---|---|
| Model 1 (4 hidden layers) | 0.88 |
| Model 2 (5 hidden layers) | 0.89 |


## Dataset Source

King County House Sales dataset (commonly available on Kaggle).
