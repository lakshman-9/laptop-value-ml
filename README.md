# Laptop Value Estimator (Classical ML)

## Business problem
A buyer or marketplace operator wants a reference price from laptop specifications. The app estimates prices in euros using a historical public catalog; it does not quote current listings.

## Method
`model.py` parses display density, processor, RAM, storage, GPU, weight and other catalog fields. An 80/20 seeded split isolates the holdout. Five-fold cross-validation on the training portion compares a median baseline, Random Forest and Extra Trees. The lower-MAE ensemble is fit on all training rows and evaluated once on the holdout. All models are classical scikit-learn estimators. There is no neural network.

## Data
The 1,303-row laptop catalog comes from [this public source](https://github.com/arigourumsah/Laptop_Price_Prediction/blob/main/data/raw/laptop_price.csv). The source reports historical prices in euros. We remove duplicate specification/price rows and exclude the product identifier and high-cardinality product name from training. The dataset does not establish current market prices or broad coverage across all brands.

## Current measured result
Random Forest won the training cross-validation comparison. On 255 held-out laptops, MAE is **€180.97**, RMSE **€274.96**, and R² **0.8477**. The five-fold training MAE was **€191.84**, compared with **€527.79** for a median baseline.

## Run
From this folder, use `python model.py`, then `streamlit run app.py`. The trained pipeline and measured metrics are in `models/`. On D:, `Run_Demo.ps1` uses the shared existing Python environment to avoid duplicating a large environment.

## Files
- `model.py`: feature parsing, cross-validation, training, held-out evaluation
- `app.py`: specification form and estimate
- `Laptop_Value_Pipeline.html`: technical flow
- `presentation/output/Laptop_Value_Estimator.pptx`: final project presentation

## Next validation
Review a separate newer set of listings with known sale prices. This historical sample cannot validate current price accuracy.

The source repository does not state a data redistribution license, so the CSV stays local and is excluded from Git. Run `python download_data.py` to retrieve the cited source file before retraining; the script verifies its SHA-256 hash. The fitted model and evaluation report are included in `models/`.
