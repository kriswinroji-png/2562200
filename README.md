# House Price Predictor
https://house-price-predictor-kriswin.streamlit.app/

A machine learning project that predicts house prices using the California Housing dataset.

## Problem
Given details about an area (median income, house age, number of rooms, location, etc.), predict the median house price.

## Dataset
- California Housing dataset from scikit-learn
- 20,640 rows and 8 features
- Target: `MedHouseVal` (median house value in $100,000s)

## Approach
1. Loaded the dataset and explored its structure
2. Checked for missing values (none found)
3. Visualised the price distribution and feature correlations
4. Split the data into 80% training and 20% testing
5. Trained two models: Linear Regression and Random Forest
6. Compared the models and analysed which features matter most

## Results

| Model | MAE (error) | R² Score |
|---|---|---|
| Linear Regression | (your number) | (your number) |
| Random Forest | (your number) | (your number) |

Random Forest performed better than Linear Regression.

## Key Insights
- Median income has the strongest relationship with house price
- Location (latitude and longitude) is also an important factor

## Tools Used
Python, Pandas, scikit-learn, Matplotlib, Seaborn, Google Colab

## How to Run
1. Open `house_price_predictor.ipynb` in Google Colab
2. Run all cells from top to bottom

## Future Improvements
- Try other models such as XGBoost
- Use a Bangalore house price dataset
- Build a Streamlit web app so users can enter details and get a price prediction
