# Housing Price Prediction ML Application

This project implements a complete machine learning pipeline for predicting California housing prices using three different algorithms: Decision Tree, Random Forest, and XGBoost. It includes a user-friendly Streamlit web interface for making predictions.

## 📁 Project Structure

```
ML_Prog/
├── backend/
│   ├── housing.csv              # California housing dataset
│   ├── data_preprocessor.py     # Data cleaning and preprocessing
│   ├── model_trainer.py         # ML model implementations
│   ├── train_models.py          # Main training script
│   └── models/                  # Trained models (generated after training)
│       ├── decision_tree_model.pkl
│       ├── random_forest_model.pkl
│       ├── xgboost_model.pkl
│       ├── preprocessor.pkl
│       └── model_performance.pkl
|   └── streamlit_app.py 


## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost streamlit joblib matplotlib seaborn
```

### 2. Train the Models

Navigate to the backend directory and run the training script:

```bash
cd backend
python train_models.py
```

This will:
- Load and preprocess the housing data
- Train Decision Tree, Random Forest, and XGBoost models
- Evaluate model performance
- Save trained models to the `models/` directory

### 3. Run the Streamlit App

From the root directory:

```bash
streamlit run frontend/streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

## 📊 Dataset Features

The California housing dataset includes the following features:

1. **longitude**: How far west a house is (higher = farther west)
2. **latitude**: How far north a house is (higher = farther north)  
3. **housing_median_age**: Median age of houses in the block
4. **total_rooms**: Total number of rooms in the block
5. **total_bedrooms**: Total number of bedrooms in the block
6. **population**: Total population in the block
7. **households**: Total number of households in the block
8. **median_income**: Median income (in tens of thousands USD)
9. **ocean_proximity**: Location relative to ocean (categorical)
10. **median_house_value**: Target variable - median house value (USD)

## 🤖 Machine Learning Models

### Decision Tree Regressor
- **Pros**: Easy to interpret, handles non-linear relationships
- **Cons**: Can overfit, sensitive to small data changes
- **Use case**: When interpretability is crucial

### Random Forest Regressor  
- **Pros**: Reduces overfitting, handles missing values well, robust
- **Cons**: Less interpretable than single tree
- **Use case**: Good balance of performance and stability

### XGBoost Regressor
- **Pros**: Often achieves best performance, handles various data types
- **Cons**: More complex, requires parameter tuning
- **Use case**: When maximum accuracy is the priority

## 🔧 Features

### Data Preprocessing
- Automatic handling of missing values
- Feature engineering (rooms per household, bedrooms per room ratio, etc.)
- Categorical encoding for ocean proximity
- Feature scaling using StandardScaler

### Model Training
- Cross-validation and performance evaluation
- Automatic model saving with joblib
- Performance metrics: RMSE, R², MAE
- Feature importance analysis

### Streamlit Interface
- Interactive model selection
- Real-time prediction with input validation
- Model performance comparison
- Feature importance visualization
- Responsive design with helpful tooltips

## 📈 Model Performance

After training, you can compare models using metrics like:
- **R² Score**: Coefficient of determination (higher is better)
- **RMSE**: Root Mean Square Error (lower is better)
- **MAE**: Mean Absolute Error (lower is better)

## 🛠️ Usage Examples

### Making Predictions

1. Open the Streamlit app
2. Select your preferred model from the sidebar
3. Enter housing features in the input fields
4. Click "Predict House Price" to get the estimated value

### Sample Input Values
- Longitude: -122.23
- Latitude: 37.88
- Housing Median Age: 25 years
- Total Rooms: 2000
- Total Bedrooms: 400
- Population: 1000
- Households: 300
- Median Income: 5.0 (tens of thousands USD)
- Ocean Proximity: NEAR BAY

## 🔍 Advanced Features

### Feature Engineering
The preprocessor automatically creates additional features:
- **Rooms per household**: total_rooms / households
- **Bedrooms per room ratio**: total_bedrooms / total_rooms  
- **Population per household**: population / households

### Model Interpretability
- Feature importance rankings for all models
- Interactive visualizations in the Streamlit app
- Performance comparison across different metrics

## 🐛 Troubleshooting

### Common Issues

1. **ImportError**: Make sure all dependencies are installed
2. **FileNotFoundError**: Run the training script before starting the Streamlit app
3. **Memory Issues**: For large datasets, consider reducing model complexity

### Performance Tips

1. **For better accuracy**: Use XGBoost with hyperparameter tuning
2. **For faster predictions**: Use Decision Tree
3. **For robustness**: Use Random Forest

## 📝 License

This project is for educational purposes. The California housing dataset is publicly available.

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

---

**Built with ❤️ using Python, Scikit-learn, XGBoost, and Streamlit**