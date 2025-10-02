import os
import sys
import pandas as pd
import numpy as np
from data_preprocessor import DataPreprocessor
from model_trainer import ModelTrainer

def main():
    """Main training pipeline"""
    print("=" * 60)
    print("Housing Price Prediction - Model Training")
    print("=" * 60)
    
    # Initialize components
    preprocessor = DataPreprocessor()
    trainer = ModelTrainer()
    
    # Load and preprocess data
    print("\n1. Loading data...")
    data = preprocessor.load_data('../housing.csv')
    
    if data is None:
        print("Failed to load data. Exiting.")
        return
    
    print("\n2. Cleaning data...")
    data = preprocessor.clean_data(data)
    
    print("\n3. Feature engineering...")
    data = preprocessor.feature_engineering(data)
    
    print("\n4. Preparing features (using reduced feature set)...")
    X, y = preprocessor.prepare_reduced_features(data, fit_encoders=True)
    
    print("\n5. Splitting data...")
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    print("\n6. Training models...")
    trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    print("\n7. Model Performance Comparison:")
    comparison = trainer.get_model_comparison()
    print(comparison)
    
    print("\n8. Saving models...")
    trainer.save_models()
    
    # Save the preprocessor for later use
    print("\n9. Saving preprocessor...")
    import joblib
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    print("Saved preprocessor to models/preprocessor.pkl")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    
    # Display feature importance for Random Forest (usually most interpretable)
    print("\nFeature Importance (Random Forest):")
    feature_names = X.columns.tolist()
    importance_df = trainer.get_feature_importance("Random Forest", feature_names)
    if importance_df is not None:
        print(importance_df.head(10))
    
    print("\nModels saved in 'models/' directory:")
    print("- decision_tree_model.pkl")
    print("- random_forest_model.pkl") 
    print("- xgboost_model.pkl")
    print("- preprocessor.pkl")
    print("- model_performance.pkl")

if __name__ == "__main__":
    main()