import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.model_performance = {}
        
    def create_decision_tree(self, random_state=42):
        """Create Decision Tree Regressor"""
        model = DecisionTreeRegressor(
            random_state=random_state,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10
        )
        return model
    
    def create_random_forest(self, random_state=42):
        """Create Random Forest Regressor"""
        model = RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            n_jobs=-1
        )
        return model
    
    def create_xgboost(self, random_state=42):
        """Create XGBoost Regressor"""
        model = XGBRegressor(
            n_estimators=100,
            random_state=random_state,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8
        )
        return model
    
    def train_model(self, model, model_name, X_train, y_train, X_test, y_test):
        """Train a model and evaluate its performance"""
        print(f"\nTraining {model_name}...")
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Calculate metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # Store model and performance
        self.models[model_name] = model
        self.model_performance[model_name] = {
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'train_mae': train_mae,
            'test_mae': test_mae
        }
        
        # Print performance
        print(f"{model_name} Performance:")
        print(f"  Train RMSE: {train_rmse:.2f}")
        print(f"  Test RMSE:  {test_rmse:.2f}")
        print(f"  Train R²:   {train_r2:.4f}")
        print(f"  Test R²:    {test_r2:.4f}")
        print(f"  Train MAE:  {train_mae:.2f}")
        print(f"  Test MAE:   {test_mae:.2f}")
        
        return model
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """Train all three models"""
        print("Starting model training...")
        
        # Decision Tree
        dt_model = self.create_decision_tree()
        self.train_model(dt_model, "Decision Tree", X_train, y_train, X_test, y_test)
        
        # Random Forest
        rf_model = self.create_random_forest()
        self.train_model(rf_model, "Random Forest", X_train, y_train, X_test, y_test)
        
        # XGBoost
        xgb_model = self.create_xgboost()
        self.train_model(xgb_model, "XGBoost", X_train, y_train, X_test, y_test)
        
        print("\nAll models trained successfully!")
        
    def save_models(self, save_dir="models"):
        """Save all trained models"""
        # Create models directory if it doesn't exist
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Save each model
        for model_name, model in self.models.items():
            filename = f"{model_name.lower().replace(' ', '_')}_model.pkl"
            filepath = os.path.join(save_dir, filename)
            joblib.dump(model, filepath)
            print(f"Saved {model_name} to {filepath}")
        
        # Save performance metrics
        performance_filepath = os.path.join(save_dir, "model_performance.pkl")
        joblib.dump(self.model_performance, performance_filepath)
        print(f"Saved performance metrics to {performance_filepath}")
    
    def load_models(self, save_dir="models"):
        """Load saved models"""
        model_files = {
            "Decision Tree": "decision_tree_model.pkl",
            "Random Forest": "random_forest_model.pkl",
            "XGBoost": "xgboost_model.pkl"
        }
        
        for model_name, filename in model_files.items():
            filepath = os.path.join(save_dir, filename)
            if os.path.exists(filepath):
                self.models[model_name] = joblib.load(filepath)
                print(f"Loaded {model_name} from {filepath}")
            else:
                print(f"Model file not found: {filepath}")
        
        # Load performance metrics
        performance_filepath = os.path.join(save_dir, "model_performance.pkl")
        if os.path.exists(performance_filepath):
            self.model_performance = joblib.load(performance_filepath)
            print(f"Loaded performance metrics from {performance_filepath}")
    
    def get_model_comparison(self):
        """Get a comparison of all model performances"""
        if not self.model_performance:
            return None
        
        comparison_df = pd.DataFrame(self.model_performance).T
        comparison_df = comparison_df.round(4)
        return comparison_df
    
    def predict(self, model_name, X):
        """Make predictions using a specific model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
        
        return self.models[model_name].predict(X)
    
    def get_feature_importance(self, model_name, feature_names):
        """Get feature importance for a specific model"""
        if model_name not in self.models:
            return None
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance_df
        
        return None