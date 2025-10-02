import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def load_data(self, filepath):
        """Load the housing dataset"""
        try:
            data = pd.read_csv(filepath)
            print(f"Data loaded successfully. Shape: {data.shape}")
            return data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def clean_data(self, df):
        """Clean the dataset by handling missing values"""
        print("Cleaning data...")
        
        print("Missing values per column:")
        print(df.isnull().sum())
        
        if df['total_bedrooms'].isnull().sum() > 0:
            
            median_bedrooms = df['total_bedrooms'].median()
            df['total_bedrooms'].fillna(median_bedrooms, inplace=True)
            print(f"Filled {df['total_bedrooms'].isnull().sum()} missing bedroom values with median: {median_bedrooms}")
        
        df = df.dropna()
        print(f"Final dataset shape after cleaning: {df.shape}")
        
        return df
    
    def feature_engineering(self, df):
        """Create additional features that might be useful"""
        # Create rooms per household
        df['rooms_per_household'] = df['total_rooms'] / df['households']
        
        # Create bedrooms per room ratio
        df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
        
        # Create population per household
        df['population_per_household'] = df['population'] / df['households']
        
        print("Feature engineering completed. Added 3 new features.")
        return df
    
    def prepare_features(self, df, fit_encoders=True):
        """Prepare features for training"""
        # Separate features and target
        X = df.drop('median_house_value', axis=1)
        y = df['median_house_value']
        
        # Handle categorical variable (ocean_proximity)
        if fit_encoders:
            X['ocean_proximity_encoded'] = self.label_encoder.fit_transform(X['ocean_proximity'])
        else:
            X['ocean_proximity_encoded'] = self.label_encoder.transform(X['ocean_proximity'])
        
        # Drop original categorical column
        X = X.drop('ocean_proximity', axis=1)
        
        # Scale numerical features
        if fit_encoders:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Preprocessor must be fitted before transforming new data")
            X_scaled = self.scaler.transform(X)
        
        # Convert back to DataFrame with column names
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        return X_scaled, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set shape: {X_train.shape}")
        print(f"Testing set shape: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def prepare_reduced_features(self, df, fit_encoders=True):
        """Prepare features using only the most important ones for simplified interface"""
        # Separate features and target
        X = df.drop('median_house_value', axis=1)
        y = df['median_house_value']
        
        # Handle categorical variable (ocean_proximity)
        if fit_encoders:
            X['ocean_proximity_encoded'] = self.label_encoder.fit_transform(X['ocean_proximity'])
        else:
            X['ocean_proximity_encoded'] = self.label_encoder.transform(X['ocean_proximity'])
        
        # Drop original categorical column
        X = X.drop('ocean_proximity', axis=1)
        
        # Select only the most important features
        important_features = [
            'longitude', 'latitude', 'housing_median_age', 'median_income',
            'rooms_per_household', 'bedrooms_per_room', 'population_per_household',
            'ocean_proximity_encoded'
        ]
        
        X_reduced = X[important_features]
        
        if fit_encoders:
            X_scaled = self.scaler.fit_transform(X_reduced)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Preprocessor must be fitted before transforming new data")
            X_scaled = self.scaler.transform(X_reduced)
        
        X_scaled = pd.DataFrame(X_scaled, columns=X_reduced.columns, index=X_reduced.index)
        
        return X_scaled, y
    
    def get_ocean_proximity_categories(self):
        """Get the categories for ocean proximity"""
        if hasattr(self.label_encoder, 'classes_'):
            return list(self.label_encoder.classes_)
        return None
    
    def preprocess_single_prediction(self, input_data):
        """Preprocess a single data point for prediction using reduced feature set"""
        # Convert input to DataFrame
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data.copy()
        
        # Encode ocean proximity
        df['ocean_proximity_encoded'] = self.label_encoder.transform(df['ocean_proximity'])
        
        # Drop original categorical column
        df = df.drop('ocean_proximity', axis=1)
        
        # Use only the important features (should match training)
        important_features = [
            'longitude', 'latitude', 'housing_median_age', 'median_income',
            'rooms_per_household', 'bedrooms_per_room', 'population_per_household',
            'ocean_proximity_encoded'
        ]
        
        # Select only important features
        df_reduced = df[important_features]
        
        # Scale features
        df_scaled = self.scaler.transform(df_reduced)
        
        return df_scaled