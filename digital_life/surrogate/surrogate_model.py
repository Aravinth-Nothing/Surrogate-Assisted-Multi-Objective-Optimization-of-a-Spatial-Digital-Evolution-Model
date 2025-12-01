"""Surrogate model wrapper for inference."""

import numpy as np
import joblib
import pickle
from pathlib import Path
from typing import Dict, Any, Union


class SurrogateModel:
    """Wrapper class for trained surrogate models.
    
    Supports loading and inference with optional feature preprocessing.
    """
    
    def __init__(self, model, preprocessor=None, feature_names=None, metadata=None):
        """Initialize surrogate model.
        
        Args:
            model: Trained scikit-learn compatible model
            preprocessor: Optional sklearn preprocessor (e.g., StandardScaler)
            feature_names: List of feature column names
            metadata: Dict with model info (name, metrics, etc.)
        """
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names or []
        self.metadata = metadata or {}
    
    def predict(self, features: Union[np.ndarray, list]) -> Union[float, np.ndarray]:
        """Make predictions.
        
        Args:
            features: Feature vector or batch of feature vectors
        
        Returns:
            Predicted population size(s)
        """
        # Ensure numpy array
        X = np.atleast_2d(np.array(features, dtype=np.float32))
        
        # Preprocess if needed
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        
        # Predict
        predictions = self.model.predict(X)
        
        # Return scalar if input was 1D
        if len(predictions) == 1:
            return float(predictions[0])
        return predictions
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'SurrogateModel':
        """Load model from disk.
        
        Args:
            path: Path to .pkl file
        
        Returns:
            SurrogateModel instance
        """
        path = Path(path)
        
        # Try joblib first, fall back to pickle
        try:
            data = joblib.load(path)
        except Exception as e:
            print(f"joblib load failed ({e}), trying pickle...")
            with open(path, 'rb') as f:
                data = pickle.load(f)
        
        # Extract components
        model = data.get('model')
        preprocessor = data.get('preprocessor')
        feature_names = data.get('feature_names', [])
        metadata = data.get('metadata', {})
        
        return cls(model=model, preprocessor=preprocessor, 
                  feature_names=feature_names, metadata=metadata)
    
    def save(self, path: Union[str, Path]):
        """Save model to disk.
        
        Args:
            path: Path to save .pkl file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'model': self.model,
            'preprocessor': self.preprocessor,
            'feature_names': self.feature_names,
            'metadata': self.metadata,
        }
        
        joblib.dump(data, path)
        print(f"Model saved to {path}")
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            **self.metadata,
            'has_preprocessor': self.preprocessor is not None,
            'n_features': len(self.feature_names),
            'feature_names': self.feature_names,
        }


if __name__ == "__main__":
    print("SurrogateModel class test")
