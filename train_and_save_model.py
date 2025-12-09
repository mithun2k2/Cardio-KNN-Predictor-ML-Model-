import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import joblib
import warnings

# Suppress K-Nearest Neighbors warnings
warnings.filterwarnings('ignore', category=UserWarning)

# --- Configuration ---
DATA_FILE = 'data-heart.csv'
MODEL_FILE = 'knn_heart_model.pkl'
SCALER_FILE = 'scaler.pkl'
BEST_K = 22 # Optimal K value found in the notebook
FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

def train_and_save_model():
    """Trains the KNN model and saves both the model and the scaler."""
    try:
        # 1. Load Data
        df = pd.read_csv(DATA_FILE)

        # Assuming the target column is the last one (as in most standard datasets)
        X = df[FEATURES]
        y = df['target'] # Target column assumed to be 'target' for classification

        # 2. Split Data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 3. Fit and Save Scaler (Crucial for KNN deployment)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        joblib.dump(scaler, SCALER_FILE)
        print(f"StandardScaler saved to {SCALER_FILE}")

        # 4. Train Model
        knn_classifier = KNeighborsClassifier(n_neighbors=BEST_K)
        knn_classifier.fit(X_train_scaled, y_train)

        # 5. Save Model
        joblib.dump(knn_classifier, MODEL_FILE)
        print(f"Trained KNN Model saved to {MODEL_FILE}")

        # (Optional) Print performance metrics
        X_test_scaled = scaler.transform(X_test)
        accuracy = knn_classifier.score(X_test_scaled, y_test)
        print(f"Model Accuracy on Test Set: {accuracy:.4f}")

    except FileNotFoundError:
        print(f"Error: The file '{DATA_FILE}' was not found. Please ensure it is in the directory.")
    except Exception as e:
        print(f"An error occurred during training: {e}")

if __name__ == '__main__':
    train_and_save_model()