# Heart KNN Predictor

A lightweight Streamlit demo and training pipeline that uses a K-Nearest Neighbors classifier to predict presence of heart disease from clinical features. This repo includes training code, model artifacts, and a simple UI for inference.

## Files
- `train_and_save_model.py` — training script that produces `knn_heart_model.pkl` and `scaler.pkl`.
- `app.py` — Streamlit application that loads the scaler and model to serve predictions.
- `data-heart.csv` — training dataset (expected schema documented by FEATURES in training script).
- `knn_heart_model.pkl`, `scaler.pkl` — generated model and scaler artifacts (not typically committed).
- `requirements.txt` — Python dependencies.
- `2633850_Mahmudul_Question2.ipynb` — analysis and hyperparameter tuning notebook.

## Quick start
1. Create and activate a virtual environment (recommended).
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Train the model (creates `knn_heart_model.pkl` and `scaler.pkl`):
   ```powershell
   python train_and_save_model.py
   ```
4. Run the Streamlit app:
   ```powershell
   streamlit run app.py
   ```

## Streamlit GUI Interface

The `app.py` Streamlit application provides an interactive web interface for heart disease prediction:

- **Input Fields**: Enter patient clinical data including age, sex, chest pain type, resting blood pressure, cholesterol, and other cardiac indicators.
- **Feature Sliders & Selectors**: Intuitive controls for each of the 13 features used by the model.
- **Real-time Prediction**: Instant prediction output showing the likelihood of heart disease presence.
- **Model Confidence**: Display of prediction confidence and similarity to nearest neighbors.
- **Data Validation**: Built-in checks to ensure input values are within expected ranges.

Once the app is running (after step 4 above), open your browser to `http://localhost:8501` to interact with the interface.

## Configuration & notes
- The training script expects `data-heart.csv` in the repository root and uses the FEATURES list and BEST_K defined at the top of `train_and_save_model.py`.
- If training fails with FileNotFoundError, verify `data-heart.csv` exists and contains the expected columns (see FEATURES in `train_and_save_model.py`).
- To change the K value or feature list, edit the constants at the top of `train_and_save_model.py` and re-run training.
- Model and scaler files are produced by the training script; do not commit large binary artifacts unless desired.

## Model
- Algorithm: K-Nearest Neighbors
- Features: defined in `train_and_save_model.py` (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal)
- Target: `target` column in `data-heart.csv`

## Troubleshooting
- Missing file errors: ensure `data-heart.csv` path is correct.
- Dependency errors: confirm `requirements.txt` is installed in the active environment.
- If Streamlit cannot find model artifacts, re-run the training script.
- Port 8501 already in use: run `streamlit run app.py --server.port 8502` to use a different port.

## License
MIT Licence