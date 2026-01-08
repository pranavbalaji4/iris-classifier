In this project, I trained a multiclass logistic regression model on the Iris dataset with the goal of understanding not only whether the model could correctly classify flower species, but also how it arrived at those decisions. The model was trained using four numerical features describing sepal and petal measurements and evaluated with a standard train–test split. As expected for a small and well-structured dataset, the classifier achieved perfect accuracy on the test set. Rather than treating this result as the main achievement, I viewed it as confirmation that the data pipeline, model setup, and training process were functioning correctly.

After confirming performance, I shifted focus toward interpretability. Because multiclass logistic regression learns a separate linear decision function for each class, the same input features can influence different species in different ways. Understanding this structure made it clear that feature importance is inherently class-dependent rather than global. To explore this behavior in detail, I used SHAP to generate both global and local explanations. The global analysis clearly showed that petal length and petal width dominated the model’s decisions, while sepal measurements played a much smaller role. This outcome closely matches established botanical knowledge about how Iris species are differentiated, which helped validate that the model was learning meaningful relationships rather than spurious correlations.

Looking more closely at individual predictions using SHAP waterfall plots made the model’s reasoning even more concrete. For correctly classified samples, petal measurements consistently pushed predictions strongly toward the correct class, while other features either had minor effects or slightly counteracted the decision. Being able to break down a single prediction into additive feature-level contributions transformed the model from something abstract into something tangible and understandable, reinforcing the value of interpretability even for relatively simple models.

Finally, I extended the project beyond training and interpretation by exporting the trained scikit-learn model to the ONNX format. This step allowed me to validate that the learned decision logic could be preserved independently of the original training framework. After converting the model and loading it with ONNX Runtime, I verified that ONNX-based predictions exactly matched those produced by scikit-learn, accounting for differences in output format along the way. This final validation confirmed that the model could be faithfully represented in a portable, deployment-ready form.

## IRIS INTERPRETABILITY DEMO INSTRUCTIONS:

This repository contains a small local demo: a FastAPI backend that trains a multiclass
Logistic Regression on the Iris dataset once at startup, and a static frontend (HTML + JS)
that posts four feature values to the backend and displays prediction, probabilities, and
per-feature contributions (linear approximation).

## Files
- `backend/main.py` — FastAPI app. Trains the logistic regression once at startup and
  exposes `POST /predict`. Returns `predicted_class`, `probabilities`, and
  `feature_contributions` (linear approximation using `coef[class] * (x - baseline)`).
- `backend/requirements.txt` — Python dependencies for the backend (`fastapi`, `uvicorn`,
  `scikit-learn`, `numpy`).
- `frontend/index.html` — Static UI with a form for the four numeric features and a canvas
  for a contributions chart.
- `frontend/script.js` — Frontend logic: builds the POST request to `/predict`, renders
  the returned probabilities and contributions using Chart.js.

## What the interpretability output means
- The backend returns per-feature contributions computed as `coef[class,i] * (x_i - baseline_i)`.
  - `baseline` is the training-set mean vector.
  - This is a linear approximation of each feature's influence on the chosen class's logit.
  - It is fast and transparent but not the exact SHAP value. If you want SHAP, we can add it.

## Run locally — full steps (Windows PowerShell)
1. Open PowerShell and go to the project folder:

```powershell
cd into "iris-classifier" on your local computer 
```

2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install backend dependencies:

```powershell
pip install -r backend\requirements.txt
```

4. Start the FastAPI backend (keeps model training at startup only):

```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Notes: you may also `cd backend` and run `uvicorn main:app ...` if you prefer.

5. In a separate terminal, serve the frontend static files on port 3000:

```powershell
cd "C:\Users\Prana\Desktop\iris-classifier"
python -m http.server 3000 --directory frontend
```

6. Open the frontend in your browser:

  - Visit http://localhost:3000
  - Fill the form and click **Predict**. The page will POST to `http://localhost:8000/predict`.

## Run locally — cmd.exe equivalent
```cmd
cd C:\Users\Prana\Desktop\iris-classifier
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r backend\requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# In another cmd window:
python -m http.server 3000 --directory frontend
```

## Quick tests
- FastAPI interactive docs: open `http://127.0.0.1:8000/docs`, expand `POST /predict`, click "Try it out",
  enter sample values, then Execute.
- curl (PowerShell / cmd):

```powershell
curl -X POST http://127.0.0.1:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'
```

Expected response shape (example):

```json
{
  "predicted_class": "setosa",
  "probabilities": {"setosa": 0.9343, "versicolor": 0.0657, "virginica": 0.0},
  "feature_contributions": {
    "sepal length (cm)": 0.3583,
    "sepal width (cm)": -0.6359,
    "petal length (cm)": 5.9312,
    "petal width (cm)": 1.0816
  }
}
```

## Troubleshooting
- `{"detail":"Method Not Allowed"}`: you likely visited `http://127.0.0.1:8000/predict` in the browser (GET). That endpoint accepts POST only. Use the frontend UI or POST via curl/Docs.
- CORS errors: backend is configured to allow `http://localhost:3000`. If you serve the frontend on a different origin, update the `allow_origins` in `backend/main.py` or serve on port 3000.
- If `uvicorn` reports missing packages, ensure the virtual environment is activated in the terminal where you run it.

## Stopping servers
- Press `Ctrl+C` in the terminal running `uvicorn` or the static server to stop the service.

