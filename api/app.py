from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

MODEL_PATH = r"C:\projects\disease-predictor\models\heart_pipeline.joblib"

app = FastAPI(title="Heart Disease Prediction API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # later set to your website domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load(MODEL_PATH)


class Patient(BaseModel):
    Age: float
    Sex: int
    ChestPain: str
    RestBP: float
    Chol: float
    Fbs: int
    RestECG: int
    MaxHR: float
    ExAng: int
    Oldpeak: float
    Slope: int
    Ca: float
    Thal: str


@app.get("/")
def home():
    return {"message": "API running. Go to /docs for Swagger UI."}


@app.post("/predict")
def predict(patient: Patient):
    # Convert incoming JSON to DataFrame with correct column names
    X = pd.DataFrame([patient.dict()])

    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0].tolist()  # [prob_class0, prob_class1]

    return {
        "prediction": int(pred),        # 1 = disease risk, 0 = no risk
        "probabilities": proba
    }
