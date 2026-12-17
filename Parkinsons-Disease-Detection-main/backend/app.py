from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import pickle
import os


app = FastAPI()


# -----------------------------
# CORS Settings
# -----------------------------
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------
# Load Model and Scaler Safely
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "parkinsondisease_model.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler_file.pkl")

model = pickle.load(open(model_path, "rb"))
scaler = pickle.load(open(scaler_path, "rb"))


# -----------------------------
# Input Data Model
# -----------------------------
class ParkinsonModel(BaseModel):
    mdvpFo: float
    mdvpFhi: float
    mdvpFlo: float
    mdvpJitterPercent: float
    mdvpJitterAbsolute: float
    mdvpRap: float
    mdvpPPQ: float
    jitterDDP: float
    mdvpShimmer: float
    mdvpShimmerDB: float
    shimmerAPQ3: float
    shimmerAPQ5: float
    mdvpAPQ: float
    shimmerDDA: float
    NHR: float
    HNR: float
    RPDE: float
    DFA: float
    spread1: float
    spread2: float
    d2: float
    PPE: float


# -----------------------------
# Welcome Route
# -----------------------------
@app.get("/")
def welcome():
    return {
        "success": True,
        "message": "Server of Parkinson Disease Detection is running successfully"
    }


# -----------------------------
# Prediction Route
# -----------------------------
@app.post("/pred-parkinson-disease")
def park_disease_prediction(data: ParkinsonModel):

    # Convert input to list in correct order
    input_data = [
        data.mdvpFo,
        data.mdvpFhi,
        data.mdvpFlo,
        data.mdvpJitterPercent,
        data.mdvpJitterAbsolute,
        data.mdvpRap,
        data.mdvpPPQ,
        data.jitterDDP,
        data.mdvpShimmer,
        data.mdvpShimmerDB,
        data.shimmerAPQ3,
        data.shimmerAPQ5,
        data.mdvpAPQ,
        data.shimmerDDA,
        data.NHR,
        data.HNR,
        data.RPDE,
        data.DFA,
        data.spread1,
        data.spread2,
        data.d2,
        data.PPE
    ]

    # Convert to numpy array
    input_data = np.asarray(input_data).reshape(1, -1)

    # Scale input
    scaled_data = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_data)

    # Output message
    if prediction[0] == 0:
        message = "The person does NOT have Parkinson's Disease"
    else:
        message = "The person HAS Parkinson's Disease"

    return {
        "success": True,
        "prediction_value": float(prediction[0]),
        "prediction_message": message
    }
