from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

app = FastAPI()

model = joblib.load("house-prices-model.pkl")

@app.get("/")
def home():
    return { "Message: house-prices-model API is running" }

class HouseFeatures(BaseModel):
    sqft: float

@app.post("/predict")
def predict(features: HouseFeatures) : 
  sqft_value =  np.array( [ [ features.sqft ] ]  )  
  prediction= model.predict(sqft_value)
  return { "Predicted Price : ": float( prediction[0]) }                          
