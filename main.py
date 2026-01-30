from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pandas as pd
import pickle as pkl

# 1. CARGA EL MODELO AQUÍ (Arriba)
with open('titanic_model.pkl', 'rb') as f:
    model = pkl.load(f)

app = FastAPI()

# 2. ASEGÚRATE QUE EL NOMBRE COINCIDA
class prediction(BaseModel):
    edad: int
    clase: str
    sexo: str

@app.get("/test")
def testApi():
    return {"message": "API is working"}

@app.post("/predict")
def predict_survival(data: prediction): # <-- Corregido para que coincida con la clase
    # Convertir datos de entrada a DataFrame
    input_data = pd.DataFrame([data.dict()])

    # Preprocesamiento 
    input_data['sexo'] = input_data['sexo'].map({'male': 0, 'female': 1})
    input_data['clase'] = input_data['clase'].map({'First': 1, 'Second': 2, 'Third': 3})
    input_data = input_data.fillna(input_data.mean())
    features = input_data[['edad', 'clase', 'sexo']]
    
    # Realizar predicción
    prediction_result = model.predict(features)
    survival = 'De buenas' if prediction_result[0] == 1 else 'Pailas se muere'
    return {"nivel de salades": survival}