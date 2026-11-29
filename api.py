from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()
model = joblib.load('best_income_model.joblib')

class IncomeInput(BaseModel):
    age: int
    workclass: str
    fnlwgt: int
    education_num: int
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int
    capital_loss: int
    hours_per_week: int
    native_country: str

@app.post("/predict")
def predict_income(data: IncomeInput):
    input_data = pd.DataFrame([data.model_dump()])

    input_data.rename(columns={
        'education_num': 'education.num',
        'marital_status': 'marital.status',
        'capital_gain': 'capital.gain',
        'capital_loss': 'capital.loss',
        'hours_per_week': 'hours.per.week',
        'native_country': 'native.country'
    }, inplace=True)

    prediction = model.predict(input_data)[0]

    result = ">50K" if prediction == 1 else "<=50K"

    return {"prediction": result}