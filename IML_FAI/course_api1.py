# -*- coding: utf-8 -*-
"""
Created on Mon Mar 18 04:53:00 2025

@author: bhavy
"""

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import json

app = FastAPI()

# Load the model and preprocessors
loaded_model = joblib.load('models/composite_model.pkl')
scaler = joblib.load('models/scaler.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')
label_encoder = joblib.load('models/combined_encoder.pkl')

def decode_composite_label(label):
    return label.split('_')

# Input data structure
class CourseInput(BaseModel):
    Maths: int
    Science: int
    English: int
    Social_Studies: int
    Overall_Percentage: float
    Interest_Maths: int
    Interest_Science: int
    Interest_Biology: int
    Interest_Arts: int
    Interest_Commerce: int
    Interest_Technical_Skills: int
    Interest_Debate: int
    Interest_Research: int
    Career_Goal: str
    Course_Duration_Preference: str
    Budget_For_Study: str

@app.post('/recommend_course')
def recommend_course(input_parameters: CourseInput):
    # Convert input to JSON and parse
    input_data = input_parameters.json()
    input_dict = json.loads(input_data)
    
    # Extract all features from input
    Maths = input_dict['Maths']
    Science = input_dict['Science']
    English = input_dict['English']
    Social_Studies = input_dict['Social_Studies']
    Overall_Percentage = input_dict['Overall_Percentage']
    Interest_Maths = input_dict['Interest_Maths']
    Interest_Science = input_dict['Interest_Science']
    Interest_Biology = input_dict['Interest_Biology']
    Interest_Arts = input_dict['Interest_Arts']
    Interest_Commerce = input_dict['Interest_Commerce']
    Interest_Technical_Skills = input_dict['Interest_Technical_Skills']
    Interest_Debate = input_dict['Interest_Debate']
    Interest_Research = input_dict['Interest_Research']
    Career_Goal = input_dict['Career_Goal']
    Course_Duration_Preference = input_dict['Course_Duration_Preference']
    Budget_For_Study = input_dict['Budget_For_Study']
    
    # Prepare numerical features
    num_features = [
        int(Maths), int(Science), int(English), int(Social_Studies), 
        float(Overall_Percentage), int(Interest_Maths),
        int(Interest_Science), int(Interest_Biology), int(Interest_Arts), 
        int(Interest_Commerce), int(Interest_Technical_Skills), 
        int(Interest_Debate), int(Interest_Research)
    ]
    num_array = np.array([num_features])
    
    # Prepare text data
    text_input = " ".join([str(Career_Goal), str(Course_Duration_Preference), str(Budget_For_Study)])
    
    # Transform inputs
    num_scaled = scaler.transform(num_array)
    text_vectorized = vectorizer.transform([text_input]).toarray()
    
    # Combine inputs for model prediction
    model_input = np.hstack([num_scaled, text_vectorized])
    
    # Make prediction
    pred_encoded = loaded_model.predict(model_input)
    composite_label = label_encoder.inverse_transform(pred_encoded)[0]
    
    # Decode the prediction
    decoded_output = decode_composite_label(composite_label)
    
    # Return recommendation
    return {
        "Interest_Course_Field": decoded_output[0],
        "Aspired_Degree": decoded_output[1],
        "Professional_Focus": decoded_output[2]
    }
