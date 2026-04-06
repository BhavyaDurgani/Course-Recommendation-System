import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

df = pd.read_csv('course_updated.csv')

df.head()

df = df.drop(columns=['Name', 'Age', 'Gender'])

df.info()

df.isnull().sum()

df.describe()

df['Maths'] = df['Maths'].replace({28 : 35})
df['English'] = df['English'].replace({32 : 35})
df['Social_Studies'] = df['Social_Studies'].replace({31 : 35, 501 : 50})
df['Overall_Percentage'] = df['Overall_Percentage'].replace({8 : 80})

df.describe()

df['Interest_Course_Field'] = df['Interest_Course_Field'].str.strip()
df['Interest_Course_Field'].value_counts()

df['Interest_Course_Field'] = df['Interest_Course_Field'].replace({
    'Business': 'Commerce',
    'Finance': 'Commerce',
    'Economics': 'Commerce',
    'Medical': 'Science'
})

df['Interest_Course_Field'].value_counts()

df['Career_Goal'] = df['Career_Goal'].str.strip()
value_counts = df['Career_Goal'].value_counts()

for value, count in value_counts.items():
    print(value,' : ',count)

df['Career_Goal'] = df['Career_Goal'].replace({
    'Interior Design' : 'Interior Designer',
    'Graphic Design' : 'Graphic Designer',
    'Software Engineer' : 'Software Developer',
    'Shipping' : 'Shipping Manager',
    'Entrepreneurship' : 'Entrepreneur',
    'Computer Programmer' : 'Computer Engineer',
    'pharmacist' : 'Pharmacist',
    'Certified Public Accountant' : 'Accountant',
    'Pharmacologist' : 'Pharmacist',
    'Bussiness' : 'Business Manager',
    'IT engineer' : 'IT Engineer',
    'Environmental Science' : 'Environmental Scientist'
})

df['Career_Goal'] = df['Career_Goal'].str.strip()
value_counts = df['Career_Goal'].value_counts()

for value, count in value_counts.items():
    print(value,' : ',count)

df['Aspired_Degree'] = df['Aspired_Degree'].str.strip()
value_counts = df['Aspired_Degree'].value_counts()

for value, count in value_counts.items():
    print(value,' : ',count)

df['Aspired_Degree'] = df['Aspired_Degree'].replace({
  'B.Com (Bachelor of Commerce)' : 'BCom (Bachelor of Commerce)',
  'MBBS (Bachelor of Medicine Bachelor of Surgery)' : 'MBBS (Bachelor of Medicine and Bachelor of Surgery)',
  'BCom (Bachelor of Arts)' : 'BA (Bachelor of Arts)',
  'B.Ed (Bachelor of Education)' : 'BEd (Bachelor of Education)',
  'B.Tech (Bachelor of Technology) in Biochemical Engineering' : 'BTech (Bachelor of Technology) in Biochemical Engineering',
  'B.E. (Bachelor of Engineering) in Information Technology' : 'BE (Bachelor of Engineering) in Information Technology',
  'BTech (Bachelor of Technology) in Computer Science' : 'BTech (Bachelor of Technology) in Computer Engineering',
  'B.Pharm (Bachelor of Pharmacy)' : 'BPharm (Bachelor of Pharmacy)',
  'BSc (Bachelor of Science) in Nursing' : 'BSc (Bachelor of Science) in Nursing',
  'B.Com (Bachelor of Commerce) in Finance' : 'BCom (Bachelor of Commerce) in Finance',
  'B.Com (Bachelor of Commerce) in Accounting' : 'BCom (Bachelor of Commerce) in Accounting',
  'B Tech (Bachelor of Technology) in Computer Engineering' : 'BTech (Bachelor of Technology) in Computer Engineering',
  'Diploma in pharmacy' : 'Diploma in Pharmacy',
  'BCom (Bachelor of Business Administration)' : 'BBA (Bachelor of Business Administration)',
  'B.A. (Bachelor of Arts) in Economics' : 'BA (Bachelor of Arts) in Economics',
  'B.A (Bachelor of Arts) in Interaction Design' : 'BA (Bachelor of Arts) in Interaction Design',
  'B.A (Bachelor of Arts) in User Research' : 'BA (Bachelor of Arts) in User Research',
  'BE (Bachelor of Economics) in Finance' : 'BE (Bachelor of Economics) in Finance',
  'B Tech (Bachelor of Technology) in Electrical Engineering' : 'BTech (Bachelor of Technology) in Electrical Engineering',
  'Btech (Bachelor of Technology) in Computer Engineering' : 'BTech (Bachelor of Technology) in Computer Engineering',
  'BE (Bachelor of Enngineering) in Computer Engineering' : 'BE (Bachelor of Engineering) in Computer Engineering',
  'BE (Bachelor of Enngineering) in Electrical Engineering' : 'BE (Bachelor of Engineering) in Electrical Engineering',
  'BSc IT' : 'BSc IT (Bachelor of Science in Information Technology)',
  'M.E' : 'BE (Bachelor of Engineering)',
  'B Tech (Bachelor of Technology) in Civil Engineering' : 'BTech (Bachelor of Technology) in Civil Engineering',
  'Btech (Bachelor of Technology) in Mechanical Engineering' : 'BTech (Bachelor of Technology) in Mechanical Engineering',
  'BE (Bachelor of Enngineering) in Mechanical Engineering' : 'BE (Bachelor of Engineering) in Mechanical Engineering',
  'BSc Pharmacology' : 'BSc (Bachelor of Science) in Pharmacology',
  'BTech (Bachelor of Thechnology) in Computer Engineering' : 'BTech (Bachelor of Technology) in Computer Engineering',
  'BA (Bachelor of Arts) in English Literature' : 'BA-EL (Bachelor of Arts in English Literature)',
  'Bcom (Bachelor of Commerce)' : 'BCom (Bachelor of Commerce)',
  'BBM (Bachelor of Business Management)' : 'BBA (Bachelor of Business Administration)',
  'B.Des (Bachelor of Design) in User Research' : 'BDes (Bachelor of Design) in UI/UX Design',
  'B.Des (Bachelor of Design) in UI/UX Design' : 'BDes (Bachelor of Design) in UI/UX Design',
  'B.Des (Bachelor of Design) in Interaction Design' : 'BDes (Bachelor of Design) in Interaction Design',
  'BA (Bachelor of Arts) in Film Studies' : 'BA-FS (Bachelor of Arts in Film Studies)',
  'B.E. (Bachelor of Economics) in Finance' : 'BE (Bachelor of Economics) in Finance',
  'B.Sc (Bachelor of Science) in Nursing' : 'BSc (Bachelor of Science) in Nursing'
})

df['Aspired_Degree'] = df['Aspired_Degree'].str.strip()
value_counts = df['Aspired_Degree'].value_counts()

for value, count in value_counts.items():
    print(value,' : ',count)

df['Professional_Focus'] = df['Professional_Focus'].str.strip()
value_counts = df['Professional_Focus'].value_counts()

for value, count in value_counts.items():
    print(value,' : ',count)

df['Professional_Focus'] = df['Professional_Focus'].replace({
  'UI/UX Designer' : 'UI/UX Designing',
  'Neuro-Oncology' : 'Neurology',
  'Backend Development' : 'Back-End Development',
  'Cardiac Surgery' : 'Cardiology'
})

df['Professional_Focus'] = df['Professional_Focus'].str.strip()
value_counts = df['Professional_Focus'].value_counts()

for value, count in value_counts.items():
    print(value,' : ',count)

df['Course_Duration_Preference'] = df['Course_Duration_Preference'].str.strip()
df['Course_Duration_Preference'].value_counts()

df['Course_Duration_Preference'] = df['Course_Duration_Preference'].replace({
  'Theoretical' : 'Medium Term',
  'Short term' : 'Short Term',
  'Long term' : 'Long Term',
  'Medium term' : 'Medium Term'
})

df['Course_Duration_Preference'] = df['Course_Duration_Preference'].str.strip()
df['Course_Duration_Preference'].value_counts()

df['Budget_For_Study'] = df['Budget_For_Study'].str.strip()
df['Budget_For_Study'].value_counts()

df['Budget_For_Study'] = df['Budget_For_Study'].replace({
  'Hig' : 'High',
  'Highh' : 'High'
})

df['Budget_For_Study'] = df['Budget_For_Study'].str.strip()
df['Budget_For_Study'].value_counts()

target_cols = ['Interest_Course_Field', 'Aspired_Degree', 'Professional_Focus']

df['composite_target'] = df[target_cols].apply(lambda row: '_'.join(row.astype(str)), axis=1)

X = df.drop(columns=target_cols + ['composite_target'])
y_combined = df['composite_target']

x_train_raw, x_test_raw, y_train_raw, y_test_raw = train_test_split(X, y_combined, test_size=0.25, random_state=42,)

text_cols = ['Career_Goal', 'Course_Duration_Preference', 'Budget_For_Study']

x_train_text = x_train_raw[text_cols].astype(str)
x_test_text = x_test_raw[text_cols].astype(str)

x_train_text_combined = x_train_text.apply(lambda row: " ".join(row), axis=1)
x_test_text_combined = x_test_text.apply(lambda row: " ".join(row), axis=1)

vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)

x_train_text_vec = vectorizer.fit_transform(x_train_text_combined).toarray()
x_test_text_vec = vectorizer.transform(x_test_text_combined).toarray()

num_cols = ['Maths', 'Science', 'English', 'Social_Studies', 'Overall_Percentage',
            'Interest_Maths', 'Interest_Science', 'Interest_Biology', 'Interest_Arts',
            'Interest_Commerce', 'Interest_Technical_Skills', 'Interest_Debate', 'Interest_Research']

x_train_num = x_train_raw[num_cols].apply(pd.to_numeric, errors='coerce')
x_test_num = x_test_raw[num_cols].apply(pd.to_numeric, errors='coerce')

scaler = StandardScaler()

x_train_num_scaled = scaler.fit_transform(x_train_num)
x_test_num_scaled = scaler.transform(x_test_num)

x_train = np.hstack([x_train_num_scaled, x_train_text_vec])
x_test = np.hstack([x_test_num_scaled, x_test_text_vec])

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train_raw)
y_test_encoded = label_encoder.transform(y_test_raw)

param_grid = {
    'n_estimators': [100, 150],
    'max_depth': [None, 10]
}

cv_obj = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=cv_obj,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid.fit(x_train, y_train_encoded)

best_model = grid.best_estimator_
print(f"Best model CV accuracy: {grid.best_score_:.4f}")

preds = best_model.predict(x_test)
test_accuracy = accuracy_score(y_test_encoded, preds)
print(f"Test Accuracy: {test_accuracy:.4f}")

if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(best_model, 'models/composite_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')
joblib.dump(label_encoder, 'models/combined_encoder.pkl')
print("Model and preprocessors saved successfully.")

def decode_composite_label(label):
    return label.split('_')

sample_numerical = np.array([[73,68,84,77,75,2,2,1,5,2,4,2,4]])
sample_text = ["graphic designer", "Short Term", "Low"]

sample_text_combined = " ".join(sample_text)
sample_num_std = scaler.transform(sample_numerical)
sample_text_vec = vectorizer.transform([sample_text_combined]).toarray()
sample_input = np.hstack([sample_num_std, sample_text_vec])
sample_pred_encoded = best_model.predict(sample_input)
sample_pred = label_encoder.inverse_transform(sample_pred_encoded)[0]
decoded = decode_composite_label(sample_pred)

print("\nSample prediction (composite):", sample_pred)
print("Decoded outputs:", decoded)

import pickle

filename = 'course_model.pkl'

pickle.dump(best_model,open(filename,'wb'))

loaded_model = pickle.load(open(filename,'rb'))

sample_numerical = np.array([[73,68,84,77,75,2,2,1,5,2,4,2,4]])
sample_text = ["graphic designer", "Short Term", "Low"]

sample_text_combined = " ".join(sample_text)
sample_num_std = scaler.transform(sample_numerical)
sample_text_vec = vectorizer.transform([sample_text_combined]).toarray()
sample_input = np.hstack([sample_num_std, sample_text_vec])
sample_pred_encoded = loaded_model.predict(sample_input)
sample_pred = label_encoder.inverse_transform(sample_pred_encoded)[0]
decoded = decode_composite_label(sample_pred)

print("\nSample prediction (composite):", sample_pred)
print("Decoded outputs:", decoded)


from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import json
import uvicorn
from pyngrok import ngrok
from fastapi.middleware.cors import CORSMiddleware
import nest_asyncio

app = FastAPI()

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins = origins,
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers = ["*"],
)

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

course_model = pickle.load(open("course_model.pkl",'rb'))
@app.post('/recommend_course')
def recommend_course(input_data: CourseInput):
    # Prepare numerical data
    sample_input = input_data.json()
    input_dict = json.loads(sample_input)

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
    
    num_features = [
        int(Maths), int(Science), int(English), int(Social_Studies), float(Overall_Percentage), int(Interest_Maths),
        int(Interest_Science), int(Interest_Biology), int(Interest_Arts), int(Interest_Commerce),
        int(Interest_Technical_Skills), int(Interest_Debate), int(Interest_Research)
    ]
    num_array = np.array([num_features])

    # Prepare text data
    text_input = " ".join(filter(None, [str(Career_Goal), str(Course_Duration_Preference), str(Budget_For_Study)]))
    
    # Transform inputs
    num_scaled = scaler.transform(num_array)
    text_vectorized = vectorizer.transform([text_input]).toarray()

    # Combine inputs
    model_input = np.hstack([num_scaled, text_vectorized])

    # Prediction
    pred_encoded = loaded_model.predict(model_input)
    composite_label = label_encoder.inverse_transform(pred_encoded)[0]

    # Decode output
    decoded_output = decode_composite_label(composite_label)

    return {
        "Interest_Course_Field": decoded_output[0],
        "Aspired_Degree": decoded_output[1],
        "Professional_Focus": decoded_output[2]
    }

public_url = ngrok.connect(8000)

print(public_url)

nest_asyncio.apply()
uvicorn.run(app,port=8000)