import numpy as np
import pandas as pd
import os
import joblib
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

# -----------------------
# 1. Data Loading & Cleaning
# -----------------------
# Use a raw string to avoid escape sequence issues in Windows paths.
data_path = r"D:\IML-FAI PROJECT\IML_FAI\course_updated.csv"
df = pd.read_csv(data_path)

# Drop columns that are not used for modeling
df = df.drop(columns=['Name', 'Age', 'Gender'])

# Clean target column: convert some synonymous values
df['Interest_Course_Field'] = df['Interest_Course_Field'].replace({
    'Business': 'Commerce',
    'Finance': 'Commerce',
    'Economics': 'Commerce',
    'Medical': 'Science'
})

# Define target columns
target_cols = ['Interest_Course_Field', 'Aspired_Degree', 'Professional_Focus']
X = df.drop(columns=target_cols)
y = df[target_cols]

# -----------------------
# 2. Train-Test Split
# -----------------------
# (No stratification here because composite labels may be too rare.)
x_train_raw, x_test_raw, y_train_raw, y_test_raw = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# -----------------------
# 3. Feature Engineering: Process Text and Numerical Features
# -----------------------
# Text features (e.g., Career_Goal, Course_Duration_Preference, Budget_For_Study)
text_cols = ['Career_Goal', 'Course_Duration_Preference', 'Budget_For_Study']
x_train_text = x_train_raw[text_cols].astype(str)
x_test_text = x_test_raw[text_cols].astype(str)

# Combine text columns into a single string per sample
x_train_text_combined = x_train_text.apply(lambda row: " ".join(row), axis=1)
x_test_text_combined = x_test_text.apply(lambda row: " ".join(row), axis=1)

vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
x_train_text_vec = vectorizer.fit_transform(x_train_text_combined).toarray()
x_test_text_vec = vectorizer.transform(x_test_text_combined).toarray()

# Numerical features
num_cols = ['Maths', 'Science', 'English', 'Social_Studies', 'Overall_Percentage',
            'Interest_Maths', 'Interest_Science', 'Interest_Biology', 'Interest_Arts',
            'Interest_Commerce', 'Interest_Technical_Skills', 'Interest_Debate', 'Interest_Research']

x_train_num = x_train_raw[num_cols].apply(pd.to_numeric, errors='coerce')
x_test_num = x_test_raw[num_cols].apply(pd.to_numeric, errors='coerce')

scaler = StandardScaler()
x_train_num_scaled = scaler.fit_transform(x_train_num)
x_test_num_scaled = scaler.transform(x_test_num)

# Combine numerical and text features into one array
x_train = np.hstack([x_train_num_scaled, x_train_text_vec])
x_test = np.hstack([x_test_num_scaled, x_test_text_vec])

# -----------------------
# 4. Encode Target Variables
# -----------------------
train_encoders = {}
y_train_encoded = pd.DataFrame(index=y_train_raw.index)
y_test_encoded = pd.DataFrame(index=y_test_raw.index)

for col in target_cols:
    le = LabelEncoder()
    y_train_encoded[col] = le.fit_transform(y_train_raw[col])
    y_test_encoded[col] = le.transform(y_test_raw[col])
    train_encoders[col] = le

# -----------------------
# 5. Train Models for Each Target
# -----------------------
best_models = {}
for col in target_cols:
    print(f"Training model for {col}...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(x_train, y_train_encoded[col])
    best_models[col] = rf

# -----------------------
# 6. Save Models and Preprocessors
# -----------------------
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(best_models['Interest_Course_Field'], 'models/field_model.pkl')
joblib.dump(best_models['Aspired_Degree'], 'models/degree_model.pkl')
joblib.dump(best_models['Professional_Focus'], 'models/focus_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')
joblib.dump(train_encoders, 'models/encoders.pkl')

print("All models and preprocessors have been saved!")
