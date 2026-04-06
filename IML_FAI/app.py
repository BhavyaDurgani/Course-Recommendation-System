import numpy as np
import joblib
import streamlit as st

# -----------------------
# Functions to Load Models and Preprocessors
# -----------------------
def load_models():
    try:
        # Load the composite model instead of individual models
        composite_model = joblib.load('models/composite_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        vectorizer = joblib.load('models/vectorizer.pkl')
        label_encoder = joblib.load('models/combined_encoder.pkl')
        return composite_model, scaler, vectorizer, label_encoder
    except Exception as e:
        st.error("Error loading models: " + str(e))
        return None, None, None, None

# -----------------------
# Combined Prediction Function
# -----------------------
def predict_courses(numerical_data, text_data):
    model, scaler, vectorizer, label_encoder = load_models()
    if model is None:
        return "Models not loaded!"
    try:
        # Process numerical data
        input_num = np.array(numerical_data).reshape(1, -1)
        input_num_scaled = scaler.transform(input_num)
        
        # Process text data (join strings)
        input_text = " ".join(text_data)
        input_text_vec = vectorizer.transform([input_text]).toarray()
        
        # Combine features - this should match the dimensionality expected by the model
        combined_input = np.hstack([input_num_scaled, input_text_vec])
        
        # Make prediction with composite model
        pred_encoded = model.predict(combined_input)
        composite_label = label_encoder.inverse_transform(pred_encoded)[0]
        
        # Decode the composite label
        decoded_output = composite_label.split('_')
        
        # Return dictionary of predictions
        return {
            "Interest_Course_Field": decoded_output[0],
            "Aspired_Degree": decoded_output[1],
            "Professional_Focus": decoded_output[2]
        }
    except Exception as e:
        return f"Error during prediction: {e}"

# -----------------------
# Streamlit Web App Interface
# -----------------------
def main():
    st.title("Course Prediction System")
    
    st.header("Enter Academic Scores")
    Maths = st.number_input("Mathematics Score:", 0, 100, value=75)
    Science = st.number_input("Science Score:", 0, 100, value=75)
    English = st.number_input("English Score:", 0, 100, value=75)
    Social_Studies = st.number_input("Social Studies Score:", 0, 100, value=75)
    Overall_Percentage = st.number_input("Overall Percentage:", 0.0, 100.0, value=75.0, step=0.1)
    
    st.header("Enter Interest Ratings (1-5)")
    Interest_Maths = st.slider("Interest in Mathematics:", 1, 5, value=3)
    Interest_Science = st.slider("Interest in Science:", 1, 5, value=3)
    Interest_Biology = st.slider("Interest in Biology:", 1, 5, value=3)
    Interest_Arts = st.slider("Interest in Arts:", 1, 5, value=3)
    Interest_Commerce = st.slider("Interest in Commerce:", 1, 5, value=3)
    Interest_Technical_Skills = st.slider("Interest in Technical Skills:", 1, 5, value=3)  # Changed variable name to match API
    Interest_Debate = st.slider("Interest in Debate:", 1, 5, value=3)
    Interest_Research = st.slider("Interest in Research:", 1, 5, value=3)
    
    st.subheader('Career and Preferences')
    Career_Goal = st.selectbox('Career Goal:', [
    'Software Developer',
    'Pharmacist',
    'Business Manager',
    'Environmental Lawyer',
    'Graphic Designer',
    'Web Developer',
    'Fashion Designer',
    'Biochemical Engineer',
    'Photographer',
    'Veterinary Medicine',
    'Accountant',
    'Teacher',
    'UI/UX Designer',
    'Ayurveda',
    'Shipping Manager',
    'Environmental Scientist',
    'Database Administrator',
    'Game Developer',
    'Chartered Accountant',
    'Mechanical Engineer',
    'Surgeon',
    'Electrical Engineer',
    'Civil Engineer',
    'Judge','Dentist',
    'Human Resources',
    'Cardiologist',
    'Nurse',
    'Fine Arts',
    'Musician',
    'Interior Designer',
    'Calligrapher',
    'Dancer',
    'Marketing Manager',
    'Chemical Engineer',
    'Film',
    'Lawyer',
    'Computer Engineer',
    'Doctor',
    'Journalist',
    'Financial Analyst',
    'Investment Banker',
    'Sales Manager',
    'Cyber Expert',
    'Arts Criticism',
    'Fiction Writer',
    'Criminal Lawyer',
    'Logistics and Supply Chain Management',
    'E-Commerce',
    'Advocate,Painter',
    'Contract Lawyer',
    'Agriculture Science',
    'Government Lawyer',
    'Neuro Surgeon',
    'Company Secretary',
    'IP Lawyer',
    'Civil Litigation',
    'Space Science,Chemist',
    'IAS Officer',
    'IPS Officer',
    'Family Lawyer',
    'Forensic Scientist',
    'Biochemist',
    'Real Estate Lawyer',
    'Entrepreneur',
    'Cost Accountant',
    'Notary',
    'IT Engineer',
    'Printer Engineer',
    'Aeronautical Engineer',
    'Scientist',
    'Biotechnologist',
    'Marine Engineer',
    'Poet',
    'Geneticist',
    'Writer',
    'Clinical Researcher',
    'Architect',
    'Chef',
    'Textile Engineer',
    'Agricultural Engineer',
    'Mining Engineer',
    'Transportation Engineer',
    'Environmental Engineer',
    'Fire Engineer',
    'Microbiologist',
    'Automobile Engineer',
    'Astrophysicist',
    'Astronomer',
    'Legal Analyst',
    'AI/ML Specialist',
    'AI/ML Researcher',
    'System Analyst',
    'Legal Researcher',
    'Legal Writer',
    'Geoscientist',
    'Vinary Medicine',
    'Corporate Lawyer',
    'Clerk',
    'Guidance Counselor',
    'Network Engineer',
    'Gynacologist'
    ])
    Course_Duration_Preference = st.selectbox("Preferred Course Duration:", ['Short Term', 'Medium Term', 'Long Term'])  # Changed variable name to match API
    Budget_For_Study = st.selectbox("Budget for Study:", ['Low', 'Medium', 'High'])  # Changed variable name to match API
    
    if st.button("Predict Course Outcome"):
        # Create numerical input list - ensure variable names match API
        numerical_input = [
            Maths, Science, English, Social_Studies, Overall_Percentage,
            Interest_Maths, Interest_Science, Interest_Biology,
            Interest_Arts, Interest_Commerce, Interest_Technical_Skills,  # Fixed variable name
            Interest_Debate, Interest_Research
        ]
        text_input = [Career_Goal, Course_Duration_Preference, Budget_For_Study]  # Fixed variable names
        prediction = predict_courses(numerical_input, text_input)
        if isinstance(prediction, dict):
            st.success("Prediction Complete!")
            st.markdown("### Predicted Outputs:")
            st.write("**Field:**", prediction.get('Interest_Course_Field'))
            st.write("**Degree:**", prediction.get('Aspired_Degree'))
            st.write("**Professional Focus:**", prediction.get('Professional_Focus'))
        else:
            st.error(prediction)

if __name__ == '__main__':
    main()