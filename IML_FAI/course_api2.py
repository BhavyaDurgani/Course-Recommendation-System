import requests

url = "https://9096-106-215-153-237.ngrok-free.app/recommend_course"  # Replace with your API URL

data = {  
    "Maths": 73,  
    "Science": 68,  
    "English": 84,  
    "Social_Studies": 77,  
    "Overall_Percentage": 75,  
    "Interest_Maths": 2,  
    "Interest_Science": 2,  
    "Interest_Biology": 1,  
    "Interest_Arts": 5,  
    "Interest_Commerce": 2,  
    "Interest_Technical_Skills": 4,  
    "Interest_Debate": 2,  
    "Interest_Research": 4,  
    "Career_Goal": "graphic designer",  
    "Course_Duration_Preference": "Short Term",  
    "Budget_For_Study": "Low"  
}

response = requests.post(url, json=data)
print(response.json())
    