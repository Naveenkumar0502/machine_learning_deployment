import joblib
import pandas as pd
from flask import Flask, request, jsonify

# Load trained model and scaler
model = joblib.load('logistic_regression_model.joblib')
scaler = joblib.load('scaler.joblib')

# Feature order MUST match training data
FEATURE_COLUMNS = [
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]

app = Flask(__name__)

@app.route('/')
def home():
    return "Welcome to the Diabetes Prediction API!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)

    # Convert input JSON to DataFrame with correct feature order
    input_df = pd.DataFrame([data], columns=FEATURE_COLUMNS)

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)

    return jsonify({
        'prediction': int(prediction[0])  # 0 = No Diabetes, 1 = Diabetes
    })

if __name__ == '__main__':
    app.run(debug=True)
