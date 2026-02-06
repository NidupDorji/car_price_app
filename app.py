from flask import Flask, render_template, request
import pandas as pd
import os
from joblib import load

app = Flask(__name__)

# Load trained pipeline
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model_pipeline.joblib")
model_pipeline = load(model_path)

# Columns MUST match training exactly
required_columns = [
    'Year',
    'age',
    'Driven_Wheels',
    'city mpg',
    'Transmission Type',
    'highway MPG'
]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        # Get form data
        data = request.form.to_dict()

        # Create DataFrame
        df_input = pd.DataFrame([data])

        # Convert numeric columns
        numeric_cols = ['Year', 'age', 'city mpg', 'highway MPG']
        for col in numeric_cols:
            df_input[col] = pd.to_numeric(df_input[col], errors='coerce')

        # Ensure column order
        df_input = df_input[required_columns]

        # Predict
        prediction = round(float(model_pipeline.predict(df_input)[0]), 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
