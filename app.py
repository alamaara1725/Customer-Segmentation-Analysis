from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('model/kmeans_model.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input from form
        age = float(request.form['age'])
        income = float(request.form['income'])
        spending_score = float(request.form['spending_score'])

        # Prepare data
        user_data = [[income, spending_score]]  # Using features used for clustering

        # Predict cluster
        cluster = model.predict(user_data)[0]

        return render_template('result.html', cluster=cluster)
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
