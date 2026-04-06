from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Models are now dynamically loaded inside the /predict route for real-time updates

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    # Load dynamically so changes immediately reflect in the UI without a manual server restart
    model = joblib.load("model.pkl")
    genre = joblib.load("genre.pkl")
    mpaa = joblib.load("mpaa.pkl")
    accuracy = joblib.load("accuracy.pkl")

    budget = float(request.form['budget'])
    opening = float(request.form['opening'])
    theaters = float(request.form['theaters'])
    days = float(request.form['days'])

    genres = genre.transform([request.form['genre']])[0]
    mpaa_val = mpaa.transform([request.form['mpaa']])[0]

    input_data = pd.DataFrame([{
        'opening_revenue': opening,
        'opening_theaters': theaters,
        'budget': budget,
        'MPAA': mpaa_val,
        'genres': genres,
        'release_days': days
    }])

    prediction = model.predict(input_data)

    revenue = int(prediction[0])

    return render_template(
        'result.html',
        prediction=revenue,
        accuracy=round(accuracy*100,2)
    )


if __name__ == "__main__":
    app.run(debug=True)