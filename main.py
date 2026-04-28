import pandas as pd
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

data = pd.read_csv('Cleaned_house_dataset.csv')
pipe = pickle.load(open('Model.pkl', 'rb'))


@app.route('/')
def index():
    locations = sorted(data['location'].unique())
    return render_template('index.html', locations=locations)


@app.route('/predict', methods=['POST'])
def predict():
    location = request.form.get('location')
    bhk = int(request.form.get('bhk'))
    bath = int(request.form.get('bath'))
    sqft = float(request.form.get('total_sqft'))
    area_type = request.form.get('area_type')

    
    input_df = pd.DataFrame(
        [[location, sqft, bath, bhk, area_type]],
        columns=['location', 'total_sqft', 'bath', 'bhk', 'area_type']
    )

    prediction = pipe.predict(input_df)[0] * 1e5

    return render_template(
        'index.html',
        locations=sorted(data['location'].unique()),
        prediction_text=f"Estimated Price: ₹ {np.round(prediction, 2)}"
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)