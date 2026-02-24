from flask import Flask, render_template, request
import numpy as np
import pickle
from sklearn.datasets import load_iris

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
iris = load_iris()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = [float(x) for x in request.form.values()]
    prediction = model.predict([np.array(data)])
    output = iris.target_names[prediction][0]

    return render_template('index.html', prediction_text=f"Result: {output}")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)