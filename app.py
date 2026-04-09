from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model, accuracy = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html', accuracy=round(accuracy*100,2))

@app.route('/predict', methods=['POST'])
def predict():
    hours = float(request.form['hours'])
    prediction = model.predict([[hours]])[0]

    return render_template('index.html',
                           prediction=round(prediction,2),
                           hours=hours,
                           accuracy=round(accuracy*100,2),
                           graph_hours=[1,2,3,4,5,6,7,8,9,10,hours],
                           graph_marks=[20,25,35,40,50,60,65,75,85,95,prediction])

if __name__ == "__main__":
    app.run(debug=True)