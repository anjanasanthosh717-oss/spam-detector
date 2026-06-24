from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data = vectorizer.transform([message])
    result = model.predict(data)

    if result[0] == 1:
        output = "🚨 Spam Message"
    else:
        output = "✅ Not Spam"

    return render_template("index.html", prediction=output)

if __name__ == "__main__":
    app.run(debug=True)