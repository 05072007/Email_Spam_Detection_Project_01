from flask import Flask, render_template, request, jsonify
import pickle
import os

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']

    # handle empty input
    if not message.strip():
        return jsonify({
            "prediction": "Please enter a message",
            "confidence": 0
        })

    vector = vectorizer.transform([message])
    result = model.predict(vector)
    prob = model.predict_proba(vector)

    output = "Spam" if result[0] == 1 else "Not Spam"
    confidence = round(max(prob[0]) * 100, 2)

    return jsonify({
        "prediction": output,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))