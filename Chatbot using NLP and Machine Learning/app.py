from flask import Flask, render_template, request
import pickle
import json
import random

app = Flask(__name__)

# Load model
model = pickle.load(open("chatbot_model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

with open("intents.json") as file:
    intents = json.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def chatbot():
    user_input = request.form["msg"]

    X = vectorizer.transform([user_input])
    tag = model.predict(X)[0]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "Sorry, I didn't understand."

if __name__ == "__main__":
    app.run(debug=True)