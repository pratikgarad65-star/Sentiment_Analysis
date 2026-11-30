import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the saved vectorizer and sentiment model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sentiment Analyzer</title>
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            --card-bg: #ffffff;
            --primary: #4f46e5;
            --primary-hover: #4338ca;
            --pos-bg: #ecfdf5;
            --pos-text: #065f46;
            --pos-bar: #10b981;
            --neg-bg: #fef2f2;
            --neg-text: #991b1b;
            --neg-bar: #ef4444;
        }
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        body {
            background: var(--bg-gradient);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
            color: #1e293b;
        }
        .container {
            background: var(--card-bg);
            width: 100%;
            max-width: 560px;
            border-radius: 16px;
            box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.25);
            padding: 36px;
        }
        .header {
            text-align: center;
            margin-bottom: 28px;
        }
        .header h1 {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 8px;
        }
        .header p {
            color: #64748b;
            font-size: 0.95rem;
        }
        textarea {
            width: 100%;
            height: 130px;
            padding: 14px;
            border: 2px solid #e2e8f0;
            border-radius: 10px;
            font-size: 1rem;
            resize: vertical;
            transition: border-color 0.2s;
            outline: none;
        }
        textarea:focus {
            border-color: var(--primary);
        }
        button {
            width: 100%;
            margin-top: 16px;
            padding: 14px;
            background-color: var(--primary);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: background-color 0.2s, transform 0.1s;
        }
        button:hover {
            background-color: var(--primary-hover);
        }
        button:active {
            transform: scale(0.99);
        }
        .error {
            margin-top: 18px;
            padding: 12px;
            background-color: #fffbeb;
            color: #b45309;
            border: 1px solid #fde68a;
            border-radius: 8px;
            font-size: 0.9rem;
            text-align: center;
        }
        .result-card {
            margin-top: 28px;
            padding: 22px;
            border-radius: 12px;
            animation: fadeIn 0.3s ease-in-out;
        }
        .result-card.positive {
            background-color: var(--pos-bg);
            color: var(--pos-text);
            border: 1px solid #a7f3d0;
        }
        .result-card.negative {
            background-color: var(--neg-bg);
            color: var(--neg-text);
            border: 1px solid #fecaca;
        }
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
        }
        .sentiment-label {
            font-size: 1.25rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .score-badge {
            font-size: 1.1rem;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.75);
        }
        .progress-track {
            width: 100%;
            height: 10px;
            background: rgba(0, 0, 0, 0.1);
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 14px;
        }
        .progress-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.5s ease;
        }
        .positive .progress-fill { background-color: var(--pos-bar); }
        .negative .progress-fill { background-color: var(--neg-bar); }
        .breakdown {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            opacity: 0.85;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Review Sentiment Analyzer</h1>
            <p>Enter a review below to analyze its sentiment and confidence score.</p>
        </div>

        <form method="POST" action="/">
            <textarea name="review" placeholder="Type or paste your review here...">{{ review_text }}</textarea>
            <button type="submit">Analyze Sentiment</button>
        </form>

        {% if error %}
            <div class="error">{{ error }}</div>
        {% endif %}

        {% if sentiment %}
            <div class="result-card {{ sentiment.lower() }}">
                <div class="result-header">
                    <span class="sentiment-label">
                        {{ '😊 Positive' if sentiment.lower() == 'positive' else '😞 Negative' }}
                    </span>
                    <span class="score-badge">{{ confidence }}%</span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" style="width: {{ confidence }}%;"></div>
                </div>
                <div class="breakdown">
                    <span>Positive Score: {{ pos_score }}%</span>
                    <span>Negative Score: {{ neg_score }}%</span>
                </div>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    sentiment = None
    confidence = None
    pos_score = None
    neg_score = None
    error = None

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if not review_text:
            error = "Please enter a review before clicking Analyze."
        else:
            # Transform text and predict probabilities
            vectorized_text = vectorizer.transform([review_text])
            prediction = model.predict(vectorized_text)[0]
            probabilities = model.predict_proba(vectorized_text)[0]

            # Map class names ('negative', 'positive') to their probabilities
            classes = list(model.classes_)
            neg_idx = classes.index("negative")
            pos_idx = classes.index("positive")

            neg_score = round(float(probabilities[neg_idx]) * 100, 2)
            pos_score = round(float(probabilities[pos_idx]) * 100, 2)
            confidence = round(float(np.max(probabilities)) * 100, 2)
            sentiment = str(prediction).capitalize()

    return render_template_string(
        HTML_TEMPLATE,
        review_text=review_text,
        sentiment=sentiment,
        confidence=confidence,
        pos_score=pos_score,
        neg_score=neg_score,
        error=error
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
