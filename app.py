from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re

app = Flask(__name__)
CORS(app)

# Load trained model
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

def calculate_spam_score(text):
    """Calculate spam indicators"""
    score = 0
    text_lower = text.lower()
    
    # Spam keywords (expanded)
    spam_words = ['free', 'winner', 'prize', 'click', 'urgent', 'cash', 'earn',
                  'otp', 'win', 'won', 'congrat', 'claim', 'verify', 'code']
    for word in spam_words:
        if word in text_lower:
            score += 2

    # Patterns
    if len(re.findall(r'!', text)) > 1:
        score += 1
    if re.search(r'\$\d+', text):
        score += 2
    if re.search(r'http[s]?://', text_lower):
        score += 1

    # numeric tokens that look like OTPs / short codes
    if re.search(r'\b\d{4,6}\b', text):
        score += 2

    # specific phrase patterns indicating request for codes or OTPs (high risk)
    if re.search(r"\b(send|share|give|text|sms|send me)\b.{0,30}\b(otp|one time password|verification code|code)\b", text_lower):
        score += 4

    return score

@app.route('/', methods=['GET'])
def home():
    return jsonify({'status': 'API Active'})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    message = data.get('text', '').strip()
    
    if not message:
        return jsonify({'error': 'Empty message'}), 400
    
    # ML prediction (use spam probability explicitly)
    proba = model.predict_proba([message])[0]
    ml_spam_proba = float(proba[1])
    ml_pred = int(model.predict([message])[0])

    # Spam score
    spam_score = calculate_spam_score(message)

    # Combined decision: favor recall for spam to capture messages like 'otp' or 'you win'
    if spam_score > 3:
        is_spam = True
        confidence = min(0.98, 0.6 + 0.4 * ml_spam_proba)
    else:
        # choose a slightly lower threshold to increase recall; tune later
        is_spam = ml_spam_proba >= 0.45
        confidence = ml_spam_proba if is_spam else 1.0 - ml_spam_proba
    
    return jsonify({
        'prediction': 'spam' if is_spam else 'not spam',
        'is_spam': is_spam,
        'confidence': confidence,
        'spam_score': spam_score
    })

if __name__ == '__main__':
    print("API running on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)