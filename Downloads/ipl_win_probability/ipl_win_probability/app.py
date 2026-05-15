# =========================
# app.py  — Flask Backend
# Run: python app.py
# =========================

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# -------------------------
# Load saved model files
# -------------------------
if not os.path.exists('model.pkl'):
    raise FileNotFoundError("model.pkl not found. Please run train_model.py first.")

pipe   = pickle.load(open('model.pkl', 'rb'))
teams  = pickle.load(open('team.pkl', 'rb'))
cities = pickle.load(open('city.pkl', 'rb'))

print(f"Model loaded. Teams: {len(teams)}, Cities: {len(cities)}")

# -------------------------
# Routes
# -------------------------return "Flask App Working"
@app.route('/')
def index():
    return render_template('index.html', teams=sorted(teams), cities=sorted(cities))


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        batting_team = data['batting_team']
        bowling_team = data['bowling_team']
        city         = data['city']
        score        = int(data['score'])
        wickets_left = int(data['wickets_left'])
        balls_left   = int(data['balls_left'])
        target_left  = int(data['target_left'])
        crr          = float(data['crr'])
        rrr          = float(data['rrr'])

        # Validate
        if batting_team == bowling_team:
            return jsonify({'error': 'Batting and bowling teams must be different'}), 400
        if balls_left <= 0:
            return jsonify({'error': 'No balls left'}), 400

        input_df = pd.DataFrame([{
            'batting_team': batting_team,
            'bowling_team': bowling_team,
            'city':         city,
            'score':        score,
            'wickets_left': wickets_left,
            'balls_left':   balls_left,
            'target_left':  target_left,
            'crr':          crr,
            'rrr':          rrr
        }])

        proba = pipe.predict_proba(input_df)[0]
        batting_win_prob  = round(float(proba[1]) * 100, 1)
        bowling_win_prob  = round(100 - batting_win_prob, 1)

        return jsonify({
            'batting_team':      batting_team,
            'bowling_team':      bowling_team,
            'batting_win_prob':  batting_win_prob,
            'bowling_win_prob':  bowling_win_prob
        })

    except KeyError as e:
        return jsonify({'error': f'Missing field: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/teams')
def get_teams():
    return jsonify(sorted(teams))


@app.route('/cities')
def get_cities():
    return jsonify(sorted(cities))


if __name__ == '__main__':
    print("Starting IPL Win Probability server...")
    print("Open http://localhost:5000 in your browser")

    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)