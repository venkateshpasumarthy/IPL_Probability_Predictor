# IPL Win Probability Predictor

A machine learning web app that predicts IPL second-innings win probability using Logistic Regression.

---

## Project Structure

```
ipl_win_probability/
│
├── Data/
│   ├── matches.csv        ← Download from Kaggle
│   └── deliveries.csv     ← Download from Kaggle
│
├── templates/
│   └── index.html         ← Frontend UI
│
├── train_model.py         ← Step 1: Train & save model
├── app.py                 ← Step 2: Run Flask server
├── requirements.txt       ← Python dependencies
├── model.pkl              ← Generated after training
├── team.pkl               ← Generated after training
└── city.pkl               ← Generated after training
```

---

## Setup Instructions

### Step 1 — Get the IPL Dataset

1. Go to: https://www.kaggle.com/datasets/ramjidoolla/ipl-data-set
2. Download and extract the zip
3. Copy `matches.csv` and `deliveries.csv` into the `Data/` folder

### Step 2 — Install Python dependencies

Open terminal in VS Code (Ctrl + `) and run:

```bash
pip install -r requirements.txt
```

### Step 3 — Train the model

```bash
python train_model.py
```

This will print the model accuracy and create:
- `model.pkl`
- `team.pkl`
- `city.pkl`

### Step 4 — Start the Flask server

```bash
python app.py
```

### Step 5 — Open in browser

Go to: http://localhost:5000

---

## How It Works

1. Select batting team, bowling team, and city
2. Set current match state using sliders (score, wickets, overs)
3. Derived features (CRR, RRR, balls left, target left) are computed automatically
4. Click **Predict** — the trained Logistic Regression model returns win probability instantly

---

## Model Features

| Feature       | Description                          |
|---------------|--------------------------------------|
| batting_team  | Team currently batting               |
| bowling_team  | Team currently bowling               |
| city          | Match venue city                     |
| score         | Current runs scored                  |
| wickets_left  | Wickets remaining (10 - fallen)      |
| balls_left    | Balls remaining (120 - balls bowled) |
| target_left   | Runs still needed                    |
| crr           | Current Run Rate                     |
| rrr           | Required Run Rate                    |

---

## Teams Supported

- Chennai Super Kings
- Delhi Capitals
- Gujarat Titans
- Kings XI Punjab
- Kolkata Knight Riders
- Mumbai Indians
- Rajasthan Royals
- Royal Challengers Bangalore
- Sunrisers Hyderabad
