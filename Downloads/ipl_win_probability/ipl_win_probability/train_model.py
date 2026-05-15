# =========================
# IPL Win Probability Model
# train_model.py
# Run this FIRST to train and save the model
# =========================

import numpy as np
import pandas as pd
import pickle as pkl
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# -------------------------
# 1. Load Data
# -------------------------
print("Loading data...")
match_df    = pd.read_csv('Data/matches.csv')
delivery_df = pd.read_csv('Data/deliveries.csv')

# -------------------------
# 2. Data Cleaning
# -------------------------
match_df = match_df.drop(
    ['toss_winner','toss_decision','player_of_match','umpire1','umpire2','umpire3'],
    axis=1
)

delivery_df = delivery_df.drop(
    ['bowler','is_super_over','dismissal_kind','fielder','wide_runs',
     'bye_runs','legbye_runs','noball_runs','penalty_runs'],
    axis=1
)

# -------------------------
# 3. First Innings Total
# -------------------------
total_score_df = (
    delivery_df.groupby(['match_id','inning'])['total_runs']
    .sum()
    .reset_index()
)
total_score_df = total_score_df[total_score_df['inning'] == 1]

match_df = match_df.merge(
    total_score_df[['match_id','total_runs']],
    left_on='id',
    right_on='match_id'
)

# -------------------------
# 4. Fix Team Names
# -------------------------
for col in ['team1','team2']:
    match_df[col] = match_df[col].str.replace('Delhi Daredevils',   'Delhi Capitals')
    match_df[col] = match_df[col].str.replace('Deccan Chargers',    'Sunrisers Hyderabad')
    match_df[col] = match_df[col].str.replace('Gujarat Lions',      'Gujarat Titans')

teams = [
    'Sunrisers Hyderabad','Mumbai Indians','Gujarat Titans',
    'Royal Challengers Bangalore','Kolkata Knight Riders',
    'Kings XI Punjab','Chennai Super Kings',
    'Rajasthan Royals','Delhi Capitals'
]

match_df = match_df[match_df['team1'].isin(teams)]
match_df = match_df[match_df['team2'].isin(teams)]

# -------------------------
# 5. Remove D/L matches
# -------------------------
match_df = match_df[match_df['dl_applied'] == 0]
match_df = match_df[['match_id','city','winner','total_runs']]

# -------------------------
# 6. Second Innings Only
# -------------------------
delivery_df = delivery_df[delivery_df['inning'] == 2]
delivery_df = match_df.merge(delivery_df, on='match_id')
delivery_df.rename(
    columns={'total_runs_x':'total_runs','total_runs_y':'ball_runs'},
    inplace=True
)

# -------------------------
# 7. Feature Engineering
# -------------------------
delivery_df['score']      = delivery_df.groupby('match_id')['ball_runs'].cumsum()
delivery_df['target_left'] = (delivery_df['total_runs'] + 1) - delivery_df['score']
delivery_df['balls_left']  = 120 - ((delivery_df['over'] - 1)*6 + delivery_df['ball'])

delivery_df['player_dismissed'] = delivery_df['player_dismissed'].fillna(0)
delivery_df['player_dismissed'] = delivery_df['player_dismissed'].apply(lambda x: 1 if x != 0 else 0)
delivery_df['wickets']      = delivery_df.groupby('match_id')['player_dismissed'].cumsum()
delivery_df['wickets_left'] = 10 - delivery_df['wickets']

delivery_df['crr'] = delivery_df['score'] * 6 / (120 - delivery_df['balls_left']).replace(0, np.nan)
delivery_df['rrr'] = delivery_df['target_left'] * 6 / delivery_df['balls_left'].replace(0, np.nan)

delivery_df['result'] = delivery_df.apply(
    lambda row: 1 if row['batting_team'] == row['winner'] else 0, axis=1
)

# -------------------------
# 8. Final Dataset
# -------------------------
model_df = delivery_df[[
    'batting_team','bowling_team','city',
    'score','wickets_left','balls_left',
    'target_left','crr','rrr','result'
]].dropna()

model_df = model_df[model_df['balls_left'] != 0]
model_df = model_df.sample(frac=1, random_state=42)

# -------------------------
# 9. Train-Test Split
# -------------------------
X = model_df.iloc[:,:-1]
y = model_df.iloc[:,-1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 10. Encoding + Model
# -------------------------
trf = ColumnTransformer(
    transformers=[
        ('trf', OneHotEncoder(sparse_output=False, drop='first'),
         ['batting_team','bowling_team','city'])
    ],
    remainder='passthrough'
)

pipe = Pipeline(steps=[
    ('step1', trf),
    ('step2', LogisticRegression(solver='liblinear'))
])

print("Training model...")
pipe.fit(X_train, y_train)

# -------------------------
# 11. Evaluation
# -------------------------
y_pred = pipe.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# -------------------------
# 12. Save Model
# -------------------------
pkl.dump(pipe,                          open('model.pkl','wb'))
pkl.dump(teams,                         open('team.pkl','wb'))
pkl.dump(list(model_df['city'].unique()), open('city.pkl','wb'))

print("Model saved: model.pkl, team.pkl, city.pkl")
print("Now run: python app.py")
