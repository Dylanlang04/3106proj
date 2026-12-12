from pathlib import Path

import numpy as np
import pandas as pd

from models import logistic_regression as lr
from features.statistical_features import (
	STRONG_FEATURES, add_statistical_features
)

BASE = Path(__file__).resolve().parent.parent
FEATURES = BASE / "rebuilt" / "pregame_features_rebuilt.csv"
REGULARIZATION = 0.1

'''
	Args:
		None
	Returns:
		data: rebuilt pregame dataset with additional statistical features.
'''
def load_data():
	data = pd.read_csv(FEATURES)
	return add_statistical_features(data)

'''
	Args:
		data: dataframe containing pregame features.
	Returns:
		training, validation, testing: chronological data partitions. The validation cutoff is based on approximately 30% of the 2025-2026 season.
'''
def split_data(data):
	training = data[data["split"] == "train"]
	season = data[data["split"] == "test"] #all games from 2025-2026

	season = season.sort_values(["date", "gameId"])
	cutoff = season.iloc[int(len(season) * 0.30)]["date"]
	validation = season[season["date"] < cutoff]
	testing = season[season["date"] >= cutoff]
	return training, validation, testing

'''
	Args:
		training: dataframe containing training games.
	Returns:
		model: trained logistic regression model using the selected statistical features.
'''
def train_model(training):
	X = training[STRONG_FEATURES].to_numpy()
	Y = training["home_win"].to_numpy()

	return lr.train(X, Y, regularization=REGULARIZATION)

'''
	Args:
		model: trained logistic regression model.
		validation: dataframe containing games to evaluate.
	Returns:
		None. Prints accuracy, Brier score, log loss and the always-home baseline.
'''
def evaluate_model(model, validation):
	X = validation[STRONG_FEATURES].to_numpy()
	Y = validation["home_win"].to_numpy()

	probabilities = lr.predict_probability(X, model)
	predictions = np.argmax(probabilities, axis=1) 


	home_probability = probabilities[:, 1]

	accuracy = np.mean(predictions == Y)

	brier = np.mean((home_probability - Y) ** 2)

	p = np.clip(home_probability, 1e-9, 1- 1e-9)
	log_loss = -np.mean(Y*np.log(p) + (1-Y) * np.log(1-p)) 

	print(f"Accuracy: {accuracy * 100:.2f}%")
	print(f"always predict home: {np.mean(Y) * 100:.2f}%")
	print(f"brier score: {brier:.4f}")
	print(f"Log loss: {log_loss:.4f}")


'''
	Args:
		None
	Returns:
		None. Trains and evaluates the statistical baseline model.
'''
def run_baseline():
	data = load_data()
	training, validation, testing = split_data(data)
	print("Logistic Regression - Statistical model")
	print(f"features: {len(STRONG_FEATURES)}")
	print(f"Training games: {len(training)}")
	print(f"Validation games: {len(validation)}")
	print(f"Reserved testing games: {len(testing)}")

	model = train_model(training)
	evaluate_model(model, validation)


'''
	Args:
		None
	Returns:
		None. Evaluates each development season using earlier seasons for training.
'''
def walk_forward():
	data = load_data()
	training, validation, testing = split_data(data)
	development = pd.concat([training, validation])

	for season in [2023, 2024, 2025]:
		train_games = development[development["season"] < season]
		validation_games = development[development["season"] == season]

		print(f"\nSeason: {season} - {season + 1}")
		print(f"Training games: {len(train_games)}")
		print(f"Validations games: {len(validation_games)}")
		print("-" * 40)

		model = train_model(train_games)
		evaluate_model(model, validation_games)

	print(f"\nReserved testing games were not evaluated")






if __name__ == "__main__":
	run_baseline()