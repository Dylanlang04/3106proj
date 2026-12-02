from pathlib import Path
import numpy as np
import pandas as pd
#this is unused atm and setaside
BASE = Path(__file__).resolve().parent
FEATURES = BASE / "rebuilt" / "pregame_features_rebuilt.csv"



BASE_FEATURES = [
	"diff_all_goalsFor",
	"diff_all_goalsAgainst",
	"diff_all_xGoalsFor",
	"diff_all_xGoalsAgainst",
	"diff_all_shotsOnGoalFor",
	"diff_all_shotsOnGoalAgainst",
	"diff_5on4_goalsFor",
	"diff_4on5_goalsAgainst",
	"diff_winRate"
]



def train(X, Y):
	model = {}
	for outcome in [0,1]:
		games = X[Y == outcome]
		probability = len(games) / len(X)
		mean = games.mean(axis=0)
		variance = games.var(axis=0)

		variance = np.maximum(variance, 1e-9)

		model[outcome] = {
			"probability": probability,
			"mean": mean,
			"variance": variance
		}

	return model


def gaussian(x, mean, variance):
	c = -0.5 * np.log(2 * np.pi * variance)
	exp = - (x-mean) ** 2 / (2 * variance)
	return c + exp



def predict_probability(X, model):
	probabilities = []
	for game in X:
		scores = []

		for outcome in [0,1]:
			parameters = model[outcome]
			score = np.log(parameters["probability"])

			likelihoods = gaussian(game, parameters["mean"], parameters["variance"])

			score += np.sum(likelihoods)
			scores.append(score)

		scores = np.array(scores)
		scores = np.exp(scores - np.max(scores))

		probabilities.append(scores/np.sum(scores))

	return np.array(probabilities)

def predict(X, model):
	probabilities = predict_probability(X, model)
	return np.argmax(probabilities, axis=1)


def split_data(data):
	training = data[data["split"] == "train"]
	season = data[data["split"] == "test"]
	season = season.sort_values(["date", "gameId"])

	cutoff = season.iloc[int(len(season) * 0.30)]["date"]
	validation = season[season["date"] < cutoff]
	testing = season[season["date"] >= cutoff]

	return training, validation, testing

def run_baseline():
	data = pd.read_csv(FEATURES)
	training, validation, testing = split_data(data)

	Xtrain = training[BASE_FEATURES].to_numpy()
	Ytrain = training["home_win"].to_numpy()
	Xval = validation[BASE_FEATURES].to_numpy()
	Yval = validation["home_win"].to_numpy()

	model = train(Xtrain, Ytrain)
	probabilties = predict_probability(Xval, model)
	predictions = np.argmax(probabilties, axis=1)

	accuracy = np.mean(predictions == Yval)
	home_baseline = np.mean(Yval == 1)
	brier = np.mean((probabilties[:, 1] - Yval) ** 2)

	print("Naive Bayes - Stat baseline")
	print(f"Training games: {len(training)}")
	print(f"Validation games: {len(validation)}")
	print(f"Reserved testing games: {len(testing)}")
	print(f"Accuracy: {accuracy * 100:.2f}%")
	print(f"Always predict home: {home_baseline * 100:.2f}%")
	print(f"Brier score: {brier:.4f}")

if __name__ == "__main__":
	run_baseline()
