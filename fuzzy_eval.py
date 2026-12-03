import numpy as np
from evaluation import load_data, split_data
from style_features import add_style_features
from style_classificiation import fit_style_classification, classify_styles
from knowledge_base import build_knowledge_base
from fuzzy_reasoning import evaluate_matchup



def prepare_data():
	data = load_data()
	data = add_style_features(data)
	training, validation, testing = split_data(data)
	params = fit_style_classification(training)
	training = classify_styles(training, params)
	validation = classify_styles(validation, params)
	return training, validation


def generate_predictions(data, rules):
	scores = []
	activations = []
	for i in range(len(data)):
		game = data.iloc[i]
		score, explanations = evaluate_matchup(game, rules)
		scores.append(score)
		activations.append(len(explanations))

	return np.array(scores), np.array(activations)


def evaluate_fuzzy(data,rules):
	scores, activations = generate_predictions(data,rules)
	actual = data["home_win"].to_numpy()
	non_neutral = np.abs(scores) > 1e-10
	predictions = (scores > 0).astype(int)

	accuracy = np.mean(
		predictions[non_neutral] == actual[non_neutral]
	)

	coverage = np.mean(non_neutral)
	no_rules = np.mean(activations == 0)

	print("games: ", len(data))
	print("non-neutral accuracy:", accuracy)
	print("prediction coverage:", coverage)
	print("neutral rate:", 1-coverage)
	print("no rules activated: ", no_rules)
	print("average activations: ", np.mean(activations))
	print("average avolute score: ", np.mean(np.abs(scores)))
	print("home baseline: ", np.mean(actual))

if __name__ == "__main__":
	training, validation = prepare_data()
	rules = build_knowledge_base()
	evaluate_fuzzy(validation, rules)