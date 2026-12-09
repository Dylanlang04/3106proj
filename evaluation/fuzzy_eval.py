import numpy as np

from evaluation.statistical_eval import load_data, split_data

from features.style_features import add_style_features
from features.style_classification import (
	fit_style_classification, classify_styles
)

from reasoning.knowledge_base import build_knowledge_base
from reasoning.fuzzy_reasoning import evaluate_matchup



def prepare_data():
	data = load_data()
	data = add_style_features(data)
	training, validation, testing = split_data(data)
	params = fit_style_classification(training)
	training = classify_styles(training, params)
	validation = classify_styles(validation, params)
	return training, validation


def generate_predictions(data, rules, method="max"):
	scores = []
	activations = []

	for i in range(len(data)):
		game = data.iloc[i]
		score, explanations = evaluate_matchup(game, rules, method)
		scores.append(score)
		activations.append(len(explanations))

	return np.array(scores), np.array(activations)


def evaluate_fuzzy(data, rules, method="max"):
	scores, activations = generate_predictions(data, rules, method)
	actual = data["home_win"].to_numpy()

	non_neutral = np.abs(scores) > 1e-10 #formula 41
	predictions = (scores > 0).astype(int)

	accuracy = np.mean( #formula 9
		predictions[non_neutral] == actual[non_neutral]
	)

	coverage = np.mean(non_neutral) #formula 42
	no_rules = np.mean(activations == 0) #formula 43

	predictions[~non_neutral] = 1 # neutral games pick home team, formula 41
	overall_accuracy = np.mean(predictions == actual) #formula 9

	print("\nAggregation:", method)
	print("Games:", len(data))
	print("Non-neutral accuracy:", accuracy)
	print("Overall accuracy:", overall_accuracy)
	print("Prediction coverage:", coverage)
	print("Neutral rate:", 1 - coverage) #formula 42
	print("No rules activated:", no_rules)
	print("Average activations:", np.mean(activations)) #formula 43
	print("Average absolute score:", np.mean(np.abs(scores))) #formula 43
	print("Home baseline:", np.mean(actual)) #formula 11
	print("Covered home baseline:", np.mean(actual[non_neutral])) #formula 11

if __name__ == "__main__":
	training, validation = prepare_data()
	rules = build_knowledge_base()

	for method in ["max", "mean"]:
		evaluate_fuzzy(validation, rules, method)