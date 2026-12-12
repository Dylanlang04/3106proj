import numpy as np

from evaluation.statistical_eval import load_data, split_data

from features.style_features import add_style_features
from features.style_classification import (
	fit_style_classification, classify_styles
)

from reasoning.knowledge_base import build_knowledge_base
from reasoning.fuzzy_reasoning import evaluate_matchup


'''
	Args:
		None
	Returns:
		training, validation: data partitions containing statistical features, playing-style features and fuzzy membership values fitted using training data.
'''
def prepare_data():
	data = load_data()
	data = add_style_features(data)
	training, validation, testing = split_data(data)
	params = fit_style_classification(training)
	training = classify_styles(training, params)
	validation = classify_styles(validation, params)
	return training, validation

'''
	Args:
		data: dataframe containing fuzzy membership values.
		rules: rules contained in the knowledge base.
		method: aggregation method (max or mean).
	Returns:
		scores: array of fuzzy scores for each game.
		activations: array containing the number of explained inferred advantages for each game.
'''
def generate_predictions(data, rules, method="max"):
	scores = []
	activations = []

	for i in range(len(data)):
		game = data.iloc[i]
		score, explanations = evaluate_matchup(game, rules, method)
		scores.append(score)
		activations.append(len(explanations))

	return np.array(scores), np.array(activations)

'''
	Args:
		data: dataframe containing games and actual outcomes.
		rules: rules contained in the knowledge base.
		method: aggregation method.
	Returns:
		None. Prints accuracy, coverage and activation statistics. Neutral predictions default to home when calculating overall accuracy.
'''
def evaluate_fuzzy(data, rules, method="max"):
	scores, activations = generate_predictions(data, rules, method)
	actual = data["home_win"].to_numpy()

	non_neutral = np.abs(scores) > 1e-10 
	predictions = (scores > 0).astype(int)

	accuracy = np.mean(
		predictions[non_neutral] == actual[non_neutral]
	)

	coverage = np.mean(non_neutral)
	no_rules = np.mean(activations == 0)

	predictions[~non_neutral] = 1 # neutral games pick home team, 
	overall_accuracy = np.mean(predictions == actual) 

	print("\nAggregation:", method)
	print("Games:", len(data))
	print("Non-neutral accuracy:", accuracy)
	print("Overall accuracy:", overall_accuracy)
	print("Prediction coverage:", coverage)
	print("Neutral rate:", 1 - coverage) 
	print("No rules activated:", no_rules)
	print("Average activations:", np.mean(activations))
	print("Average absolute score:", np.mean(np.abs(scores)))
	print("Home baseline:", np.mean(actual))
	print("Covered home baseline:", np.mean(actual[non_neutral]))
if __name__ == "__main__":
	training, validation = prepare_data()
	rules = build_knowledge_base()

	for method in ["max", "mean"]:
		evaluate_fuzzy(validation, rules, method)