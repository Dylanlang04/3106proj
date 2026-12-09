import numpy as np

from itertools import combinations, combinations_with_replacement

from models import logistic_regression as lr
from models import decision_tree as dt
from models import naive_bayes as nb

from evaluation.statistical_eval import (
	load_data, split_data, REGULARIZATION
)
from evaluation.fuzzy_eval import generate_predictions
from evaluation.bayesian_eval import train_bayesian
from evaluation.combined_eval import evaluate

from features.statistical_features import STRONG_FEATURES
from features.style_features import add_style_features
from features.style_classification import (
	fit_style_classification, classify_styles
)

from reasoning.knowledge_base import build_knowledge_base
from reasoning.combined_reasoning import combine_predictions
from reasoning.bayesian_reasoning import bayesian_update

def evaluate_weighted_combinations(predictions, actual):

	results = []
	names = list(predictions.keys())

	matrix = np.array([predictions[name] for name in names])

	for combination in combinations_with_replacement(
		range(len(names)), 10
	): #formula 49

		weights = np.bincount( #formula 49
			combination,
			minlength=len(names)
		) / 10

		probabilities = weights @ matrix #formula 48

		accuracy, brier, loss = evaluate(probabilities, actual)

		results.append({
			"models": tuple(
				f"{name}:{weight:.1f}"
				for name, weight in zip(names, weights)
				if weight > 0
			),
			"accuracy": accuracy,
			"brier": brier,
			"loss": loss
		})

	return results

def generate_model_predictions(training, games):

	likelihoods = train_bayesian(training)

	params = fit_style_classification(training)

	training = classify_styles(training, params)
	games = classify_styles(games, params)

	rules = build_knowledge_base()

	training["fuzzy_score"], _ = generate_predictions(
		training, 
		rules, 
		"max"
	)

	games["fuzzy_score"], _ = generate_predictions(
		games, 
		rules, 
		"max"
	)

	X_train = training[STRONG_FEATURES].to_numpy()
	X = games[STRONG_FEATURES].to_numpy()

	Y_train = training["home_win"].to_numpy()

	predictions = {}

	#Logistic regression
	model = lr.train(
		X_train, 
		Y_train,
		regularization=REGULARIZATION
	)

	predictions["LR"] = lr.predict_probability(
		X, model
	)[:, 1]

	#Naive Bayes
	model = nb.train(X_train, Y_train)

	predictions["NB"] = nb.predict_probability(
		X, model
	)[:, 1]

	#Decision tree
	model = dt.train(X_train, Y_train)

	predictions["DT"] = dt.predict_probability(
		X, model
	)[:, 1]

	#Fuzzy-enhanced logistic regression
	features = STRONG_FEATURES + ["fuzzy_score"]

	model = lr.train(
		training[features].to_numpy(),
		Y_train,
		regularization=REGULARIZATION
	)

	predictions["FLR"] = lr.predict_probability(
		games[features].to_numpy(), model
	)[:, 1]

	scores = games["fuzzy_score"].to_numpy()

	#Weighted fuzzy reasoning
	predictions["WF"] = combine_predictions(
		predictions["LR"], scores, 0.5
	)

	#Bayesian reasoning
	predictions["BR"] = bayesian_update(
		predictions["LR"], scores, likelihoods
	)

	return predictions
def evaluate_selected_ensembles(training, games):

	predictions = generate_model_predictions(
		training, games
	)

	actual = games["home_win"].to_numpy()

	configurations = {
		"Logistic regression": {
			"LR": 1.0
		},
		"Naive Bayes": {
			"NB": 1.0
		},
		"Decision tree": {
			"DT": 1.0
		},
		"Fuzzy-enhanced LR": {
			"FLR": 1.0
		},
		"Weighted fuzzy reasoning": {
			"WF": 1.0
		},
		"Bayesian reasoning": {
			"BR": 1.0
		},
		"Best accuracy ensemble": {
			"FLR": 0.8,
			"WF": 0.1,
			"BR": 0.1
		},
		"Best Brier ensemble": {
			"WF": 0.5,
			"BR": 0.5
		},
		"Best log loss ensemble": {
			"FLR": 0.2,
			"WF": 0.3,
			"BR": 0.5
		},
		"All six models": {
			name: 1 / 6 for name in predictions #formula 48
		}
	}

	print("Games:", len(games))
	print("Always-home accuracy:", np.mean(actual)) #formula 11
	print("-" * 90)

	for name, weights in configurations.items():

		probabilities = sum(predictions[model] * weight for model, weight in weights.items()) #formula 48

		accuracy, brier, loss = evaluate(
			probabilities,
			actual
		)

		print(
			f"{name:35s} | "
			f"Accuracy: {accuracy:.4f} | "
			f"Brier: {brier:.4f} | "
			f"Log loss: {loss:.4f}"
		)
def evaluate_combinations(predictions, actual):

	results = []
	names = list(predictions.keys())

	for size in range(1, len(names) + 1):

		for selected in combinations(names, size):

			probabilities = np.mean([predictions[name] for name in selected], axis=0) #formula 48

			accuracy, brier, loss = evaluate(
				probabilities,
				actual
			)

			results.append({
				"models": selected,
				"accuracy": accuracy,
				"brier": brier,
				"loss": loss
			})

	return results

def print_results(results, metric, count=15):

	ranked = sorted(
		results,
		key=lambda result: result[metric],
		reverse=(metric == "accuracy")
	)

	print(f"\nTop {count} by {metric}")
	print("-" * 90)

	for result in ranked[:count]:

		name = " + ".join(result["models"])

		print(
			f"{name:35s} | "
			f"Accuracy: {result['accuracy']:.4f} | "
			f"Brier: {result['brier']:.4f} | "
			f"Log loss: {result['loss']:.4f}"
		)


def main():

	data = add_style_features(load_data())

	training, validation, testing = split_data(data)

	print("Generating model predictions...")

	predictions = generate_model_predictions(
		training,
		validation
	)

	actual = validation["home_win"].to_numpy()

	results = evaluate_combinations(
		predictions,
		actual
	)

	print("Validation games:", len(validation))
	print("Combinations tested:", len(results))
	print("Home baseline:", np.mean(actual)) #formula 11

	print_results(results, "accuracy")
	print_results(results, "brier")
	print_results(results, "loss")

	print("\nAll six models combined:")

	for result in results:
		if len(result["models"]) == 6:
			print(result)
	print("\nWEIGHTED ENSEMBLE EVALUATION")

	weighted_results = evaluate_weighted_combinations(
		predictions,
		actual
	)

	print("Configurations tested:", len(weighted_results))

	print_results(weighted_results, "accuracy", 10)
	print_results(weighted_results, "brier", 10)
	print_results(weighted_results, "loss", 10)
	print("\nTEST DATASET EVALUATION")

	evaluate_selected_ensembles(
		training,
		testing
	)

	print("\nFUTURE DATASET EVALUATION")

	future = data[data["split"] == "future_evaluation"].copy()

	evaluate_selected_ensembles(
		training,
		future
	)

if __name__ == "__main__":
	main()
