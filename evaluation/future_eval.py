import numpy as np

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


def print_results(name, probabilities, actual):
	accuracy, brier, loss = evaluate(
		probabilities, actual
	)

	print(
		f"{name:35s} | "
		f"Accuracy: {accuracy:.4f} | "
		f"Brier: {brier:.4f} | "
		f"Log loss: {loss:.4f}"
	)


def main():
	data = add_style_features(load_data())

	training, validation, testing = split_data(data)

	future = data[data["split"] == "future_evaluation"].copy()

	if future.empty:
		raise ValueError("No future evaluation games")

	likelihoods = train_bayesian(training)

	params = fit_style_classification(training)

	training = classify_styles(training, params)
	future = classify_styles(future, params)

	rules = build_knowledge_base()

	training["fuzzy_score"], _ = generate_predictions(
		training, rules, "max"
	)

	future["fuzzy_score"], _ = generate_predictions(
		future, rules, "max"
	)

	Y_train = training["home_win"].to_numpy()
	Y_future = future["home_win"].to_numpy()

	print("FUTURE SEASON EVALUATION")
	print("Training games:", len(training))
	print("Future games:", len(future))
	print("Always-home accuracy:", np.mean(Y_future)) #formula 11

	print_results( #formula 11
		"Historical home probability",
		np.full(len(future), np.mean(Y_train)),
		Y_future
	)

	for name, features in [
		("Statistical", STRONG_FEATURES),
		("Statistical + Fuzzy",
		 STRONG_FEATURES + ["fuzzy_score"])
	]:
		print("\n" + name)
		print("-" * 90)

		X_train = training[features].to_numpy()
		X_future = future[features].to_numpy()

		models = [
			("Logistic regression", lr,
			 {"regularization": REGULARIZATION}),

			("Naive Bayes", nb, {}),

			("Decision tree", dt, {})
		]

		for model_name, module, options in models:

			model = module.train(
				X_train, Y_train, **options
			)

			probabilities = module.predict_probability(
				X_future, model
			)[:, 1]

			print_results(
				model_name, probabilities, Y_future
			)

			if name == "Statistical" and module == lr:

				statistical = probabilities

	scores = future["fuzzy_score"].to_numpy()

	print("\nAlternative reasoning methods")
	print("-" * 90)

	weighted = combine_predictions(
		statistical, scores, 0.5
	)

	posterior = bayesian_update(
		statistical, scores, likelihoods
	)

	print_results(
		"Weighted fuzzy reasoning",
		weighted, Y_future
	)

	print_results(
		"Bayesian reasoning",
		posterior, Y_future
	)

	predictions = (scores >= -1e-10).astype(int) #formula 41

	print("\nFuzzy-only accuracy:", #formula 9
		  np.mean(predictions == Y_future))

	print("Fuzzy coverage:", #formula 42
		  np.mean(np.abs(scores) > 1e-10))


if __name__ == "__main__":
	main()