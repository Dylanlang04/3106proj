import numpy as np

from models import logistic_regression as lr

from evaluation.statistical_eval import (
	load_data, split_data, REGULARIZATION
)
from evaluation.fuzzy_eval import prepare_data, generate_predictions
from evaluation.combined_eval import evaluate

from features.statistical_features import STRONG_FEATURES
from features.style_features import STYLE_FEATURES, add_style_features
from features.style_classification import (
	fit_style_classification, classify_styles
)

from reasoning.knowledge_base import build_knowledge_base

'''
	Args:
		training: training games.
		validation: validation games.
		features: selected feature column names.
	Returns:
		None. Trains a logistic regression model and prints its validation metrics.
'''
def evaluate_features(training, validation, features):
	X_train = training[features].to_numpy()
	Y_train = training["home_win"].to_numpy()

	X_val = validation[features].to_numpy()
	Y_val = validation["home_win"].to_numpy()

	model = lr.train(
		X_train,
		Y_train,
		regularization=REGULARIZATION
	)

	probabilities = lr.predict_probability(X_val, model)[:, 1]

	accuracy, brier, loss = evaluate(probabilities, Y_val)

	print(f"Features: {len(features)}")
	print(f"Accuracy: {accuracy:.4f}")
	print(f"Brier: {brier:.4f}")
	print(f"Log loss: {loss:.4f}")

'''
	Args:
		None
	Returns:
		None. Compares the four combinations of statistical features, playing-style features and fuzzy scores.
'''
def main():
	training, validation = prepare_data()
	rules = build_knowledge_base()

	training["fuzzy_score"], _ = generate_predictions(
		training, rules, "max"
	)

	validation["fuzzy_score"], _ = generate_predictions(
		validation, rules, "max"
	)

	experiments = {
		"Statistical baseline": STRONG_FEATURES,

		"Statistical + Style":
			STRONG_FEATURES + STYLE_FEATURES,

		"Statistical + Fuzzy":
			STRONG_FEATURES + ["fuzzy_score"],

		"Statistical + Style + Fuzzy":
			STRONG_FEATURES + STYLE_FEATURES + ["fuzzy_score"]
	}

	for name, features in experiments.items():
		print("\n" + name)
		print("-" * 40)

		evaluate_features(training, validation, features)


if __name__ == "__main__":
	main()