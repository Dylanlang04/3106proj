import numpy as np

from models import logistic_regression as lr

from evaluation.statistical_eval import (
	load_data, split_data, train_model, REGULARIZATION
)
from evaluation.fuzzy_eval import prepare_data, generate_predictions

from features.statistical_features import STRONG_FEATURES
from reasoning.knowledge_base import build_knowledge_base
from reasoning.combined_reasoning import combine_predictions


def evaluate(probabilities, actual):
	predictions = (probabilities > 0.5).astype(int) #formula 8

	accuracy = np.mean(predictions == actual) #formula 9
	brier = np.mean((probabilities - actual) ** 2)  #formula 10

	p = np.clip(probabilities, 1e-9, 1 - 1e-9)

	log_loss = -np.mean( #formula 4
		actual * np.log(p) +
		(1 - actual) * np.log(1 - p)
	)

	return accuracy, brier, log_loss


def main():
	training, validation = prepare_data()

	model = train_model(training)
	rules = build_knowledge_base()

	X = validation[STRONG_FEATURES].to_numpy()
	actual = validation["home_win"].to_numpy()

	statistical = lr.predict_probability(X, model)[:, 1]

	accuracy, brier, loss = evaluate(statistical, actual)

	print("Statistical baseline")
	print(f"Accuracy: {accuracy:.4f}")
	print(f"Brier: {brier:.4f}")
	print(f"Log loss: {loss:.4f}")

	for method in ["max", "mean"]:
		fuzzy, _ = generate_predictions(
			validation, rules, method
		)

		print("\nAggregation:", method)

		for weight in [0.25, 0.5, 1, 2, 3, 5, 10]:
			combined = combine_predictions(
				statistical, fuzzy, weight
			)

			accuracy, brier, loss = evaluate(
				combined, actual
			)

			print(
				f"Weight: {weight:5.2f} | "
				f"Accuracy: {accuracy:.4f} | "
				f"Brier: {brier:.4f} | "
				f"Log loss: {loss:.4f}"
			)


if __name__ == "__main__":
	main()