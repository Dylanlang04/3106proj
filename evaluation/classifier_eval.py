import numpy as np

from models import logistic_regression as lr
from models import naive_bayes as nb
from models import decision_tree as dt

from evaluation.statistical_eval import REGULARIZATION
from evaluation.fuzzy_eval import prepare_data, generate_predictions
from evaluation.combined_eval import evaluate

from features.statistical_features import STRONG_FEATURES
from reasoning.knowledge_base import build_knowledge_base

'''
	Args:
		model_name: name of the model to display.
		model: module containing the training and prediction functions.
		training: training games.
		validation: validation games.
		features: selected feature column names.
	Returns:
		None. Trains the model and prints its validation metrics.
'''
def evaluate_classifier(
	model_name, 
	model, 
	training, 
	validation, 
	features
):
	X_train = training[features].to_numpy()
	Y_train = training["home_win"].to_numpy()

	X_val = validation[features].to_numpy()
	Y_val = validation["home_win"].to_numpy()

	probabilities = model.predict_probability(
		X_val, model.train(X_train, Y_train)
	)[:, 1]

	accuracy, brier, loss = evaluate(
		probabilities, Y_val
	)

	print(f"{model_name:30s} | "
		  f"Accuracy: {accuracy:.4f} | "
		  f"Brier: {brier:.4f} | "
		  f"Log loss: {loss:.4f}")

'''
	Args:
		None
	Returns:
		None. Compares the three statistical classifiers with and without the fuzzy score.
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
		"Statistical": STRONG_FEATURES,
		"Statistical + Fuzzy":
			STRONG_FEATURES + ["fuzzy_score"]
	}

	for name, features in experiments.items():

		print("\n" + name)
		print("-" * 80)

		X_train = training[features].to_numpy()
		Y_train = training["home_win"].to_numpy()

		X_val = validation[features].to_numpy()
		Y_val = validation["home_win"].to_numpy()

		model = lr.train(
			X_train, Y_train,
			regularization=REGULARIZATION
		)

		probabilities = lr.predict_probability(
			X_val, model
		)[:, 1]

		accuracy, brier, loss = evaluate(
			probabilities, Y_val
		)

		print(f"{'Logistic Regression':30s} | "
			  f"Accuracy: {accuracy:.4f} | "
			  f"Brier: {brier:.4f} | "
			  f"Log loss: {loss:.4f}")

		evaluate_classifier(
			"Naive Bayes", nb,
			training, validation, features
		)

		evaluate_classifier(
			"Decision Tree", dt,
			training, validation, features
		)


if __name__ == "__main__":
	main()