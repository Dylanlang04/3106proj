import numpy as np
import pandas as pd

from evaluation.statistical_eval import load_data, split_data
from evaluation.ensemble_eval import generate_model_predictions
from evaluation.combined_eval import evaluate

from features.style_features import add_style_features

'''
	Args:
		training: training games containing statistical and playing-style features.
		games: games to predict.
	Returns:
		predictions: dictionary containing home win probabilities from the six models, four ensembles and two constant probability baselines.
'''
def generate_final_predictions(training, games):

	predictions = generate_model_predictions(
		training, games
	)

	predictions["Accuracy ensemble"] = ( 
		0.8 * predictions["FLR"]
		+ 0.1 * predictions["WF"]
		+ 0.1 * predictions["BR"]
	)

	predictions["Hybrid reasoning ensemble"] = ( 
		0.5 * predictions["WF"]
		+ 0.5 * predictions["BR"]
	)

	predictions["Log loss ensemble"] = ( 
		0.2 * predictions["FLR"]
		+ 0.3 * predictions["WF"]
		+ 0.5 * predictions["BR"]
	)

	predictions["All models ensemble"] = np.mean( 
		[predictions[name] for name in ["LR", "NB", "DT", "FLR", "WF", "BR"]],
		axis=0
	)

	predictions["Historical home probability"] = np.full( 
		len(games),
		training["home_win"].mean()
	)

	predictions["50/50 probability"] = np.full( 
		len(games), 0.5
	)

	return predictions


'''
	Args:
		name: name of the evaluation period.
		predictions: dictionary containing home win probability arrays.
		actual: actual outcomes of all evaluation games.
		mask: boolean array selecting games in the given evaluation period.
	Returns:
		None. Prints the results of each model for the selected period, ordered by accuracy.
'''
def evaluate_period(name, predictions, actual, mask):

	actual = actual[mask]

	print("\n" + name.upper())
	print("Games:", len(actual))
	print(f"Always-home accuracy: {np.mean(actual):.4f}") 
	print("-" * 95)

	results = []

	for model, probabilities in predictions.items():

		accuracy, brier, loss = evaluate(
			probabilities[mask], actual
		)

		results.append(
			(model, accuracy, brier, loss)
		)

	results.sort(
		key=lambda result: result[1],
		reverse=True
	)

	for model, accuracy, brier, loss in results:

		print(
			f"{model:35s} | "
			f"Accuracy: {accuracy:.4f} | "
			f"Brier: {brier:.4f} | "
			f"Log loss: {loss:.4f}"
		)
'''
	Args:
		None
	Returns:
		None. Compares the final models across validation, testing and future evaluation periods.
'''
def main():

	data = add_style_features(load_data())

	training, validation, testing = split_data(data)

	future = data[data["split"] == "future_evaluation"].copy()

	validation = validation.copy()
	testing = testing.copy()

	validation["evaluation_period"] = "validation"
	testing["evaluation_period"] = "testing"
	future["evaluation_period"] = "future"

	games = pd.concat([validation, testing, future], ignore_index=True)

	print("FINAL MODEL COMPARISON")
	print("Training games:", len(training))
	print("Evaluation games:", len(games))
	print("\nTraining models...")

	predictions = generate_final_predictions(
		training, games
	)

	actual = games["home_win"].to_numpy()

	periods = games["evaluation_period"].to_numpy()

	configurations = {
		"Validation - Early 2025/26": periods == "validation",
		"Testing - Remaining 2025/26": periods == "testing",
		"Full 2025/26 Season": periods != "future",
		"2026/27 Season": periods == "future",
		"Overall Testing": periods != "validation",
		"All Evaluation Games": np.ones(len(games), dtype=bool)
	}

	for name, mask in configurations.items():

		evaluate_period(
			name, predictions, actual, mask
		)


if __name__ == "__main__":
	main()