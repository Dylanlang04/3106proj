import numpy as np

from models import logistic_regression as lr

from evaluation.statistical_eval import (
	load_data, split_data, train_model
)
from evaluation.fuzzy_eval import generate_predictions
from evaluation.combined_eval import evaluate

from features.statistical_features import STRONG_FEATURES
from features.style_features import add_style_features
from features.style_classification import (
	fit_style_classification, classify_styles
)

from reasoning.knowledge_base import build_knowledge_base
from reasoning.bayesian_reasoning import fit_bayesian, bayesian_update

'''
	args:
		training: all games in the training split
		games: all games in the test split.
	returns:
		probabilities: LR probabilities of each game.
		scores: fuzzy scores of each game
		actual: actual outcomes of each game
'''
def generate_evidence(training, games):
	model = train_model(training)

	params = fit_style_classification(training)
	games = classify_styles(games, params)

	rules = build_knowledge_base()

	X = games[STRONG_FEATURES].to_numpy()

	probabilities = lr.predict_probability(X, model)[:, 1]

	scores, _ = generate_predictions(
		games, rules, "max"
	)

	actual = games["home_win"].to_numpy()

	return probabilities, scores, actual

'''
	args:
		training: each game from the training split
	returns:
		likelihoods: conditional probabilities of each evidence state
'''
def train_bayesian(training):
	probabilities = []
	scores = []
	outcomes = []

	seasons = sorted(training["season"].unique())

	for season in seasons[1:]:
		previous = training[training["season"] < season]
		current = training[training["season"] == season]

		p, s, y = generate_evidence(previous, current)

		probabilities.extend(p)
		scores.extend(s)
		outcomes.extend(y)

	return fit_bayesian(
		np.array(probabilities),
		np.array(scores),
		np.array(outcomes)
	)

'''
	Args:
		None
	Returns:
		None. Compares statistical and Bayesian reasoning predictions on validation games and prints the learned likelihoods.
'''
def main():
	data = add_style_features(load_data())

	training, validation, testing = split_data(data)

	likelihoods = train_bayesian(training)

	probabilities, scores, actual = generate_evidence(
		training, validation
	)

	posterior = bayesian_update(
		probabilities, scores, likelihoods
	)

	for name, predictions in [
		("Statistical baseline", probabilities),
		("Bayesian reasoning", posterior)
	]:
		accuracy, brier, loss = evaluate(
			predictions, actual
		)

		print("\n" + name)
		print("-" * 40)
		print(f"Accuracy: {accuracy:.4f}")
		print(f"Brier: {brier:.4f}")
		print(f"Log loss: {loss:.4f}")

	print("\nLearned likelihoods:")
	print(np.round(likelihoods, 4))


if __name__ == "__main__":
	main()