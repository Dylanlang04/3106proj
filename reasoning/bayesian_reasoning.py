import numpy as np

PROBABILITY_BINS = [0.45, 0.55]
EPSILON = 1e-10

def classify_evidence(scores):
	evidence = np.ones(len(scores), dtype=int) #formula 46

	evidence[scores < -EPSILON] = 0
	evidence[scores > EPSILON] = 2

	return evidence


def fit_bayesian(probabilities, scores, actual):
	groups = np.digitize( #formula 46
		probabilities, PROBABILITY_BINS
	)

	evidence = classify_evidence(scores)

	counts = np.ones((3, 2, 3)) #formula 18

	for i in range(len(actual)):
		group = groups[i]
		outcome = int(actual[i])
		state = evidence[i]

		counts[group, outcome, state] += 1

	likelihoods = counts / counts.sum( #formula 18
		axis=2, keepdims=True
	)

	return likelihoods


def bayesian_update(probabilities, scores, likelihoods):
	groups = np.digitize( #formula 46
		probabilities, PROBABILITY_BINS
	)

	evidence = classify_evidence(scores)

	home_likelihood = likelihoods[
		groups, 1, evidence
	]

	away_likelihood = likelihoods[
		groups, 0, evidence
	]

	home = home_likelihood * probabilities #formula 48
	away = away_likelihood * (1 - probabilities)

	posterior = home / (home + away)

	return posterior