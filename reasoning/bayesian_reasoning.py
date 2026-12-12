import numpy as np

PROBABILITY_BINS = [0.45, 0.55]
EPSILON = 1e-10

'''
	args:
		scores: array of fuzzy scores of each game.
	returns:
		evidence: 
			whether each score infers 
			a home advantage, away, or none (2,0,1), respectively.
'''
def classify_evidence(scores):
	evidence = np.ones(len(scores), dtype=int) #formula 46

	evidence[scores < -EPSILON] = 0
	evidence[scores > EPSILON] = 2

	return evidence



'''
	args:
		probabilities: predicted probabilities from a LR model
		scores: fuzzy scores of each game
		actual: actual results.
	returns:
		likelihoods: 
			conditional probabilities of any given state 
			P(Evidence | Outcome, Statistical Group (Bin))
			(bin, outcome, evidence)
'''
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

'''
	args:
		probabilities: learned probabilities from a LR model
		scores: fuzzy score of each game
		likelihoods:
			conditional probabilities of any given state
			(bin, outcome, evidence)
		returns:
			posterior: 
				updated home win probabilities after adding fuzzy evidence.

'''
def bayesian_update(probabilities, scores, likelihoods):
	groups = np.digitize( #formula 46
		probabilities, PROBABILITY_BINS
	)

	evidence = classify_evidence(scores)

	home_likelihood = likelihoods[ #P(E|H,O)
		groups, 1, evidence
	]

	away_likelihood = likelihoods[#P(E|A,O)
		groups, 0, evidence
	]

	home = home_likelihood * probabilities #formula 48 P(H)P(E|H,O)
	away = away_likelihood * (1 - probabilities) #P(A)P(E|A,O)

	posterior = home / (home + away)

	return posterior