import numpy as np
from models.logistic_regression import sigmoid

'''
	Args:
		statistical: original home win probability or array of probabilities.
		fuzzy: fuzzy advantage score or array of scores.
		weight: weight assigned to the fuzzy score.
	Returns:
		adjusted home win probability after introducing the fuzzy score to the log odds.
'''
def combine_predictions(statistical, fuzzy, weight=1.0):
	statistical = np.clip(statistical, 1e-9, 1 - 1e-9)

	log_odds = np.log(statistical / (1 - statistical)) 

	adjusted = log_odds + weight * fuzzy 

	return sigmoid(adjusted)