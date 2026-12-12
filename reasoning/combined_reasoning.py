import numpy as np
from models.logistic_regression import sigmoid


def combine_predictions(statistical, fuzzy, weight=1.0):
	statistical = np.clip(statistical, 1e-9, 1 - 1e-9)

	log_odds = np.log(statistical / (1 - statistical)) #formula 44 p/1-p

	adjusted = log_odds + weight * fuzzy #formula 45

	return sigmoid(adjusted)