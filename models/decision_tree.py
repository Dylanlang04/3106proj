import numpy as np
from features.statistical_features import STRONG_FEATURES

def gini(Y):
	if len(Y) == 0:
		return 0.0

	p = np.mean(Y)

	return 1 - p**2 - (1 - p)**2 #formula 15


def best_split(X, Y, min_leaf):
	best_gain = 0.0
	best_feature = None
	best_threshold = None

	parent_impurity = gini(Y)
	n = len(Y)

	for feature in range(X.shape[1]):

		values = X[:, feature]

		thresholds = np.unique( #formula 19
			np.quantile(values, np.linspace(0.1, 0.9, 9))
		)

		for threshold in thresholds:
			left = values <= threshold
			right = ~left

			n_left = np.sum(left)
			n_right = np.sum(right)

			if n_left < min_leaf or n_right < min_leaf:
				continue

			impurity = ( # formula 16
				n_left / n * gini(Y[left]) +
				n_right / n * gini(Y[right])
			)

			gain = parent_impurity - impurity #formula 17

			if gain > best_gain:
				best_gain = gain
				best_feature = feature
				best_threshold = threshold

	return best_feature, best_threshold


def train(X, Y, max_depth=4, min_leaf=50, depth=0):

	probability = (np.sum(Y) + 1) / (len(Y) + 2) #formula 18

	node = {
		"probability": probability
	}

	if depth >= max_depth:
		return node

	if len(Y) < 2 * min_leaf:
		return node

	if gini(Y) == 0:
		return node

	feature, threshold = best_split(X, Y, min_leaf)

	if feature is None:
		return node

	left = X[:, feature] <= threshold
	right = ~left

	node["feature"] = feature
	node["threshold"] = threshold
	
	node["left"] = train(
		X[left], Y[left],
		max_depth, min_leaf, depth + 1
	)
	
	node["right"] = train(
		X[right], Y[right],
		max_depth, min_leaf, depth + 1
	)
	
	return node


def predict_game(game, node):

	if "feature" not in node:
		return node["probability"]

	feature = node["feature"]
	threshold = node["threshold"]

	if game[feature] <= threshold:
		return predict_game(game, node["left"])

	return predict_game(game, node["right"])


def predict_probability(X, model):
	home = np.array([
		predict_game(game, model)
		for game in X
	])

	return np.column_stack([1 - home, home]) #formula 7


def predict(X, model):
	return np.argmax( #formula 8
		predict_probability(X, model),
		axis=1
	)