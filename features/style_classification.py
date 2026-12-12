import pandas as pd

from features.style_features import (
	STYLE_METRICS, STYLE_FEATURES, add_style_features
)

THRESHOLD = 1.0


'''
	Args:
		training: training games containing playing-style features.
	Returns:
		parameters: mean and standard deviation of each feature across home and away teams.
'''
def fit_style_classification(training):
	parameters = {}
	for name in STYLE_METRICS:
		values = pd.concat([
			training["home_" + name],
			training["away_" + name]
		])
		mean = values.mean()
		std = values.std()

		if std == 0:
			std = 1
		parameters[name] = {
			"mean": mean,
			"std": std
		}
	return parameters


'''
	Args:
		z: standardized feature values.
	Returns:
		low, average, high: membership values for each feature value.
'''
def fuzzy_membership(z):
	low = (-z).clip(0,1)
	average = (1-abs(z)).clip(0,1)
	high = z.clip(0,1)
	return low, average, high


'''
	Args:
		data: dataframe containing playing-style features.
		parameters: mean and standard deviation of each feature from the training data.
	Returns:
		data: copy of the dataframe with low, average and high membership values for each team's characteristics.
'''
def classify_styles(data, parameters):
	data = data.copy()
	for side in ["home_", "away_"]:
		for name in STYLE_METRICS:
			mean = parameters[name]["mean"]
			std = parameters[name]["std"]

			z = (data[side+name] - mean) / std
			low, average, high = fuzzy_membership(z)
			data[side + name + "_low"] = low
			data[side + name + "_average"] = average
			data[side + name + "_high"] = high
	return data
