import pandas as pd

from features.style_features import (
	STYLE_METRICS, STYLE_FEATURES, add_style_features
)

THRESHOLD = 1.0

def fit_style_classification(training):
	parameters = {}
	for name in STYLE_METRICS:
		values = pd.concat([
			training["home_" + name],
			training["away_" + name]
		])
		mean = values.mean() #formula 1
		std = values.std()

		if std == 0:
			std = 1
		parameters[name] = {
			"mean": mean,
			"std": std
		}
	return parameters

def fuzzy_membership(z): #formula 32
	low = (-z).clip(0,1)
	average = (1-abs(z)).clip(0,1)
	high = z.clip(0,1)
	return low, average, high

def classify_styles(data, parameters):
	data = data.copy()
	for side in ["home_", "away_"]:
		for name in STYLE_METRICS:
			mean = parameters[name]["mean"]
			std = parameters[name]["std"]

			z = (data[side+name] - mean) / std #formula 1
			low, average, high = fuzzy_membership(z)
			data[side + name + "_low"] = low
			data[side + name + "_average"] = average
			data[side + name + "_high"] = high
	return data
