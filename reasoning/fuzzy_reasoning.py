import numpy as np

from features.style_features import STYLE_METRICS
from reasoning.knowledge_base import build_knowledge_base
from reasoning.inference_engine import forward_chain


ADVANTAGES = [
	"turnover_advantage",
	"volume_advantage",
	"quality_advantage",
	"danger_advantage",
	"rebound_advantage",
	"pressure_advantage",
	"turnover_scoring_advantage"
]


def build_facts(game):
	facts = {}
	for side in ["home_", "away_"]:
		for name in STYLE_METRICS:
			for membership in ["low", "average", "high"]:
				column = side + name + "_" + membership
				facts[column] = game[column]
	return facts


def reason_matchup(game, rules):
	facts = build_facts(game)
	memory, explanations = forward_chain(facts, rules)
	return memory, explanations


def get_advantages(memory, side):
	advantages = {}
	for name in ADVANTAGES:
		advantages[name] = memory.get(side + name, 0.0)

	return advantages


def aggregate_advantages(memory, method="max"):
	home = get_advantages(memory, "home_")
	away = get_advantages(memory, "away_")

	if method == "max": #formula 35
		home_strength = max(home.values())
		away_strength = max(away.values())

	elif method == "mean":
		home_strength = np.mean(list(home.values()))
		away_strength = np.mean(list(away.values()))

	else: #not needed anymore
		raise ValueError("Invalid aggregation method")

	return home_strength, away_strength

'''
	Args:
		None
	Returns:
		x: an array of 201 values from -1, 1
		away: away advantage membership values, decreasing from 1 to 0.
		neutral: neutral membership values, peaking at 1 when x = 0.
		home: home advantage membership values, increasing from 0 to 1.
'''
def output_membership(): #formula 36
	x = np.linspace(-1, 1, 201)
	away = np.clip(-x, 0, 1)
	neutral = 1 - np.abs(x)
	home = np.clip(x, 0, 1)
	return x, away, neutral, home


'''
	Args:
		home_strength: Scalar, inferred home advantage
		away_stength: Scalar, inferred away advantage.
	returns:
		x: an array of 201 values from -1, 1
		combined: 
			aggregated output membership values, produce by clipping each output
			membership function by its respective strength and taking the max of 
			each element.
'''
def aggregate_output(home_strength, away_strength):
	x, away, neutral, home = output_membership()
	neutral_strength = 1- max(home_strength, away_strength) #formula 37

	clipped_home = np.minimum(home, home_strength) #formula 38
	clipped_away = np.minimum(away, away_strength)
	clipped_neutral = np.minimum(neutral, neutral_strength)

	combined = np.maximum(clipped_home, clipped_away) #formula 39
	combined = np.maximum(combined, clipped_neutral)

	return x, combined
'''
	args:
		x: an array of 201 values from -1, 1 
		combined: aggregated output membership values.
	returns:
		score: 
			defuzzified advantage score between -1 and 1 calculated using 
			defuzzification.
			- value = away advantager
			+ value = home advantage
			0 = neutral prediction.
'''
def defuzzify(x, combined): #formula, weighted defuzzification
	if np.sum(combined) == 0:
		return 0.0

	score = np.sum(x * combined) / np.sum(combined) # pos = home advantage, formula 40

	if abs(score) < 1e-10:
		return 0.0

	return round(score, 10)


'''
	args:
		game: game row containing stats and features.
		rules: rules contained in the knowledge base.
	returns:
		score: defuzzified advantage score for given game.
		explanations: rules applied during fuzzy inference.
'''
def evaluate_matchup(game, rules, method="max"):
	memory, explanations = reason_matchup(game, rules)
	home_strength, away_strength = aggregate_advantages(memory, method)
	x, combined = aggregate_output(home_strength, away_strength)
	score = defuzzify(x, combined)
	return score, explanations