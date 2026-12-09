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


def output_membership(): #formula 36
	x = np.linspace(-1, 1, 201)
	away = np.clip(-x, 0, 1)
	neutral = 1 - np.abs(x)
	home = np.clip(x, 0, 1)
	return x, away, neutral, home

def aggregate_output(home_strength, away_strength):
	x, away, neutral, home = output_membership()
	neutral_strength = 1- max(home_strength, away_strength) #formula 37

	clipped_home = np.minimum(home, home_strength) #formula 38
	clipped_away = np.minimum(away, away_strength)
	clipped_neutral = np.minimum(neutral, neutral_strength)

	combined = np.maximum(clipped_home, clipped_away) #formula 39
	combined = np.maximum(combined, clipped_neutral)

	return x, combined

def defuzzify(x, combined): #formula, weighted defuzzification
	if np.sum(combined) == 0:
		return 0.0

	score = np.sum(x * combined) / np.sum(combined) # pos = home advantage, formula 40

	if abs(score) < 1e-10:
		return 0.0

	return round(score, 10)

def evaluate_matchup(game, rules, method="max"):
	memory, explanations = reason_matchup(game, rules)
	home_strength, away_strength = aggregate_advantages(memory, method)
	x, combined = aggregate_output(home_strength, away_strength)
	score = defuzzify(x, combined)
	return score, explanations