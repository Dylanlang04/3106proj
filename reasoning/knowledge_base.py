

'''
	Args:
		expanded: whether to include additional rules using average membership values and reduced weights.
	Returns:
		rules: list of rules for both teams containing names, antecedents, consequents and optional weights.
'''
def build_knowledge_base(expanded=False):
	rules = []

	for team, opponent in [
		("home_", "away_"),
		("away_", "home_")
	]:
		rules.append({
			"name": team + "turnover_exploitation",
			"antecedents": [
				team + "takeaway_rate_high",
				opponent + "defensive_turnover_rate_high"
			],
			"consequent": team + "turnover_advantage"
		})
		rules.append({
			"name": team + "volume_exploitation",
			"antecedents": [
				team + "shot_volume_high",
				opponent + "shot_volume_allowed_high"
			],
			"consequent": team + "volume_advantage"
		})
		rules.append({
			"name": team + "quality_exploitation",
			"antecedents": [
				team + "shot_quality_high",
				opponent + "shot_quality_allowed_high"
			],
			"consequent": team + "quality_advantage"
		})
		rules.append({
			"name": team + "danger_exploitation",
			"antecedents": [
				team + "high_danger_rate_high",
				opponent + "high_danger_rate_allowed_high"
			],
			"consequent": team + "danger_advantage"
		})
		rules.append({
			"name": team + "rebound_exploitation",
			"antecedents": [
				team + "rebound_rate_high",
				opponent + "rebound_rate_allowed_high"
			],
			"consequent": team + "rebound_advantage"
		})
		rules.append({
			"name": team + "offensive_pressure",
			"antecedents": [
				team + "volume_advantage",
				team + "rebound_advantage"
			],
			"consequent": team + "pressure_advantage"
		})
		rules.append({
			"name": team + "turnover_scoring",
			"antecedents": [
				team + "turnover_advantage",
				team + "shot_quality_high"
			],
			"consequent": team + "turnover_scoring_advantage"
		})
	if not expanded:
		return rules
	moderate_rules = []

	for rule in rules:
		antecedents = rule["antecedents"]

		if not all(fact.endswith("_high") for fact in antecedents):
			continue

		for i in range(len(antecedents)):
			modified = antecedents.copy()

			modified[i] = modified[i].replace(
				"_high", "_average"
			)

			moderate_rules.append({
				"name": rule["name"] + "_moderate_" + str(i),
				"antecedents": modified,
				"consequent": rule["consequent"],
				"weight": 0.5
			})

	rules.extend(moderate_rules)
	return rules