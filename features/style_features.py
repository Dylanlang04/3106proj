


STYLE_METRICS = [
	"shot_volume",
	"shot_volume_allowed",
	"shot_quality",
	"shot_quality_allowed",
	"high_danger_rate",
	"high_danger_rate_allowed",
	"rebound_rate",
	"rebound_rate_allowed",
	"hit_rate",
	"hits_received_rate",
	"takeaway_rate",
	"defensive_turnover_rate"
]
STYLE_FEATURES = ["diff_" + name for name in STYLE_METRICS]

def add_style_features(data):
	data = data.copy()

	for side in ["home_", "away_"]:
		prefix = side + "season_5on5_"
		ice_time = data[prefix + "iceTime"].clip(lower=1)
		
		attempts_for = data[prefix + "shotAttemptsFor"]
		attempts_against = data[prefix + "shotAttemptsAgainst"]

		unblocked_for = data[prefix + "unblockedShotAttemptsFor"].clip(lower=1)
		unblocked_against = data[prefix + "unblockedShotAttemptsAgainst"].clip(lower=1)

		data[side +"shot_volume"] = 3600 * attempts_for / ice_time #formula 29
		data[side + "shot_volume_allowed"] = 3600 * attempts_against / ice_time #formula 29

		data[side + "shot_quality"] = data[prefix + "xGoalsFor"] / unblocked_for #formula 30
		data[side + "shot_quality_allowed"] = data[prefix + "xGoalsAgainst"] / unblocked_against #formula 29
		data[side + "high_danger_rate"] = data[prefix + "highDangerShotsFor"] / unblocked_for #formula 31
		data[side + "high_danger_rate_allowed"] = data[prefix + "highDangerShotsAgainst"] / unblocked_against #formula 29

		data[side + "rebound_rate"] = 3600 * data[prefix + "reboundsFor"] / ice_time #formula 29
		data[side + "rebound_rate_allowed"] = 3600* data[prefix + "reboundsAgainst"] / ice_time #formula 29
		
		data[side + "hit_rate"] = 3600* data[prefix + "hitsFor"] / ice_time #formula 29
		data[side + "hits_received_rate"] = 3600 * data[prefix + "hitsAgainst"] / ice_time #formula 29


		data[side + "takeaway_rate"] = 3600 * data[prefix + "takeawaysFor"] / ice_time #formula 29
		data[side + "defensive_turnover_rate"] = 3600 * data[prefix + "dZoneGiveawaysFor"] / ice_time #formula 29

	for name in STYLE_METRICS:
		data["diff_" + name] = data["home_" + name] - data["away_" + name] #formula 25
	return data



