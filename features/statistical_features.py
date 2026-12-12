STRONG_FEATURES = [
	"diff_all_goalsFor",
	"diff_all_goalsAgainst",
	"diff_all_xGoalsFor",
	"diff_all_xGoalsAgainst",
	"diff_all_shotsOnGoalFor",
	"diff_all_shotsOnGoalAgainst",
	"diff_5on4_goalsFor",
	"diff_4on5_goalsAgainst",
	"diff_winRate", 
	"diff_prior5_winRate", 
	"diff_prior5_all_xGoalsFor", 
	"diff_prior5_all_xGoalsAgainst", 
	"diff_season_winRate", 
	"diff_season_all_goalsFor", 
	"diff_season_all_goalsAgainst", 
	"diff_season_all_xGoalsFor", 
	"diff_season_all_xGoalsAgainst", 
	"diff_elo", 
	"diff_rest_days", 
	"diff_back_to_back", 
	"diff_save_rate", 
	"diff_shooting_rate", 
	"diff_goals_saved", 
	"diff_pp_goals_per60", 
	"diff_pk_goals_allowed_per60"
]


'''
	Args:
		data: dataframe containing pregame statistics for both teams.
	Returns:
		data: copy of the dataframe with additional statistical features and their home-away differences.
'''
def add_statistical_features(data):
	data = data.copy()
	names = ["save_rate", "shooting_rate", "goals_saved", "pp_goals_per60", "pk_goals_allowed_per60"]
	for side in ["home_", "away_"]:
		goals_for = data[side + "season_all_goalsFor"]
		goals_against = data[side + "season_all_goalsAgainst"]
		shots_for = data[side + "season_all_shotsOnGoalFor"]
		shots_against = data[side + "season_all_shotsOnGoalAgainst"]

		data[side + "save_rate"] = 1 - goals_against / shots_against.clip(lower=1) 
		data[side + "shooting_rate"] = goals_for / shots_for.clip(lower=1) 
		data[side+ "goals_saved"] = data[side + "season_all_xGoalsAgainst"] - goals_against 

		data[side + "pp_goals_per60"] = 3600 * data[side + "season_5on4_goalsFor"] / data[side + "season_5on4_iceTime"].clip(lower=1)
		data[side + "pk_goals_allowed_per60"] = 3600 * data[side + "season_4on5_goalsAgainst"] / data[side + "season_4on5_iceTime"].clip(lower=1) 

	for name in names:
		data["diff_" + name] = data["home_" + name] - data["away_" + name] 
	return data




