from pathlib import Path

import json
import time
import pandas as pd
import requests

from models.elo import add_elo

BASE = Path(__file__).resolve().parent.parent
RAW_FILE = BASE / 'data' / 'raw' / 'all_teams.csv'
OUTPUT = BASE / 'rebuilt'
CACHE = BASE / 'nhl_api_cache'
SEASONS = [2022, 2023, 2024, 2025, 2026]
WINDOW = 10
MIN_GAMES = 5


METRICS = {
	"all" : [
		"goalsFor", "goalsAgainst", "xGoalsFor", "xGoalsAgainst", "shotsOnGoalFor", "shotsOnGoalAgainst", "shotAttemptsFor", "shotAttemptsAgainst",
		
	],
	"5on5": ["xGoalsFor", "xGoalsAgainst", "shotAttemptsFor", "shotAttemptsAgainst", "highDangerShotsFor", "highDangerShotsAgainst",
			#style related
			"iceTime", "unblockedShotAttemptsFor", "unblockedShotAttemptsAgainst", "reboundsFor", "reboundsAgainst", "hitsFor", "hitsAgainst", "takeawaysFor", "dZoneGiveawaysFor"
	],
	"5on4": ["xGoalsFor", "goalsFor", "shotsOnGoalFor", "iceTime"],
	"4on5": ["xGoalsAgainst", "goalsAgainst", "shotsOnGoalAgainst", "iceTime"],
}

'''
	Args:
		None
	Returns:
		data: MoneyPuck dataset filtered to the selected regular seasons and situations, with formatted dates.
'''
def load_data():
	data = pd.read_csv(RAW_FILE, low_memory=False, dtype={"gameId": str})
	data = data[data["season"].isin(SEASONS)]
	data = data[data["gameId"].str[4:6] == "02"] # regular season
	data = data[data["situation"].isin(METRICS)].copy()
	data["date"] = pd.to_datetime(data["gameDate"], format="%Y%m%d")
	data["home_or_away"] = data["home_or_away"].str.upper()
	return data

'''
	Args:
		data: dataframe containing records for the selected game situations.
	Returns:
		teams: dataframe containing one record per team per game.
		stats: names of the selected situation-specific statistics.
'''
def combine_situations(data):
	keys = ["gameId", "team"]
	details = keys + ["opposingTeam", "date", "season", "home_or_away"]
	teams = data[data["situation"] == "all"][details].copy()
	stats = []

	for situation, metrics in METRICS.items():
		rows = data[data["situation"] == situation][keys + metrics].copy()
		for metric in metrics:
			name = situation + '_' + metric
			rows = rows.rename(columns={metric: name})
			rows[name] = pd.to_numeric(rows[name])#
			stats.append(name)
		teams = teams.merge(rows, on=keys, how='outer', validate='one_to_one')
	if teams.isna().any().any(): ##not needed anymore
		raise ValueError("Ruh roh, missing game/stat")
	teams = teams.sort_values(["date", "gameId", "team"]).reset_index(drop=True)
	return teams, stats


'''
	Args:
		teams: dataframe containing each game played by each team.
	Returns:
		games: dataframe containing the paired home and away records for each game.
'''
def pair_games(teams):
	home = teams[teams["home_or_away"] == "HOME"]
	away = teams[teams["home_or_away"] == "AWAY"]
	games = home.merge(away, on="gameId", suffixes=("_home", "_away"), validate="one_to_one")

	if len(games) * 2 != len (teams): ## not needed anymore.
		raise ValueError("ruh roh, missing team game")

	checks = [("team_home", "opposingTeam_away"), ("team_away", "opposingTeam_home"), ("date_home", "date_away"), ("season_home", "season_away"), ("all_goalsFor_home", "all_goalsAgainst_away"), ("all_goalsFor_away", "all_goalsAgainst_home")]

	for left, right in checks:
		if not (games[left] == games[right]).all():
			raise ValueError("ruh roh, Incosistencyyyyyy, " + left)
	return games



'''
	Args:
		game_id: NHL game identifier.
	Returns:
		home, away: official final scores obtained from the NHL API or the local cache.
'''
def official_score(game_id):
	path = CACHE / f"{game_id}.json"
	if path.exists():
		result = json.loads(path.read_text(encoding="utf-8"))
	else:
		url = f"https://api-web.nhle.com/v1/gamecenter/{game_id}/landing"
		response = requests.get(url, timeout =25)
		response.raise_for_status()
		result = response.json()
		time.sleep(0.1)

	home = result["homeTeam"]["score"]
	away = result["awayTeam"]["score"]

	if result["gameState"] not in ["FINAL", "OFF"] or home == away: 
		raise ValueError("ruh roh, no conf winnerrrr")
	if not path.exists():
		path.write_text(json.dumps(result), encoding="utf-8")
	return home, away

'''
	Args:
		games: dataframe containing paired home and away game records.
	Returns:
		audit: dataframe containing actual outcomes, MoneyPuck scores, recovered official scores and their sources.
'''
def find_winners(games):
	audit = games[["gameId", "date_home", "team_home", "team_away", "all_goalsFor_home", "all_goalsFor_away"]].copy()
	audit.columns = ["gameId", "date", "home_team", "away_team", "moneypuck_home_goals", "moneypuck_away_goals"]

	audit["home_win"] = (audit["moneypuck_home_goals"] > audit["moneypuck_away_goals"]).astype(int)
	audit["label_source"] = "MoneyPuck distinct goals"
	audit["nhl_home_goals"] = pd.NA
	audit["nhl_away_goals"] = pd.NA
	tied = audit[audit["moneypuck_home_goals"] == audit["moneypuck_away_goals"]]
	print("verifying tied scored")

	for index, game in tied.iterrows():
		home, away = official_score(game["gameId"])
		audit.at[index, "home_win"] = int(home > away)
		audit.at[index, "label_source"]  = "NHL official final score"
		audit.at[index, "nhl_home_goals"] = home
		audit.at[index, "nhl_away_goals"] = away
	return audit

'''
	Args:
		values: ordered series containing a team's statistics in a given season.
	Returns:
		rolling average of the previous ten games, requiring at least five previous games.
'''
def previous_average(values):
	previous = values.shift(1) 
	return previous.rolling(WINDOW, min_periods=MIN_GAMES).mean()

'''
	Args:
		values: ordered series containing a team's statistics in a given season.
	Returns:
		rolling average of the previous five games.
'''
def previous_five(values):
	return values.shift(1).rolling(5, min_periods=MIN_GAMES).mean()

'''
	Args:
		values: ordered series containing a team's statistics in a given season.
	Returns:
		season-to-date average excluding the current game, requiring at least five previous games.
'''
def season_average(values):
	return values.shift(1).expanding(min_periods=MIN_GAMES).mean() 


'''
	Args:
		teams: dataframe containing each game played by each team in chronological order.
		audit: dataframe containing actual game outcomes.
		stats: names of the statistics to calculate historical averages for.
	Returns:
		teams: dataframe with historical averages, outcomes, rest days, back-to-back indicators and pregame Elo ratings added.
'''
def add_history(teams, audit, stats): 
	winners = audit.set_index("gameId")["home_win"] 
	teams["game_home_win"] = teams["gameId"].map(winners)
	teams["win"] = teams["game_home_win"]

	away_mask = teams["home_or_away"] == "AWAY"#010110 
	teams.loc[away_mask, "win"] = 1 - teams.loc[away_mask, "game_home_win"] #flip win for away teams. keeps a column we can easily check for winners.

	groups = teams.groupby(["season", "team"])
	teams["prior_games"] = groups.cumcount()

	historical = {}

	for stat in stats + ["win"]:
		historical["prior10_" + stat] = groups[stat].transform(previous_average)
		historical["prior5_" + stat] = groups[stat].transform(previous_five)
		historical["season_" + stat] = groups[stat].transform(season_average) 
	teams = pd.concat([teams, pd.DataFrame(historical)], axis=1) #we add historical averages onto each teams game record for each game
	teams["rest_days"] = (groups["date"].diff().dt.days-1).clip(lower=0)
	teams["back_to_back"] = (teams["rest_days"] == 0).astype(int)
	teams = add_elo(teams, audit)
	return teams



'''
	Args:
		teams: team game records with historical statistics.
		stats: names of the selected statistics.
	Returns:
		output: dataframe containing home, away and difference features of each game and its split.
		excluded: games with missing pregame features.
'''
def build_features(teams, stats):
	games = pair_games(teams)
	output = pd.DataFrame()
	output["gameId"] = games["gameId"]
	output["date"] = games["date_home"]
	output["season"] = games["season_home"]
	output["home_team"] = games["team_home"]
	output["away_team"] = games["team_away"]
	output["home_win"] = games["game_home_win_home"]
	output["home_prior_games"] = games["prior_games_home"]
	output["away_prior_games"] = games["prior_games_away"]

	columns = {}
	for window in ["prior10", "prior5", "season"]:
		for stat in stats + ["win"]:
			name = stat
			if stat == "win":
				name = "winRate"
			if window != "prior10":
				name = window + "_" + name #This is unneccesary. if removing stat_features.py. naive_bayes.py and pred.py needs updated.
			home = games[window + "_" + stat + "_home"]
			away = games[window + "_" + stat + "_away"]
			columns["home_" + name] = home 
			columns["away_" + name] = away
			columns["diff_" + name] = home-away

	for stat in ["elo", "rest_days", "back_to_back"]:
		columns["home_" + stat] = games[stat + "_home"] 
		columns["away_" + stat] = games[stat + "_away"]
		columns["diff_" + stat] = columns["home_" + stat] - columns["away_" + stat]	

	output = pd.concat([output, pd.DataFrame(columns)], axis=1)
	excluded = output[output.isna().any(axis=1)]
	excluded = excluded.iloc[:, :8]

	output = output.dropna().copy()
	output["split"] = output["season"].map({2022: "train", 2023: "train", 2024: "train", 2025: "test", 2026: "future_evaluation"})
	return output.sort_values(["date", "gameId"]), excluded


'''
	Args:
		None
	Returns:
		None. Rebuilds and saves the team game records, outcome audit, pregame features, excluded games and dataset summary.
'''

def main():
	OUTPUT.mkdir(exist_ok=True)
	CACHE.mkdir(exist_ok=True)
	data = load_data()
	teams, stats = combine_situations(data) 
	print("5on5 METRICS:", METRICS["5on5"])

	print("\nProcessed statistics:")
	for stat in stats:
		if stat.startswith("5on5_"):
			print(stat)
	games = pair_games(teams)
	audit = find_winners(games)
	teams = add_history(teams, audit, stats)
	features, excluded = build_features(teams, stats)


	teams.to_csv(OUTPUT / "team_games_rebuilt.csv", index=False)
	audit.to_csv(OUTPUT / "outcome_audit.csv", index=False)
	features.to_csv(OUTPUT / "pregame_features_rebuilt.csv", index=False)
	excluded.to_csv(OUTPUT / "excluded_insufficient_history.csv", index=False)
	recovered = int((audit["label_source"] == "NHL official final score").sum())

	summary = {
		"source_archive": str(RAW_FILE),
		"games_total": len(games),
		"money_puck_equal_goal_games": recovered,
		"official_labels_recovered": recovered,
		"games_with_features": len(features),
		"excluded_insufficient_history": len(excluded),
		"splits": features["split"].value_counts().to_dict(),
		"rolling_window": WINDOW,
		"additional_windows": [5, "season-to-date"],
		"minimum_history": MIN_GAMES,
		"source": "MoneyPuck, NHL API"
	}
	with open(OUTPUT / "summary.json", "w") as file:
		json.dump(summary, file, indent=2)
	
	print(json.dumps(summary, indent=2))

if __name__ == "__main__":
	main()