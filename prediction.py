from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import numpy as np

import logistic_regression as lr
from evaluation import load_data, split_data, train_model
from statistical_features import STRONG_FEATURES, add_statistical_features
from elo import START_RATING, K, home_probability


BASE = Path(__file__).resolve().parent
TEAM_GAMES = BASE / "rebuilt" / "team_games_rebuilt.csv"
AUDIT = BASE / "rebuilt" / "outcome_audit.csv"

def show_prediction(game, model):
	X = game[STRONG_FEATURES].to_numpy()
	away, home = lr.predict_probability(X, model)[0]
	row = game.iloc[0]
	print("\nStatistical matchup prediction")
	print("-" * 40)
	print(f"{row["date"]} | {row["away_team"]} at {row["home_team"]}")
	print(f"{row["home_team"]} (home): {home:.2%}")
	print(f"{row["away_team"]} (away): {away:.2%}")

	print("Predicted winner:", row["home_team"] if home > away else row["away_team"])

def historical_prediction(data, training, validation):
	available = data[data["season"] > training["season"].min()]
	teams =sorted(set(available["home_team"]) | set(available["away_team"]))
	print("Teams:", ", ".join(teams))
	print("Available season:", ", ".join(f"{s} - {s+1}" for s in sorted(available["season"].unique())))

	team1 = input("Team 1: ").strip().upper()
	team2 = input("Team 2: ").strip().upper()

	if team1 == team2 or team1 not in teams or team2 not in teams:
		raise ValueError("choose two different teams")
	games = available[((available["home_team"] == team1) & (available["away_team"] == team2)) | ((available["home_team"] == team2) & (available["away_team"] == team1))]
	games = games.sort_values(["date", "gameId"])
	
	if games.empty:
		print("No matching development games found.")
		return
	print("available games:")
	print(games[["date", "home_team", "away_team"]].to_string(index=False))
	game_date = input("Game date (YYYY-MM-DD): ").strip()
	game = games[games["date"].astype(str) == game_date]
	if len(game) != 1:
		print("select one of the listed dates.")
		return
	row = game.iloc[0]
	season = row["season"]
	model = train_model(training[training["season"] < season])
	show_prediction(game, model)
	development = pd.concat([training, validation])
	if row["gameId"] in development["gameId"].values:
		print("Actual winner: ", row["home_team"] if row["home_win"] == 1 else row["away_team"])
	else:
		print("Actual winner: hidden (reserved evaluation game)")


def latest_ratings(audit): #this can be moved to elo. just return current ratings
	ratings = {}
	previous_season = None
	for game in audit.sort_values(["date", "gameId"]).itertuples(index=False):
		season = int(str(game.gameId)[:4])
		if season != previous_season:
			for team in ratings:
				ratings[team] = START_RATING +0.75 * (ratings[team]- START_RATING)
			previous_season = season
		home = ratings.get(game.home_team, START_RATING)
		away = ratings.get(game.away_team, START_RATING)
		change = K * (game.home_win - home_probability(home,away))
		ratings[game.home_team] = home + change
		ratings[game.away_team] = away - change
	return ratings

def team_features(history, team, season, game_date, ratings):
	games = history[(history["team"]== team) & (history["season"] ==season)]
	games = games.sort_values(["date", "gameId"])
	if len(games) < 5:
		raise ValueError("needs atleast 5 games")
	features = {}
	for column in games.columns:
		if column.startswith(("all_", "5on5_", "5on4_", "4on5_")) or column == "win":
			name = "winRate" if column == "win" else column
			features[name] = games[column].tail(10).mean()
			features["prior5_" + name] = games[column].tail(5).mean()
			features["season_" + name] = games[column].mean()
	rest = max(0, (pd.Timestamp(game_date) - games["date"].iloc[-1]).days - 1)
	features["rest_days"] = rest
	features["back_to_back"] = int(rest == 0)
	features["elo"] = ratings.get(team, START_RATING)
	return features




def custom_features(history, audit, home, away, game_date):
	game_date = pd.Timestamp(game_date)
	history = history[history["date"] < game_date]
	audit = audit[audit["date"] < game_date]
	if history.empty:
		raise ValueError("not historical data before date")
	season = int(history["season"].max())

	if game_date.month not in [9,10,11,12,1,2,3,4]:
		raise ValueError("limited to regular season")
	pred_season = game_date.year
	if game_date.month >= 9:
		pred_season -= 1
	if pred_season != season:
		raise ValueError("no current season history for date")
	ratings = latest_ratings(audit)
	h = team_features(history, home, season, game_date, ratings)
	a = team_features(history, away, season, game_date, ratings)
	row = {"date": game_date.date().isoformat(), "home_team": home, "away_team": away}
	for name in h:
		row["home_" + name] = h[name]
		row["away_" + name] = a[name]
		row["diff_" + name] = h[name] - a[name]
	result = add_statistical_features(pd.DataFrame([row]))
	if not np.isfinite(result[STRONG_FEATURES].to_numpy()).all():
		raise ValueError("missing or invalid stat features")
	return result



def custom_prediction(data, training):
	history = pd.read_csv(TEAM_GAMES, parse_dates=["date"], dtype={"gameId": str})
	audit = pd.read_csv(AUDIT, parse_dates=["date"], dtype= {"gameId": str})
	latest = history["date"].max().date()
	print("latest available game date", latest)
	print("teams:", ", ".join(sorted(history[history["season"] == history["season"].max()]["team"].unique())))
	home = input("Home team: ").strip().upper()
	away = input("Away team: ").strip().upper()
	if home == away:
		raise ValueError("Must be different")
	game_date = latest + timedelta(days=1)
	game = custom_features(history, audit, home, away, game_date)
	print(f"using games through {game_date}")
	model = train_model(training)
	show_prediction(game, model)

def predict_matchup():
	try:
		data = load_data()
		training, validation, testing = split_data(data)
		if training.empty:
			raise ValueError("dataset empty")
		print("\n1. Historical Matchup")
		print("2. Custom matchup")
		choice = input("Select prediction mode: ").strip()

		if choice == "1":
			historical_prediction(data, training, validation)
		elif choice == "2":
			custom_prediction(data, training)
		else:
			print("invalid selection.")
	except (ValueError, FileNotFoundError, KeyError) as e:
		print("Prediction unavail", e)


if __name__ == "__main__":
	predict_matchup()