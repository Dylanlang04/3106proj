from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

from models import logistic_regression as lr
from models import decision_tree as dt
from models import naive_bayes as nb
from models.elo import START_RATING, K, home_probability

from evaluation.statistical_eval import (
	load_data, split_data, train_model, REGULARIZATION
)
from evaluation.fuzzy_eval import generate_predictions
from evaluation.bayesian_eval import train_bayesian

from features.statistical_features import (
	STRONG_FEATURES, add_statistical_features
)
from features.style_features import add_style_features
from features.style_classification import (
	fit_style_classification, classify_styles
)

from reasoning.knowledge_base import build_knowledge_base
from reasoning.fuzzy_reasoning import evaluate_matchup
from reasoning.combined_reasoning import combine_predictions
from reasoning.bayesian_reasoning import bayesian_update

BASE = Path(__file__).resolve().parent.parent
TEAM_GAMES = BASE / "rebuilt" / "team_games_rebuilt.csv"
AUDIT = BASE / "rebuilt" / "outcome_audit.csv"
COMBINED_FEATURES = STRONG_FEATURES + ["fuzzy_score"]





'''
	Args:
		game: one-row dataframe containing pregame features of a given matchup.
		training: games available for training.
	Returns:
		None. Prints statistical and fuzzy-enhanced predictions, inferred advantages and selected alternative predictions.
'''
def show_prediction(game, training):
	statistical_model = train_model(training)

	combined_model, params, rules = train_combined_model(training)

	game = add_style_features(game)
	game = classify_styles(game, params)

	row = game.iloc[0]

	score, explanations = evaluate_matchup(
		row, rules, "max"
	)

	game["fuzzy_score"] = score

	X_stat = game[STRONG_FEATURES].to_numpy()
	X_combined = game[COMBINED_FEATURES].to_numpy()

	stat_away, stat_home = lr.predict_probability(
		X_stat, statistical_model
	)[0]

	away, home = lr.predict_probability(
		X_combined, combined_model
	)[0]

	home_team = row["home_team"]
	away_team = row["away_team"]

	print("\nMatchup prediction")
	print("-" * 50)
	print(f"{row['date']} | {away_team} at {home_team}")

	print("\nStatistical prediction")
	print(f"{home_team}: {stat_home:.2%}")
	print(f"{away_team}: {stat_away:.2%}")

	print("\nFuzzy reasoning")
	print(f"Matchup score: {score:.4f}")

	if score > 0: 
		print("Matchup advantage:", home_team)
	elif score < 0:
		print("Matchup advantage:", away_team)
	else:
		print("No net matchup advantage")

	print("\nInferred advantages:")

	if not explanations:
		print("No rules activated.")

	for advantage, explanation in explanations.items():
		print(
			f"{advantage}: "
			f"{explanation['strength']:.4f}"
		)

		print("  Rule:", explanation["rule"])

		for fact, strength in explanation["antecedents"].items():
			print(f"  {fact}: {strength:.4f}")

	print("Fuzzy-enhanced logistic regression")
	print(f"{home_team}: {home:.2%}")
	print(f"{away_team}: {away:.2%}")

	print(f"\nHome probability change: "
		  f"{(home - stat_home) * 100:+.2f} pp")

	print("Predicted winner:", 
		  home_team if home > away else away_team)
	show_alternative_predictions(
		game, training, stat_home, home, score
	)

'''
	Args:
		name: name of the prediction method.
		probability: predicted home win probability.
		row: game row containing the team names.
	Returns:
		None. Prints both teams' win probabilities and the predicted winner.
'''
def print_model_prediction(name, probability, row):
	home_team = row["home_team"]
	away_team = row["away_team"]

	print("\n" + name)
	print("-" * 40)

	print(f"{home_team}: {probability:.2%}")
	print(f"{away_team}: {1 - probability:.2%}")

	winner = home_team if probability > 0.5 else away_team

	print("Predicted winner:", winner) 

'''
	Args:
		game: one-row dataframe containing statistical and fuzzy features.
		training: games available for training.
		statistical: logistic regression home win probability.
		combined: fuzzy-enhanced logistic regression home win probability.
		score: fuzzy matchup score.
	Returns:
		None. Prompts for a prediction method and prints its result, or compares all available methods.
'''
def show_alternative_predictions(
	game, training, statistical, combined, score
):
	choice = select_prediction_method()

	row = game.iloc[0]

	X_train = training[STRONG_FEATURES].to_numpy()
	Y_train = training["home_win"].to_numpy()

	X = game[STRONG_FEATURES].to_numpy()

	if choice in ["1", "8"]:
		print_model_prediction(
			"Logistic regression",
			statistical, row
		)

	if choice in ["2", "8"]:
		print_model_prediction(
			"Fuzzy-enhanced logistic regression",
			combined, row
		)

	if choice in ["3", "8"]:
		weighted = combine_predictions(
			statistical, score, 0.5
		)

		print_model_prediction(
			"Weighted fuzzy reasoning",
			weighted, row
		)

	if choice in ["4", "8"]:
		likelihoods = train_bayesian(
			add_style_features(training)
		)

		posterior = bayesian_update(
			np.array([statistical]),
			np.array([score]),
			likelihoods
		)[0]

		print_model_prediction(
			"Bayesian reasoning",
			posterior, row
		)

	if choice in ["5", "8"]:
		model = nb.train(X_train, Y_train)

		probability = nb.predict_probability(
			X, model
		)[0, 1]

		print_model_prediction(
			"Naive Bayes",
			probability, row
		)

	if choice in ["6", "8"]:
		model = dt.train(X_train, Y_train)

		probability = dt.predict_probability(
			X, model
		)[0, 1]

		print_model_prediction(
			"Decision tree",
			probability, row
		)
	if choice in ["7", "8"]:

		weighted = combine_predictions( #WF
			statistical, score, 0.5
		)

		likelihoods = train_bayesian( #BR
			add_style_features(training)
		)

		posterior = bayesian_update( #BR
			np.array([statistical]),
			np.array([score]),
			likelihoods
		)[0]

		ensemble = 0.5 * weighted + 0.5 * posterior 

		print_model_prediction(
			"Hybrid reasoning ensemble",
			ensemble, row
		)


'''
	Args:
		None
	Returns:
		choice: selected prediction method as a string from 1 to 8.
'''
def select_prediction_method():
	print("\nPrediction method")
	print("1. Logistic regression")
	print("2. Fuzzy-enhanced logistic regression")
	print("3. Weighted fuzzy reasoning")
	print("4. Bayesian reasoning")
	print("5. Naive Bayes")
	print("6. Decision tree")
	print("7. Hybrid reasoning ensemble")
	print("8. Compare all methods")

	choice = input("Select prediction method: ").strip()

	if choice not in ["1", "2", "3", "4", "5", "6", "7", "8"]:
		raise ValueError("Invalid prediction method")
	
	return choice


'''
	Args:
		training: games available for training.
	Returns:
		model: trained fuzzy-enhanced logistic regression model.
		params: playing-style classification parameters.
		rules: rules contained in the knowledge base.
'''
def train_combined_model(training):
	training = add_style_features(training)

	params = fit_style_classification(training)
	training = classify_styles(training, params)

	rules = build_knowledge_base()

	training["fuzzy_score"], _ = generate_predictions(
		training, rules, "max"
	)

	X = training[COMBINED_FEATURES].to_numpy()
	Y = training["home_win"].to_numpy()

	model = lr.train(
		X, Y, regularization=REGULARIZATION
	)

	return model, params, rules


'''
	Args:
		data: pregame dataset.
		training: original training split.
		validation: validation split.
	Returns:
		None. Prompts for a historical matchup, trains on earlier training seasons and prints predictions. Actual outcomes are hidden for reserved evaluation games.
'''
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
	historical_training = training[training["season"] < season]

	show_prediction(game, historical_training)
	development = pd.concat([training, validation])
	if row["gameId"] in development["gameId"].values:
		print("Actual winner: ", row["home_team"] if row["home_win"] == 1 else row["away_team"])
	else:
		print("Actual winner: hidden (reserved evaluation game)")

'''
	Args:
		audit: dataframe containing game outcomes.
	Returns:
		ratings: dictionary containing each team's Elo rating after processing the supplied games.
'''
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


'''
	Args:
		history: team game records available before the prediction date.
		team: team abbreviation.
		season: starting year of the season.
		game_date: date of the given matchup.
		ratings: dictionary of current Elo ratings.
	Returns:
		features: historical averages, rest days, back-to-back indicator and Elo rating for the team.
'''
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
	features["rest_days"] = rest #formula 24
	features["back_to_back"] = int(rest == 0)
	features["elo"] = ratings.get(team, START_RATING)
	return features



'''
	Args:
		history: dataframe of team game records.
		audit: dataframe of actual game outcomes.
		home: home team abbreviation.
		away: away team abbreviation.
		game_date: date of the hypothetical matchup.
	Returns:
		result: one-row dataframe containing pregame features using only games before the prediction date.
'''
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
	if game_date.month < 9:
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


'''
	Args:
		data: pregame dataset (not used directly).
		training: games available for training.
	Returns:
		None. Prompts for two teams and predicts a hypothetical matchup on the day after the latest available game.
'''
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
	print(f"Using games through: {latest}")
	print(f"Hypothetical matchup date: {game_date}")
	show_prediction(game, training)


'''
	Args:
		None
	Returns:
		None. Prompts for historical or custom matchup prediction and handles unavailable predictions.
'''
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