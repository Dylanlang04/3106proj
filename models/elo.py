START_RATING = 1500
HOME_ADVANTAGE = 35
K = 20

def home_probability(home, away):
	return 1 / (1 + 10 ** ((away - home - HOME_ADVANTAGE) / 400)) #formula 6

def add_elo(teams, audit):
	cur_ratings = {}
	pregame_ratings = {}
	previous_season = None
	games = audit.sort_values(["date", "gameId"])
	for game in games.itertuples(index=False):
		season = int(str(game.gameId)[:4])
		if season != previous_season:
			for team in cur_ratings:
				cur_ratings[team] = 1500 + 0.75 * (cur_ratings[team] - 1500) #formula 22
			previous_season = season
		home = cur_ratings.get(game.home_team, START_RATING)
		away = cur_ratings.get(game.away_team, START_RATING)
		pregame_ratings[(game.gameId, game.home_team)] = home
		pregame_ratings[(game.gameId, game.away_team)] = away
		change = K * (game.home_win - home_probability(home, away)) #formula 21
		cur_ratings[game.home_team] = home + change
		cur_ratings[game.away_team] = away - change
	values = []
	for game in teams.itertuples(index=False):
		values.append(pregame_ratings[(game.gameId, game.team)])
	teams["elo"] = values
	return teams