import csv
import json
from pathlib import Path

from evaluation.statistical_eval import run_baseline, walk_forward
from evaluation.final_eval import main as final_evaluation
from application.prediction import predict_matchup

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "rebuilt"
FEATURES = DATA_DIR / "pregame_features_rebuilt.csv"
SUMMARY = DATA_DIR / "summary.json"

'''
	Args:
		None
	Returns:
		None. Waits for Enter before returning to the menu.
'''
def pause():
	input("\nPress Enter to return to the menu...")


'''
	Args:
		text: heading to display.
	Returns:
		None. Prints the formatted heading.
'''
def heading(text):
	print("\n" + "=" * 55)
	print(f"  {text}")
	print("=" * 55)


'''
	Args:
		None
	Returns:
		games: list of pregame game records, or None if the dataset is missing.
'''
def load_games():
	if not FEATURES.is_file():
		print(f"\n Data not found")
		return None
	
	with FEATURES.open() as f:
		reader = csv.DictReader(f)
		games = list(reader)

	return games


'''
	Args:
		None
	Returns:
		None. Prints dataset sizes, date range and available audit information.
'''
def dataset_summary():
	games = load_games()
	if games is None:
		return
	if len(games) == 0:
		print("No Games")
		return
	train_count = 0 
	test_count = 0
	future_count = 0
	for game in games:
		if game["split"] == "train":
			train_count += 1
		if game["split"] == "test":
			test_count += 1
		if game["split"] == "future_evaluation":
			future_count += 1

	start_date = games[0]["date"]
	end_date = games[-1]["date"]

	print("Dataset Summary")
	print("-"* 50)
	print(f"Total games: {len(games)}")
	print(f"Training games: {train_count}")
	print(f"Testing games: {test_count}")
	print(f"Future evaluation games: {future_count}")
	print(f"Date range: {start_date} to {end_date}")
	print(f"Columns: {len(games[0])}")

	if SUMMARY.is_file():
		with SUMMARY.open() as file:
			summary = json.load(file)
		total_games = summary["games_total"]
		recovered = summary["official_labels_recovered"]
		excluded = summary["excluded_insufficient_history"]

		print(f"Original games: {total_games}")
		print(f"Official outcomes recovered: {recovered}")
		print(f"Excluded games: {excluded}")


'''
	Args:
		None
	Returns:
		None. Prints the ten most recent games with team names, winners and splits.
'''
def preview_games():
	games = load_games()
	if games is None:
		return
	if len(games) == 0:
		print("No games")
		return
	recent_games = games[-10:]
	recent_games.reverse()

	print("Recent 10 Games")
	print("-" * 50)
	print("Date\t\tAway\tHome\tWinner\tSplit")
	for game in recent_games:
		date = game["date"]
		away = game["away_team"]
		home = game["home_team"]
		split = game["split"]

		if game["home_win"] == "1":
			winner = home
		elif game["home_win"] == "0":
			winner = away
		else:
			winner = "Unknown"
		print(f"{date}\t{away}\t{home}\t{winner}\t{split}")


'''
	Args:
		None
	Returns:
		None. Displays the main menu and runs the selected operation.
'''
def main():
	while True:
		print("1. View dataset summary")
		print("2. Preview historical games")
		print("3. Train statistical model")
		print("4. Walk-forward statistical evaluation")
		print("5. Predict Matchup")
		print("6. Final model comparison")
		print("0. Exit")

		choice = input("\nSelect Option: ").strip()

		if choice == "1":
			dataset_summary()
		elif choice == "2":
			preview_games()
		elif choice == "3":
			run_baseline()
		elif choice == "4":
			walk_forward()
		elif choice == "5":
			predict_matchup()
		elif choice == "6":
			final_evaluation()
		elif choice == "0":
			print("Goodbye.")
			break
		else:
			print("Invalid.")
			break
		pause()


if __name__ == "__main__":
	main()