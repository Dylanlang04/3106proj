from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent.parent

RAW_FILE = BASE / "data" / "raw" / "all_teams.csv"

SOURCE = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
'''
	Args:
		None
	Returns:
		None. Downloads the MoneyPuck dataset if it does not already exist locally.
'''
def main():
	if RAW_FILE.exists():
		print("Data already downloaded, RAW_FILE")
		return

	RAW_FILE.parent.mkdir(parents=True, exist_ok=True)

	response = requests.get(SOURCE, timeout=90)
	response.raise_for_status()

	RAW_FILE.write_bytes(response.content)



if __name__ == "__main__":
	main()