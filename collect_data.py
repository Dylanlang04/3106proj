from pathlib import Path
import requests

BASE = Path(__file__).resolve().parent

RAW_FILE = BASE / "data" / "raw" / "all_teams.csv"

SOURCE = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"

def main():
	if RAW_FILE.exists():
		print("Data already downloaded, RAW_FILE")
		return

	RAW_FILE.parent.mkdir(parents=True, exist_ok=True)

	response = requests.get(SOURCE, timeout=90)
	response.raise_for_status()

	RAW_FILE.write_bytes(response.content)

	print("Saved: ", RAW_FILE)


if __name__ == "__main__":
	main()