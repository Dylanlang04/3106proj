# NHL Game Prediction

COMP 3106 - Introduction to Artificial Intelligence  
Carleton University  
Dylan Langlois
101295110

# Requirements

- Python 3 (developed using Python 3.13)
- NumPy
- pandas
- requests
- Internet access for initial data collection and official score verification

## Setup and Execution

Run the following commands from the root of the project directory.

### 1. Install dependencies
python -m pip install numpy pandas requests

### 2. Collect the data
python -m scripts.collect_data

### 3. Rebuild the dataset
python -m scripts.rebuild_dataset

### 4. Launch the application
python main.py

## Application
For historical predictions, enter two NHL team abbreviations and select one of the available game dates. The model is trained using seasons preceding the selected game. Actual outcomes are hidden in the prediction view for reserved evaluation games.

For custom predictions, enter a home and away team. The application constructs a hypothetical matchup using the latest available team history and assumes the matchup takes place one day after the most recent game in the dataset.

The prediction interface displays statistical probabilities, the fuzzy matchup score, activated rules, and fuzzy-enhanced predictions. Additional prediction methods can be selected individually or compared together.

## Project Structure
```
3106proj/
	main.py
	application/	   	Matchup prediction interface
	evaluation/			Model evaluation and comparison
	features/		  	Statistical and playing-style features
	models/				Statistical classifiers and Elo ratings
	reasoning/		 	Fuzzy inference and hybrid reasoning
	scripts/		   	Data collection and dataset construction
```
## Prediction Methods

- Logistic regression (statistical baseline)
- Gaussian naive Bayes
- Decision tree
- Fuzzy-enhanced logistic regression
- Weighted fuzzy reasoning
- Bayesian reasoning
- Ensembles of statistical and hybrid models

## Evaluation
The dataset is restricted to NHL regular-season games. Historical features are calculated using prior games only, including rolling averages over five and ten games and season-to-date averages. Games without sufficient pregame history are excluded.

The data is divided chronologically:

| Period 								| Purpose 			|
| --- 									| --- 				|
| 2022/23 - 2024/25 					| Training 			|
| First approximately 30% of 2025/26 	| Validation 		|
| Remaining 2025/26 					| Reserved testing 	|
| Available 2026/27 games 				| Future evaluation |

Models are compared using accuracy, Brier score, and log loss. Fuzzy reasoning is additionally evaluated using non-neutral accuracy, prediction coverage, and rule activation statistics.

Individual experiments can be run directly from the project root:

```
python -m evaluation.statistical_eval
python -m evaluation.classifier_eval
python -m evaluation.style_eval
python -m evaluation.fuzzy_eval
python -m evaluation.combined_eval
python -m evaluation.bayesian_eval
python -m evaluation.ensemble_eval
python -m evaluation.final_eval
```

The MoneyPuck dataset is updated over time. Downloading a newer version may change dataset counts and evaluation results relative to those reported in the project report. Use the original data snapshot to reproduce the reported experiments. (data/raw/all_teams.csv)

## Data Sources

- [MoneyPuck](https://moneypuck.com/data.htm) - Historical team game statistics.
- [NHL API](https://github.com/Zmalski/NHL-API-Reference#get-landing) - Official final scores used to resolve games with equal MoneyPuck goal totals.