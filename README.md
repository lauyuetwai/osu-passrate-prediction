# Beyond the Stars: Predicting osu!standard Pass Rates with Beatmap Features

Hello! This is a 6-week long data science project for COGS 108, where my team and I were given full freedom to define and approach a data science question ourselves. As music and game enthusiasts, we decided to investigate the game design of rhythm games. That led us to this project: predicting how often players pass osu! beatmaps, and testing whether map features beyond the game's star rating improve those predictions.

_COGS 108 (Data Science in Practice), UC San Diego, Fall 2026, Group 064._

My key takeaways:
- **Every step of the data science process matters!** From cleaning and wrangling the data to EDA, the data we decide to include, and the visualizations that help us decide on modeling techniques, all contribute to shaping what we learn from the results.
- **More doesn't always mean better.** We originally planned on keeping all beatmap features in the prediction, but we realized that dropping confounding and overlapping features helped strengthen the effectiveness of the resulting models, making the coefficients easier to trust and interpret.
- **Everything lies on interpretation!** Most of the time in this project was spent on understanding how to interpret result tables and graphs. In other words, I learned how to read data as signals for further action or probing, and that skill is arguably the most important part of data science.


On a more technical note:
- **Version control etiquette and best practices:**
  Working in a five-person repo taught me more about Git than I could learn in a tutorial. I learned how to resolve merge conflicts, write succinct commit messages, and I found myself being the designated member who updated files and dealt with version control problems.
- **Machine learning libraries and CV pipelines:**
  This was my first comprehensive introduction to scikit-learn! Using Pipeline for the first time was super cool, and it inspired later practices of shared setups and functions that my other group members could reuse. 
- **Standardizing data visualizations:**
  It was fun experimenting with all the different colors for plots, but standardizing a unified color palette for the group made a lot of the EDA and visualization work much easier down the line. 
  
Continue reading to learn more about this project, or **[read the final report](03-FinalProject.ipynb)**.

## Overview

osu! is a free, community-driven rhythm game. Its levels, called beatmaps, are rated with a single difficulty score, the **star rating**, which players use to choose maps that match their skill. Star rating is calculated from the aim, speed, and reading demands of a map's hit objects and is weighted toward its hardest sections. It does not include **HP drain rate**, the setting that controls how quickly a player's health drains, even though players fail a map when their health runs out.

Research Question:

> Among ranked osu!standard beatmaps with at least 1,000 plays, how accurately, measured by mean absolute error (MAE) on held-out test data, can a map's pass rate (pass count ÷ play count) be predicted from its star rating, HP drain rate, BPM, circle size, drain length, and hit circle ratio? Does a model using all of these features achieve a lower MAE than a model using star rating alone?

## Key findings

- **Every full-feature model beat its star-only version**, with both linear regression and random forests.
- **The best model, a random forest with all six features, misses actual pass rates by 5.3 percentage points on average**, compared with 5.9 for a star-only random forest and 10.9 for a mean baseline.
- **HP drain rate added the most predictive value beyond star rating, followed by drain length.** Both linear coefficients and random forest importances rank them second and third after star rating.
- **5-fold cross-validation confirmed the results** (full random forest CV MAE = 0.0526 ± 0.0004), so the improvement is not an artifact of one train/test split.

| Model | Test MAE | Test R² |
|---|---|---|
| Mean baseline | 0.1087 | 0.00 |
| Linear: star rating only | 0.0618 | 0.64 |
| Linear: star rating + star rating² | 0.0593 | 0.67 |
| Random forest: star rating only | 0.0594 | 0.67 |
| Linear: all features | 0.0561 | 0.70 |
| Linear: all features + star rating² | 0.0555 | 0.71 |
| **Random forest: all features** | **0.0530** | **0.73** |

## Data

- **Source:** [osu! API v2](https://osu.ppy.sh/docs/) beatmapset search endpoint, pulled November 1, 2026 with the [`ossapi`](https://github.com/tybug/ossapi) Python library
- **Scope:** ranked osu!standard beatmaps, ranked between May 2025 and November 2026
- **Size:** 21,062 beatmap difficulties (19 variables); 20,688 after keeping maps with at least 1,000 plays
- **Outcome:** pass rate = pass count ÷ play count
- **Features:** star rating, HP drain rate, BPM, circle size, drain length (log10-transformed), and hit circle ratio

Overall difficulty (OD), approach rate (AR), and the slider and spinner ratios were collected but dropped after a multicollinearity analysis: OD and AR had VIF above 5, and the three hit object ratios always sum to 1.

## Methods

1. **Cleaning and sanity checks:** computed pass rate and hit object ratios, filtered to maps with at least 1,000 plays, and confirmed there were no missing values, duplicates, or out-of-range settings.
2. **Exploratory data analysis:** distributions, feature relationships with pass rate, a correlation heatmap, and VIF. EDA showed that pass rate drops steeply at low star ratings and then levels off.
3. **Modeling:** an 80/20 train/test split (`random_state=42`), with every model scored on the same split:
   - a mean baseline
   - linear regression with standardized features, with and without a squared star rating term to capture the curve
   - random forests (`max_depth=10`, `min_samples_leaf=20`)

   Each model type was fit in a star-only and a full-feature version.
4. **Evaluation:** test MAE (primary), RMSE, and R²; 5-fold cross-validation; a one-feature-at-a-time contribution test; and a check for impossible predictions outside [0, 1].

## Repository structure

```
.
├── 00-ProjectProposal.ipynb     # Research question, background, hypothesis
├── 01-DataCheckpoint.ipynb      # API pull, data description, cleaning
├── 02-EDACheckpoint.ipynb       # Full exploratory data analysis
├── 03-FinalProject.ipynb        # Final report: EDA, modeling, results, discussion
└── data/
    ├── 00-raw/
    │   └── osu_beatmaps.csv            # Raw API pull
    └── 02-processed/
        └── osu_beatmaps_clean.csv      # Cleaned dataset used for modeling
```

## Running the project

**Requirements:** Python 3.11 with `pandas`, `numpy`, `matplotlib`, `seaborn`, `statsmodels`, `scikit-learn`, and `ossapi` (only for pulling new data).

```bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn ossapi
```

**Reproducing the analysis:** the cleaned dataset is included, so `03-FinalProject.ipynb` runs without API access. Open it and run all cells.


## Limitations

- **Player skill is not accounted for.** Play and pass counts combine all players' attempts, so map difficulty cannot be separated from who played each map. Skilled players choosing harder maps likely makes those maps look easier to pass.
- **Modded plays are likely included.** Mods like Double Time and Hard Rock change difficulty, but star rating and settings describe the unmodified map.
- **The sample covers about 18 months of ranked maps.** Results may not generalize to older maps or future star rating updates.
- **Difficulties of the same song were split randomly.** A grouped split by beatmap set would be a stricter test.
- **The results are associations, not causes.**

## Team

- **Renee Lau:** project administration, conceptualization, background research, data collection, methodology, linear regression modeling
- **Catherine Lo:** EDA, random forest modeling, visualization
- **Isabelle Suzukawa:** EDA, results visualization, writing
- **Angelina Anglada:** EDA, model evaluation and cross-validation, visualization
- **Leila Gonzales:** EDA, ethics, discussion and conclusion

## Acknowledgments

Completed for COGS 108 at UC San Diego in Fall 2026. Beatmap data from the osu! API, provided by ppy Pty Ltd. This project is not affiliated with or endorsed by osu!.
