# Multi-Label Movie Genre Classification

A machine learning project that predicts a movie's genres from its title and plot overview. Since most movies fall into more than one genre (like *Drama* and *Thriller*), this is set up as a **multi-label text classification** problem instead of a regular single-label one.

## Dataset
Uses the [IMDb Movie Genre Classification Dataset](https://www.kaggle.com/datasets/adilshamim8/nlp-task) from Kaggle (10,000 movies across 19 standard genres, 18 left after cleaning).

- `movies_overview.csv` — movie titles, plot summaries (~45 words on average), and `genre_ids`
- `movies_genres.csv` — lookup table mapping genre IDs to names

## Approach
1. **Data cleaning:** Dropped missing overviews, duplicate summaries (to avoid train/test leakage), and rows with empty genre lists (`[]`).
2. **Label encoding:** Parsed `genre_ids` from strings to Python lists using `ast.literal_eval`, mapped IDs to genre names, and encoded them with `MultiLabelBinarizer`.
3. **Train / Val / Test split:** Combined `title` + `overview` into one text feature and did a 70 / 15 / 15 split.
4. **Baseline:** `TfidfVectorizer` + One-vs-Rest `LogisticRegression` with default `0.5` threshold.
5. **Improvements:** Added bigrams, `sublinear_tf=True`, `min_df=2`, and `class_weight="balanced"` to handle class imbalance (e.g., *Drama* is ~46% of the dataset while *TV Movie* is ~1.2%).
6. **Threshold tuning:** Found the best probability threshold per genre on the validation set to improve **Macro F1**, then evaluated once on the test set.

## Evaluation Metrics
Since accuracy isn't very useful for imbalanced multi-label data, I used:
- **Macro F1** (main metric — treats rare and common genres equally)
- **Micro F1** (overall score across all movie-genre pairs)
- **Macro ROC-AUC** (ranking quality regardless of threshold)

## How to Run
1. Clone the repo (make sure `movie-genre-prediciton.ipynb`, `movies_overview.csv`, and `movies_genres.csv` stay in the same folder) and install dependencies:
   ```bash
   git clone [https://github.com/AreenV/Movie-Genre-Classification.git](https://github.com/AreenV/Movie-Genre-Classification.git)
   cd Movie-Genre-Classification
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
