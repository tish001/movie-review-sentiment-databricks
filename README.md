# movie-review-sentiment-databricks
IMDb sentiment classifier on Databricks with MLflow tracking and a DistilBERT comparison
# Movie Review Sentiment Classifier (Databricks)

Beginner machine learning project built on **Databricks Free Edition**. It classifies IMDb movie reviews as positive or negative, tracks experiments with **MLflow**, registers the model in **Unity Catalog**, and compares the result with a pretrained **DistilBERT** model.

## Goal

Given a movie review, predict whether the sentiment is positive or negative.

| Input review | Prediction |
|---|---|
| "This movie was absolutely amazing. I loved every minute!" | Positive |
| "Terrible film. Boring plot and awful acting." | Negative |

## Dataset

[IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Stanford): 25,000 training reviews and 25,000 test reviews, labelled positive or negative.

The dataset is not included in this repository. Download it from the link above.

## Pipeline

1. **Files:** uploaded the zipped dataset to a Unity Catalog Volume and read the reviews directly from the zip (unzipping ~50,000 small files was too slow).
2. **Data preparation:** removed HTML tags, collapsed whitespace and lowercased the text, then saved the cleaned data as a table (`workspace.default.imdb_reviews`).
3. **Model training:** TF-IDF features (50,000 features, unigrams and bigrams, English stop words removed) with a Logistic Regression classifier (scikit-learn).
4. **Experiment tracking:** logged parameters, accuracy and the trained model with MLflow.
5. **Model registry:** registered the model in Unity Catalog as `workspace.default.movie_sentiment_model` and loaded it back to confirm it predicts correctly.
6. **Comparison:** evaluated a pretrained DistilBERT sentiment model (`distilbert-base-uncased-finetuned-sst-2-english`) on the same test sample, without fine-tuning.

## Results

Both models were evaluated on the **same 500 randomly sampled test reviews**.

| Model | Accuracy |
|---|---|
| TF-IDF + Logistic Regression (trained on IMDb) | 88.0% |
| Pretrained DistilBERT (no fine-tuning) | 87.4% |

![Accuracy comparison](comparison.png)

*The y-axis starts at 0.80 to make the small difference visible.*

### Takeaways

- A simple TF-IDF baseline matches a pretrained transformer on this task. The 0.6-point gap is about 3 reviews out of 500, which is within sampling noise.
- DistilBERT was trained on a different dataset (SST-2) and never saw IMDb reviews, and reviews were truncated to 256 tokens for speed, which may slightly lower its score.
- The baseline sees the full text of each review.

## MLflow tracking

Both runs (the TF-IDF baseline and the DistilBERT comparison) are tracked in one MLflow experiment, and the baseline model is registered in Unity Catalog.

![MLflow runs](mlflow_runs.png)

## Limitations

- The comparison uses a 500-review sample, so small differences are not statistically meaningful.
- Databricks Free Edition has serverless CPU compute only (no GPU by default), so DistilBERT was evaluated on CPU and the sample was kept small.

## Next steps

- **Fine-tune DistilBERT on IMDb reviews**, following the Databricks fine-tuning workflow (load base model, fine-tune on GPU compute, register the customised model in Unity Catalog). This needs GPU access, which Free Edition does not provide by default.
- Evaluate both models on the full 25,000-review test set.
- Try other classifiers or tune the TF-IDF settings.

## Tools

Databricks Free Edition, Python, pandas, scikit-learn, MLflow, Unity Catalog, Hugging Face Transformers, PyTorch, matplotlib

## Repository contents

- `Movie_Review_Sentiment_Analysis.ipynb`: the full notebook
- `comparison.png`: accuracy comparison chart
- `mlflow_runs.png`: MLflow experiment runs

