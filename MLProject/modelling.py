import pandas as pd
import mlflow
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english",
    min_df=2,
    max_df=0.95,
)

n_estimators = int(sys.argv[1])
max_depth = int(sys.argv[2])
class_weight = sys.argv[3]
dataset = sys.argv[4]
if class_weight.lower() == "none":
    class_weight = None

df = pd.read_csv(dataset)

X = tfidf.fit_transform(df["clean_resume"])
y = df["Category"].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
input_example = X_train[0:5].toarray()

with mlflow.start_run(run_name="RandomForest classifier"):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="random_forest_model",
        input_example=input_example
    )

    print(f"\nAccuracy : {accuracy:.4f}")

print("\nTraining Complete")