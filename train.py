from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

if __name__ == "__main__":
    # Load dataset
    iris = load_iris()
    X, y = iris.data, iris.target

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train simple model
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")

    # Save artifacts
    joblib.dump(model, "model.pkl")
    joblib.dump(iris.target_names, "target_names.pkl")
    joblib.dump(iris.feature_names, "feature_names.pkl")
    print("Saved: model.pkl, target_names.pkl, feature_names.pkl")
