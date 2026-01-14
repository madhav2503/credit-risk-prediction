from src.data_preprocessing import load_and_preprocess_data
from src.train_models import train_models
from src.evaluate_model import evaluate

def main():
    X_train, X_test, y_train, y_test = load_and_preprocess_data(
        "data/credit_data.csv"
    )

    models = train_models(X_train, y_train)
    evaluate(models, X_test, y_test)

if __name__ == "__main__":
    main()
