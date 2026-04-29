import joblib
model_path = r"c:/Users/EVOKE/Desktop/confusion lvel/viduni/runs/detect/train/weights/finalized_model.sav"
model = joblib.load(model_path)
print("n_features_:", getattr(model, "n_features_", "N/A"))
if hasattr(model, "estimators_") and len(model.estimators_) > 0:
    print("estimator n_features_:", getattr(model.estimators_[0], "n_features_", "N/A"))
    print("estimator n_features_in_:", getattr(model.estimators_[0], "n_features_in_", "N/A"))
