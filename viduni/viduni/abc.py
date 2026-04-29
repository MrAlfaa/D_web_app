import pickle
import sys
import warnings

def inspect_model(model_path):
    print(f"--- Inspecting Model: {model_path} ---")
    
    # 1. Load the model using pickle
    try:
        with open(model_path, 'rb') as f:
            # Suppress sklearn version mismatch warnings for cleaner output
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = pickle.load(f)
        print("[SUCCESS] Model loaded successfully.")
    except FileNotFoundError:
        print(f"[ERROR] Model file not found at {model_path}")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        sys.exit(1)

    # 2. Print Model Type
    print("\n[MODEL TYPE]")
    print(f"Type: {type(model)}")

    # 3. Check for Pipeline
    is_pipeline = False
    if hasattr(model, 'steps') and isinstance(getattr(model, 'steps', None), list):
        is_pipeline = True
        print("\n[PIPELINE DETECTED]")
        print("Pipeline Steps:")
        for step_name, step_obj in model.steps:
            print(f"  - '{step_name}': {type(step_obj).__name__}")
        
        # Identify the final estimator
        if len(model.steps) > 0:
            final_step_name, final_estimator = model.steps[-1]
            print(f"\nFinal Estimator: '{final_step_name}' ({type(final_estimator).__name__})")
            # For further inspection, we'll look at the final estimator or the pipeline itself
        else:
            print("  Pipeline is empty.")
    else:
        print("\n[PIPELINE] Not a sklearn Pipeline.")

    # Determine which object to inspect for features
    target_estimator = model if not is_pipeline else model.steps[-1][1]

    # 4. Determine if Model is Properly Fitted
    print("\n[FITTED STATUS]")
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted
    
    is_fitted = False
    try:
        # check_is_fitted usually expects the estimator, but for some (like Pipeline) 
        # it checks the final step. We'll try the standard sklearn check.
        check_is_fitted(model)
        is_fitted = True
        print("Status: The model APPAREARS TO BE FITTED.")
    except NotFittedError:
        print("Status: The model is NOT FITTED (NotFittedError raised).")
    except Exception as e:
        # Fallback check
        if hasattr(target_estimator, 'n_features_in_') or hasattr(target_estimator, 'classes_') or hasattr(target_estimator, 'estimators_'):
            is_fitted = True
            print("Status: The model appears fitted based on attributes, but check_is_fitted failed.")
        else:
             print(f"Status: Unable to definitively confirm fitted status using check_is_fitted. Error: {e}")

    # 5. Expected number of features & feature names
    print("\n[INPUT FEATURES]")
    
    # Check n_features_in_
    has_n_features_in = hasattr(model, "n_features_in_")
    print(f"hasattr(model, 'n_features_in_'): {has_n_features_in}")
    if has_n_features_in:
        print(f"model.n_features_in_: {model.n_features_in_}")
    else:
        # Check target estimator if pipeline
        if is_pipeline and hasattr(target_estimator, "n_features_in_"):
            print(f"pipeline final estimator has n_features_in_: {target_estimator.n_features_in_}")
        elif hasattr(model, "n_features_"): # Older scikit-learn compatibility
             print(f"model.n_features_: {getattr(model, 'n_features_')}")
    
    # Check feature_names_in_
    has_feature_names_in = hasattr(model, "feature_names_in_")
    print(f"hasattr(model, 'feature_names_in_'): {has_feature_names_in}")
    if has_feature_names_in:
        names = model.feature_names_in_
        print(f"model.feature_names_in_ ({len(names)} features):")
        print(list(names))
    elif is_pipeline and hasattr(target_estimator, "feature_names_in_"):
        names = target_estimator.feature_names_in_
        print(f"pipeline final estimator feature_names_in_ ({len(names)} features):")
        print(list(names))
    else:
        print("Message: No feature names available (feature_names_in_ attribute missing).")
        
        # Internal shape fallback if available
        if hasattr(target_estimator, 'coef_'):
            try:
                print(f"Internal shape fallback: model.coef_.shape is {target_estimator.coef_.shape}")
            except Exception: pass
        elif hasattr(target_estimator, 'feature_importances_'):
            try:
                print(f"Internal shape fallback: length of model.feature_importances_ is {len(target_estimator.feature_importances_)}")
            except Exception: pass

    # 6. Get Params
    print("\n[MODEL PARAMS]")
    try:
        params = model.get_params()
        # Print first few params to avoid cluttering if it's huge
        print("Successfully retrieved params using model.get_params().")
        print("Parameters (truncated):")
        param_count = 0
        for k, v in params.items():
            if param_count >= 10:
                print(f"  ... and {len(params) - 10} more parameters.")
                break
            # Trim long values
            v_str = str(v)
            if len(v_str) > 80:
                v_str = v_str[:77] + "..."
            print(f"  {k}: {v_str}")
            param_count += 1
    except Exception as e:
        print(f"Failed to call model.get_params(): {e}")

if __name__ == "__main__":
    # Replace this with the actual path to your model file
    MODEL_FILE = "runs/detect/train/weights/finalized_model.sav"
    inspect_model(MODEL_FILE)
