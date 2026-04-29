import joblib
import numpy as np
model_path = r"c:/Users/EVOKE/Desktop/confusion lvel/viduni/runs/detect/train/weights/finalized_model.sav"
model = joblib.load(model_path)
for i in range(1, 25):
    try:
        dummy = np.zeros((1, i))
        model.predict(dummy)
        print(f"BINGO! The model expects {i} features.")
        break
    except Exception as e:
        print(f"Failed {i}: {e}")
