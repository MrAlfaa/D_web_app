import os
import json
import pickle
from config import DB_PATH, RECORDS_DIR

def load_db():

    if os.path.exists(DB_PATH):

        with open(DB_PATH, "rb") as f:

            try:
                return pickle.load(f)

            except:
                return {}

    return {}

def save_db(db):

    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)

def load_person_record(name):

    person_dir = os.path.join(RECORDS_DIR, name)
    json_path = os.path.join(person_dir, "memories.json")

    description = ""
    photos = []

    if os.path.exists(json_path):

        with open(json_path, "r") as f:

            data = json.load(f)
            description = data.get("description", "")
            photos = data.get("photos", [])

    return description, photos