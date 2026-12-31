import json
from dataclasses import asdict

from phoenix4all.io import json_zip
from phoenix4all.sources.svo import SVOSource, list_datasets_from_url

models = SVOSource.list_available_models()


data_set = {}


for model in models:
    print(f"Processing model: {model.id}")
    try:
        files = list_datasets_from_url(model.id)
    except Exception as e:
        print(f"Failed to list datasets for model {model.id}: {e}")
        continue
    data_set[model.id] = [asdict(f) for f in files]


with open("svo_dataset.json", "w") as f:
    json.dump(json_zip(data_set), f)
    f.write("\n")
