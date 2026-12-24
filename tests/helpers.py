# Loads the data for the tests.

import pytest
from sklearn.model_selection import train_test_split

from predator.data import find_dataset, load_dataset

# Keep the loaded data here, so the CSV file is read only once
loaded_data = {}


# Load the full dataset, or skip the test if the CSV file is missing
def get_dataset():
    if find_dataset() is None:
        pytest.skip("Dataset not found in the data folder, download it to run this test")
    if "full" not in loaded_data:
        loaded_data["full"] = load_dataset()
    return loaded_data["full"]


# Take 1,000 sessions with the same share of buyers, so the tests run fast
def get_small_sample():
    if "sample" not in loaded_data:
        dataset = get_dataset()
        sample, rest = train_test_split(
            dataset, train_size=1000, stratify=dataset["Revenue"], random_state=42
        )
        loaded_data["sample"] = sample
    return loaded_data["sample"]
