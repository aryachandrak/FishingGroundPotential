from download_data import get_latest_dataset
from preprocessing import preprocess

dataset = get_latest_dataset()

if dataset is None:
    exit()

csv_file = preprocess(
    dataset["sst"],
    dataset["chl"]
)

print(csv_file)