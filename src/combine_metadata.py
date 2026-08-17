import glob
import os

import pandas as pd


DATASET = os.environ.get("DATASET", "SEED")
OUTPUT_DATASET = os.environ.get("OUTPUT_DATASET", DATASET)
PREPROCESSED_ROOT = os.environ.get(
    "PREPROCESSED_ROOT",
    os.path.join(os.getcwd(), "derivatives", "preprocessed"),
)
OUTPUT_PATH = os.path.join(PREPROCESSED_ROOT, OUTPUT_DATASET)
METADATA_PARTS_PATH = os.path.join(OUTPUT_PATH, "metadata_parts")

metadata_files = sorted(glob.glob(os.path.join(METADATA_PARTS_PATH, "*_metadata.csv")))

if len(metadata_files) == 0:
    raise FileNotFoundError(f"No metadata parts found in {METADATA_PARTS_PATH}")

metadata = pd.concat([pd.read_csv(file) for file in metadata_files], ignore_index=True)
metadata = metadata.sort_values(["subject_id", "session_id", "trial"]).reset_index(drop=True)

output_file = os.path.join(OUTPUT_PATH, "metadata.csv")
metadata.to_csv(output_file, index=False)

print(f"Combined {len(metadata_files)} metadata files")
print(f"Saved {len(metadata)} rows to {output_file}")
