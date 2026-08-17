import argparse
import glob
import os

import pandas as pd

from psd_config import ANALYSIS_SEGMENT, DATASET, SEGMENTS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine inter-subject log-relative PSD ISC metadata parts."
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default=ANALYSIS_SEGMENT,
    )
    parser.add_argument(
        "--analysis-name",
        default="inter_subject_log_relative_psd_isc",
    )
    parser.add_argument(
        "--expected-groups",
        type=int,
        default=None,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    output_path = os.path.join(
        os.getcwd(),
        "derivatives",
        "connectivity",
        DATASET,
        args.analysis_name,
        args.segment,
    )
    metadata_files = sorted(
        glob.glob(os.path.join(output_path, "metadata_parts", "group-*.csv"))
    )
    if args.expected_groups is not None and len(metadata_files) != args.expected_groups:
        found_groups = {
            int(os.path.basename(file_name).removeprefix("group-").removesuffix(".csv"))
            for file_name in metadata_files
        }
        missing_groups = sorted(
            set(range(1, args.expected_groups + 1)) - found_groups
        )
        raise ValueError(
            f"Expected {args.expected_groups} metadata parts, "
            f"found {len(metadata_files)}. Missing groups: {missing_groups}"
        )

    metadata = pd.concat(
        [pd.read_csv(file_name) for file_name in metadata_files],
        ignore_index=True,
    )
    metadata = metadata.sort_values(
        ["session_id", "trial"]
    ).reset_index(drop=True)

    output_file = os.path.join(output_path, "metadata.csv")
    metadata.to_csv(output_file, index=False)

    print(f"Combined {len(metadata_files)} metadata parts")
    print(f"Saved {len(metadata)} rows to {output_file}")


if __name__ == "__main__":
    main()
