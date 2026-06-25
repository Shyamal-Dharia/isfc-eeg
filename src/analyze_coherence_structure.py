import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from extract_coherence import SEGMENTS


DATASET = "SEED"
N_PCA_COMPONENTS = 50
N_PERMUTATIONS = 1000
RANDOM_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test clustering structure in trial-level coherence."
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default="full",
    )
    return parser.parse_args()


def load_features(input_path, metadata):
    features = []

    for file_name in metadata["coherence_file"]:
        with np.load(os.path.join(input_path, file_name)) as data:
            coherence = data["coherence"]

        upper_triangle = np.triu_indices(coherence.shape[1], 1)
        features.append(
            coherence[:, upper_triangle[0], upper_triangle[1]].reshape(-1)
        )

    return np.asarray(features, dtype=np.float32)


def calculate_session_r2(values, session_ids):
    total_sum_squares = np.sum(values ** 2)
    between_session_sum_squares = 0

    for session_id in [1, 2, 3]:
        session_values = values[session_ids == session_id]
        session_mean = session_values.mean(axis=0)
        between_session_sum_squares += (
            len(session_values) * np.sum(session_mean ** 2)
        )

    return between_session_sum_squares / total_sum_squares


def remove_subject_trial_means(features, metadata):
    residuals = features.copy()
    group_indices = []

    groups = metadata.groupby(["subject_id", "trial"]).indices
    for indices in groups.values():
        indices = np.asarray(indices)
        residuals[indices] -= residuals[indices].mean(axis=0)
        group_indices.append(indices)

    return residuals, np.asarray(group_indices)


def permutation_test_session(residual_pca, metadata, group_indices):
    random = np.random.default_rng(RANDOM_SEED)
    session_ids = metadata["session_id"].to_numpy()
    observed_r2 = calculate_session_r2(residual_pca, session_ids)
    permuted_r2 = np.empty(N_PERMUTATIONS)

    for permutation_index in range(N_PERMUTATIONS):
        shuffled_sessions = session_ids.copy()

        for indices in group_indices:
            shuffled_sessions[indices] = random.permutation(
                shuffled_sessions[indices]
            )

        permuted_r2[permutation_index] = calculate_session_r2(
            residual_pca,
            shuffled_sessions,
        )

    p_value = (
        1 + np.sum(permuted_r2 >= observed_r2)
    ) / (
        1 + N_PERMUTATIONS
    )

    return observed_r2, p_value, np.quantile(permuted_r2, 0.95)


def plot_overview(pca_values, metadata, explained_variance, output_file):
    labels = [
        ("subject_id", "Subject"),
        ("session_id", "Session"),
        ("trial", "Stimulus trial"),
        ("emotion", "Emotion"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(14, 11))

    for axis, (column, title) in zip(axes.flatten(), labels):
        categories = pd.Categorical(metadata[column])
        color_map = plt.get_cmap("tab20", len(categories.categories))
        axis.scatter(
            pca_values[:, 0],
            pca_values[:, 1],
            c=categories.codes,
            cmap=color_map,
            s=20,
            alpha=0.75,
        )
        axis.set_title(title)
        axis.set_xlabel(f"PC1 ({explained_variance[0] * 100:.1f}%)")
        axis.set_ylabel(f"PC2 ({explained_variance[1] * 100:.1f}%)")

        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=color_map(index),
                markeredgecolor="none",
                markersize=6,
            )
            for index in range(len(categories.categories))
        ]
        axis.legend(
            handles,
            categories.categories,
            title=title,
            fontsize=7,
            loc="best",
        )

    figure.suptitle("PCA of trial-level coherence", fontsize=16)
    figure.tight_layout()
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def plot_subject_sessions(pca_values, metadata, output_file):
    figure, axes = plt.subplots(3, 5, figsize=(18, 10), sharex=True, sharey=True)
    color_map = ListedColormap(plt.get_cmap("Set1").colors[:3])
    color_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], color_map.N)

    for subject_id, axis in zip(
        sorted(metadata["subject_id"].unique()),
        axes.flatten(),
    ):
        subject_mask = metadata["subject_id"] == subject_id
        points = axis.scatter(
            pca_values[subject_mask, 0],
            pca_values[subject_mask, 1],
            c=metadata.loc[subject_mask, "session_id"],
            cmap=color_map,
            norm=color_norm,
            s=28,
            alpha=0.8,
        )
        axis.set_title(f"Subject {subject_id:02d}")
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")

    figure.suptitle(
        "The same PCA space shown separately for each subject",
        fontsize=16,
    )
    figure.colorbar(
        points,
        ax=axes.flatten().tolist(),
        ticks=[1, 2, 3],
        label="Session",
        shrink=0.8,
    )
    figure.savefig(output_file, dpi=200)
    plt.close(figure)


def main():
    args = parse_args()

    project_path = os.getcwd()
    input_path = os.path.join(
        project_path,
        "derivatives",
        "connectivity",
        DATASET,
        "coherence",
        args.segment,
    )
    output_path = os.path.join(input_path, "structure_analysis")
    os.makedirs(output_path, exist_ok=True)

    metadata = pd.read_csv(os.path.join(input_path, "metadata.csv"))
    features = load_features(input_path, metadata)
    features = StandardScaler().fit_transform(features).astype(np.float32)

    pca = PCA(
        n_components=N_PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=RANDOM_SEED,
    )
    pca_values = pca.fit_transform(features)

    plot_overview(
        pca_values,
        metadata,
        pca.explained_variance_ratio_,
        os.path.join(output_path, "pca_overview.png"),
    )
    plot_subject_sessions(
        pca_values,
        metadata,
        os.path.join(output_path, "pca_sessions_within_subject.png"),
    )

    nearest_neighbors = NearestNeighbors(n_neighbors=2)
    nearest_neighbors.fit(pca_values)
    nearest_index = nearest_neighbors.kneighbors(
        return_distance=False
    )[:, 1]

    subject_ids = metadata["subject_id"].to_numpy()
    session_ids = metadata["session_id"].to_numpy()
    trial_ids = metadata["trial"].to_numpy()
    emotions = metadata["emotion"].to_numpy()

    metrics = {
        "segment": args.segment,
        "pca_components": N_PCA_COMPONENTS,
        "pca_explained_variance": pca.explained_variance_ratio_.sum(),
        "silhouette_subject": silhouette_score(pca_values, subject_ids),
        "silhouette_session": silhouette_score(pca_values, session_ids),
        "silhouette_trial": silhouette_score(pca_values, trial_ids),
        "silhouette_emotion": silhouette_score(pca_values, emotions),
        "nearest_same_subject": np.mean(
            subject_ids == subject_ids[nearest_index]
        ),
        "nearest_same_session": np.mean(
            session_ids == session_ids[nearest_index]
        ),
        "nearest_same_subject_session": np.mean(
            (subject_ids == subject_ids[nearest_index])
            & (session_ids == session_ids[nearest_index])
        ),
        "nearest_same_trial": np.mean(
            trial_ids == trial_ids[nearest_index]
        ),
        "nearest_same_emotion": np.mean(
            emotions == emotions[nearest_index]
        ),
        "chance_same_subject": 44 / 674,
        "chance_same_session": 224 / 674,
        "chance_same_subject_session": 14 / 674,
        "chance_same_trial": 44 / 674,
        "chance_same_emotion": 224 / 674,
    }

    residuals, group_indices = remove_subject_trial_means(
        features,
        metadata,
    )
    residual_pca_model = PCA(
        n_components=N_PCA_COMPONENTS,
        svd_solver="randomized",
        random_state=RANDOM_SEED,
    )
    residual_pca = residual_pca_model.fit_transform(residuals)

    session_r2, session_p_value, null_r2_95 = permutation_test_session(
        residual_pca,
        metadata,
        group_indices,
    )

    metrics["residual_pca_explained_variance"] = (
        residual_pca_model.explained_variance_ratio_.sum()
    )
    metrics["session_residual_r2"] = session_r2
    metrics["session_permutation_p"] = session_p_value
    metrics["session_null_r2_95"] = null_r2_95

    metrics = pd.DataFrame([metrics])
    metrics.to_csv(
        os.path.join(output_path, "structure_metrics.csv"),
        index=False,
    )

    print(metrics.T.to_string(header=False))
    print(f"\nSaved analysis to {output_path}")


if __name__ == "__main__":
    main()
