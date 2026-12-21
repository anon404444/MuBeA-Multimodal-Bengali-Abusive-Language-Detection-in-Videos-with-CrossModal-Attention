import argparse
import os
import pickle
import warnings

import matplotlib
import numpy as np
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import (
    auc,
    average_precision_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Use non-interactive backend unless --show is explicitly passed at runtime
if "--show" not in os.sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class PrecisionRecallAnalyzer:
    """
    Publication-grade Precision-Recall analysis with F1 iso-curves.

    Computes PR curves with overlaid F1 iso-curves for binary classification,
    calculates AUPRC, and marks baseline performance.
    """

    def __init__(self, y_true, y_pred_proba, class_names=None):
        self.y_true = np.array(y_true)
        self.y_pred_proba = np.array(y_pred_proba)
        self.class_names = class_names if class_names is not None else ["Non-Abusive", "Abusive"]
        self.pos_label = 1
        self.baseline_precision = np.mean(self.y_true)

    def compute_pr_curve(self):
        precision, recall, thresholds = precision_recall_curve(
            self.y_true, self.y_pred_proba, pos_label=self.pos_label
        )
        auprc = auc(recall, precision)
        avg_precision = average_precision_score(self.y_true, self.y_pred_proba)
        return precision, recall, thresholds, auprc, avg_precision

    def compute_f1_isocurves(self, f1_values=None, num_points=1000):
        if f1_values is None:
            f1_values = [0.2, 0.4, 0.6, 0.8]

        isocurves = {}
        for f1 in f1_values:
            recall_vals = np.linspace(0.01, 1.0, num_points)
            precision_vals = []
            for r in recall_vals:
                denominator = 2 * r - f1
                if denominator > 0:
                    p = (f1 * r) / denominator
                    precision_vals.append(p if 0 <= p <= 1 else np.nan)
                else:
                    precision_vals.append(np.nan)

            valid_idx = ~np.isnan(precision_vals)
            isocurves[f1] = (recall_vals[valid_idx], np.array(precision_vals)[valid_idx])

        return isocurves

    def plot_pr_curve_with_f1_isocurves(
        self, figsize=(12, 8), dpi=300, f1_values=None, save_path=None, show=False
    ):
        precision, recall, _, auprc, avg_precision = self.compute_pr_curve()

        if f1_values is None:
            f1_values = [0.2, 0.4, 0.6, 0.8]
        isocurves = self.compute_f1_isocurves(f1_values)

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        colors_f1 = plt.cm.Greys(np.linspace(0.3, 0.6, len(f1_values)))
        for i, f1 in enumerate(sorted(f1_values)):
            recall_iso, precision_iso = isocurves[f1]
            ax.plot(
                recall_iso,
                precision_iso,
                "--",
                color=colors_f1[i],
                linewidth=1.5,
                alpha=0.6,
                label=f"$F_1$ = {f1}",
            )
            if len(recall_iso) > 0:
                mid_idx = len(recall_iso) // 2
                ax.text(
                    recall_iso[mid_idx],
                    precision_iso[mid_idx],
                    f"{f1}",
                    fontsize=9,
                    color=colors_f1[i],
                    alpha=0.7,
                    weight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor="none"),
                )

        ax.plot(
            recall,
            precision,
            "-",
            color="#1f77b4",
            linewidth=3.0,
            label=f"{self.class_names[1]} (AUPRC = {auprc:.4f})",
            zorder=5,
        )

        ax.axhline(
            y=self.baseline_precision,
            color="red",
            linestyle=":",
            linewidth=2.5,
            alpha=0.8,
            label=f"Baseline = {self.baseline_precision:.4f}",
            zorder=4,
        )

        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        ax.plot(
            recall[optimal_idx],
            precision[optimal_idx],
            "o",
            color="#2ca02c",
            markersize=10,
            label=f"Optimal ($F_1$ = {f1_scores[optimal_idx]:.4f})",
            zorder=6,
            markeredgecolor="darkgreen",
            markeredgewidth=1.5,
        )

        ax.set_xlabel("Recall (True Positive Rate)", fontsize=13, weight="bold")
        ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=13, weight="bold")
        ax.set_title(
            "Precision-Recall Curve with F1 Iso-curves\nMultimodal Hate Speech Detection",
            fontsize=14,
            weight="bold",
            pad=20,
        )
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.8)
        ax.legend(loc="best", fontsize=11, framealpha=0.95, edgecolor="black", fancybox=True)

        textstr = (
            f"AUPRC: {auprc:.4f}\n"
            f"Avg Precision: {avg_precision:.4f}\n"
            f"Baseline Precision: {self.baseline_precision:.4f}"
        )
        props = dict(boxstyle="round", facecolor="wheat", alpha=0.8, edgecolor="black")
        ax.text(
            0.98,
            0.02,
            textstr,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="bottom",
            horizontalalignment="right",
            bbox=props,
            family="monospace",
        )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return fig, ax

    def print_detailed_metrics(self):
        _, _, _, auprc, avg_precision = self.compute_pr_curve()

        print("=" * 70)
        print("PRECISION-RECALL ANALYSIS - DETAILED METRICS")
        print("=" * 70)
        print(f"\nArea Under Precision-Recall Curve (AUPRC): {auprc:.4f}")
        print(f"Average Precision Score: {avg_precision:.4f}")
        print(f"Baseline Precision (% Positive): {self.baseline_precision:.4f}")
        print(f"Class Balance: {np.sum(self.y_true)} positive / {len(self.y_true)} total")

        print("\n" + "=" * 70)
        print("PERFORMANCE AT KEY THRESHOLDS")
        print("=" * 70)

        for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
            y_pred = (self.y_pred_proba >= threshold).astype(int)
            if np.sum(y_pred) == 0:
                print(f"\nThreshold {threshold}: No positive predictions")
                continue

            p = precision_score(self.y_true, y_pred, zero_division=0)
            r = recall_score(self.y_true, y_pred, zero_division=0)
            f1 = f1_score(self.y_true, y_pred, zero_division=0)

            print(f"\nThreshold: {threshold}")
            print(f"  Precision: {p:.4f}")
            print(f"  Recall:    {r:.4f}")
            print(f"  F1 Score:  {f1:.4f}")

        print("\n" + "=" * 70)


class TSNEEmbeddingAnalyzer:
    """
    Publication-grade t-SNE analysis of latent embeddings.

    Performs dimensionality reduction on learned features, visualizes cluster
    structure, and computes clustering quality metrics.
    """

    def __init__(self, embeddings, labels, label_names=None, random_state=42):
        self.embeddings = np.array(embeddings)
        self.labels = np.array(labels)
        self.random_state = random_state
        self.n_samples, self.n_features = self.embeddings.shape
        self.label_names = (
            label_names if label_names is not None else {0: "Non-Abusive", 1: "Abusive"}
        )

        self.scaler = StandardScaler()
        self.embeddings_scaled = self.scaler.fit_transform(self.embeddings)

        print("Applying PCA preprocessing...")
        pca = PCA(n_components=min(50, self.n_features), random_state=random_state)
        self.embeddings_pca = pca.fit_transform(self.embeddings_scaled)
        print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")
        print(f"Reduced to {self.embeddings_pca.shape[1]} dimensions")

        self.tsne_embeddings = None

    def fit_tsne(
        self, perplexity=30, n_components=2, early_exaggeration=12.0, n_iter=1000, verbose=1
    ):
        import openTSNE

        print(f"\nFitting t-SNE with perplexity={perplexity}...")
        self.tsne = openTSNE.TSNE(
            n_components=n_components,
            perplexity=perplexity,
            metric="euclidean",
            n_jobs=8,
            random_state=self.random_state,
            verbose=verbose,
            early_exaggeration=early_exaggeration,
            n_iter=n_iter,
            learning_rate=200,
            initialization="pca",
        )
        self.tsne_embeddings = self.tsne.fit(self.embeddings_pca)
        print("t-SNE fitting completed")
        return self.tsne_embeddings

    def compute_clustering_metrics(self):
        if self.tsne_embeddings is None:
            raise ValueError("Must call fit_tsne() first")

        print("\nComputing clustering quality metrics...")
        silhouette = silhouette_score(
            self.tsne_embeddings, self.labels, sample_size=min(5000, len(self.labels))
        )
        davies_bouldin = davies_bouldin_score(self.tsne_embeddings, self.labels)
        calinski_harabasz = calinski_harabasz_score(self.tsne_embeddings, self.labels)

        print(f"Silhouette Score: {silhouette:.4f}")
        print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
        print(f"Calinski-Harabasz Index: {calinski_harabasz:.4f}")

        return {
            "silhouette": silhouette,
            "davies_bouldin": davies_bouldin,
            "calinski_harabasz": calinski_harabasz,
        }

    def compute_per_class_silhouette(self):
        sample_silhouette_vals = silhouette_samples(self.tsne_embeddings, self.labels)
        per_class = {}
        for label in np.unique(self.labels):
            class_mask = self.labels == label
            per_class[self.label_names.get(label, f"Class {label}")] = {
                "silhouette": sample_silhouette_vals[class_mask].mean(),
                "std": sample_silhouette_vals[class_mask].std(),
                "n_samples": np.sum(class_mask),
            }
        return per_class

    def plot_tsne_embedding(
        self,
        figsize=(14, 10),
        dpi=300,
        alpha=0.6,
        marker_size=50,
        save_path=None,
        title_suffix="",
        show=False,
    ):
        if self.tsne_embeddings is None:
            raise ValueError("Must call fit_tsne() first")

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        unique_labels = np.unique(self.labels)
        palette = sns.color_palette("husl", len(unique_labels))
        label_to_color = {label: palette[i] for i, label in enumerate(unique_labels)}
        colors = [label_to_color[label] for label in self.labels]

        ax.scatter(
            self.tsne_embeddings[:, 0],
            self.tsne_embeddings[:, 1],
            c=colors,
            s=marker_size,
            alpha=alpha,
            edgecolors="black",
            linewidth=0.5,
            rasterized=True,
        )

        handles = []
        for i, label in enumerate(unique_labels):
            label_name = self.label_names.get(label, f"Class {label}")
            count = np.sum(self.labels == label)
            handles.append(
                plt.Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=palette[i],
                    markersize=10,
                    label=f"{label_name} (n={count})",
                    markeredgecolor="black",
                    markeredgewidth=0.5,
                )
            )

        ax.legend(
            handles=handles,
            loc="upper right",
            fontsize=11,
            framealpha=0.95,
            edgecolor="black",
            fancybox=True,
        )

        ax.set_xlabel("t-SNE Dimension 1", fontsize=13, weight="bold")
        ax.set_ylabel("t-SNE Dimension 2", fontsize=13, weight="bold")
        title = "t-SNE Visualization of Learned Embeddings\nMultimodal Hate Speech Detection"
        if title_suffix:
            title += f"\n{title_suffix}"
        ax.set_title(title, fontsize=14, weight="bold", pad=20)
        ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)

        metrics = self.compute_clustering_metrics()
        textstr = (
            f"Silhouette: {metrics['silhouette']:.4f}\n"
            f"Davies-Bouldin: {metrics['davies_bouldin']:.4f}\n"
            f"Calinski-Harabasz: {metrics['calinski_harabasz']:.2f}"
        )
        props = dict(boxstyle="round", facecolor="lightblue", alpha=0.85, edgecolor="black")
        ax.text(
            0.02,
            0.98,
            textstr,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            horizontalalignment="left",
            bbox=props,
            family="monospace",
        )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return fig, ax

    def plot_silhouette_analysis(
        self, figsize=(12, 8), dpi=300, save_path=None, show=False
    ):
        if self.tsne_embeddings is None:
            raise ValueError("Must call fit_tsne() first")

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        sample_silhouette_vals = silhouette_samples(self.tsne_embeddings, self.labels)

        y_lower = 10
        palette = sns.color_palette("husl", len(np.unique(self.labels)))

        for i, label in enumerate(sorted(np.unique(self.labels))):
            class_silhouette_vals = np.sort(sample_silhouette_vals[self.labels == label])
            y_upper = y_lower + class_silhouette_vals.shape[0]
            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                class_silhouette_vals,
                facecolor=palette[i],
                edgecolor=palette[i],
                alpha=0.7,
                label=self.label_names.get(label, f"Class {label}"),
            )
            y_lower = y_upper + 10

        silhouette_avg = silhouette_score(
            self.tsne_embeddings, self.labels, sample_size=min(5000, len(self.labels))
        )
        ax.axvline(
            x=silhouette_avg,
            color="red",
            linestyle="--",
            linewidth=2.5,
            label=f"Average Silhouette = {silhouette_avg:.4f}",
        )

        ax.set_xlabel("Silhouette Coefficient", fontsize=12, weight="bold")
        ax.set_ylabel("Class Label", fontsize=12, weight="bold")
        ax.set_title(
            "Silhouette Analysis for t-SNE Clusters", fontsize=13, weight="bold", pad=15
        )
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=10, framealpha=0.95, edgecolor="black")
        ax.grid(True, alpha=0.3, axis="x")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
            print(f"Figure saved to {save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

        return fig, ax

    def print_summary_report(self):
        print("\n" + "=" * 70)
        print("t-SNE EMBEDDING ANALYSIS - SUMMARY REPORT")
        print("=" * 70)

        print("\nDataset Information:")
        print(f"  Total samples: {self.n_samples}")
        print(f"  Original feature dimension: {self.n_features}")
        print(f"  PCA reduced dimension: {self.embeddings_pca.shape[1]}")
        print(f"  t-SNE output dimension: {self.tsne_embeddings.shape[1]}")

        print("\nClass Distribution:")
        for label in sorted(np.unique(self.labels)):
            count = np.sum(self.labels == label)
            percentage = 100 * count / self.n_samples
            label_name = self.label_names.get(label, f"Class {label}")
            print(f"  {label_name}: {count} samples ({percentage:.2f}%)")

        metrics = self.compute_clustering_metrics()

        print("\nClustering Quality Metrics:")
        print(f"  Silhouette Score: {metrics['silhouette']:.4f}")
        print("    (Range: [-1, 1], Higher is better)")
        if metrics["silhouette"] > 0.5:
            interp = "EXCELLENT cluster separation"
        elif metrics["silhouette"] > 0.3:
            interp = "GOOD cluster separation"
        else:
            interp = "FAIR/POOR cluster separation"
        print(f"    Interpretation: {interp}")

        print(f"\n  Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}")
        print("    (Range: [0, inf), Lower is better)")
        if metrics["davies_bouldin"] < 1.0:
            interp = "EXCELLENT cluster separation"
        elif metrics["davies_bouldin"] < 2.0:
            interp = "GOOD cluster separation"
        else:
            interp = "FAIR/POOR cluster separation"
        print(f"    Interpretation: {interp}")

        print(f"\n  Calinski-Harabasz Index: {metrics['calinski_harabasz']:.4f}")
        print("    (Range: [0, inf), Higher is better)")

        print("\nPer-Class Silhouette Scores:")
        for class_name, stats in self.compute_per_class_silhouette().items():
            print(f"  {class_name}:")
            print(f"    Mean Silhouette: {stats['silhouette']:.4f} (+/-{stats['std']:.4f})")
            print(f"    Samples: {stats['n_samples']}")

        print("\n" + "=" * 70)


def get_logits_and_labels(model, dataloader, config):
    """Extract raw logits, softmax probabilities, and ground truth labels."""
    model = model.to(config.device)
    model.eval()
    all_logits = []
    all_labels = []
    all_proba = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting logits"):
            inputs = {key: value.to(config.device) for key, value in batch.items()}
            outputs = model(inputs)

            task_logits = outputs["abusive"]
            task_proba = torch.softmax(task_logits, dim=1)
            task_labels = torch.argmax(batch["abusive"], dim=1)

            all_logits.append(task_logits.detach().cpu().numpy())
            all_proba.append(task_proba.detach().cpu().numpy())
            all_labels.append(task_labels.detach().cpu().numpy())

    return (
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_proba, axis=0),
    )


def extract_hidden_embeddings(model, dataloader, config, layer_name="llm_outputs"):
    """Extract model logits as proxy embeddings along with ground truth labels."""
    model = model.to(config.device)
    model.eval()
    all_embeddings = []
    all_labels = []

    print(f"Extracting {layer_name} embeddings...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting embeddings"):
            inputs = {key: value.to(config.device) for key, value in batch.items()}
            outputs = model(inputs)
            abusive_logits = outputs["abusive"]
            all_embeddings.append(abusive_logits.detach().cpu().numpy())
            labels = torch.argmax(batch["abusive"], dim=1).detach().cpu().numpy()
            all_labels.append(labels)

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    print(f"Extracted embeddings shape: {embeddings.shape}")
    print(f"Labels shape: {labels.shape}")
    return embeddings, labels


def extract_llm_hidden_states(model, dataloader, config):
    """Placeholder helper for capturing intermediate LLM hidden states via hooks."""
    model = model.to(config.device)
    model.eval()
    all_hidden_states = []
    all_labels = []

    print("Extracting LLM hidden states...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting hidden states"):
            inputs = {key: value.to(config.device) for key, value in batch.items()}
            model(inputs)
            labels = torch.argmax(batch["abusive"], dim=1).detach().cpu().numpy()
            all_labels.append(labels)

    return all_hidden_states, all_labels


def run_from_saved(save_dir, output_dir, show=False):
    os.makedirs(output_dir, exist_ok=True)

    f1_load_path = os.path.join(save_dir, "f1_curve_data.pkl")
    with open(f1_load_path, "rb") as f:
        f1_data = pickle.load(f)

    pr_analyzer = f1_data["pr_analyzer"]
    print(f"Loaded F1 curve data from {f1_load_path}")
    pr_analyzer.print_detailed_metrics()
    pr_analyzer.plot_pr_curve_with_f1_isocurves(
        figsize=(14, 10),
        dpi=300,
        f1_values=[0.2, 0.4, 0.6, 0.8],
        save_path=os.path.join(output_dir, "pr_curve_with_f1_isocurves_loaded.png"),
        show=show,
    )

    tsne_load_path = os.path.join(save_dir, "tsne_analysis_data.pkl")
    with open(tsne_load_path, "rb") as f:
        tsne_data = pickle.load(f)

    tsne_analyzer = tsne_data["tsne_analyzer"]
    print(f"\nLoaded t-SNE analysis data from {tsne_load_path}")
    tsne_analyzer.print_summary_report()
    tsne_analyzer.plot_tsne_embedding(
        figsize=(14, 10),
        dpi=300,
        alpha=0.65,
        marker_size=60,
        save_path=os.path.join(output_dir, "tsne_embedding_visualization_loaded.png"),
        title_suffix="Loaded from saved checkpoint",
        show=show,
    )
    tsne_analyzer.plot_silhouette_analysis(
        figsize=(12, 8),
        dpi=300,
        save_path=os.path.join(output_dir, "silhouette_analysis_loaded.png"),
        show=show,
    )
    print("\nAll visualizations loaded and generated successfully!")


def parse_args():
    from train import add_common_args

    parser = argparse.ArgumentParser(
        description="Run Precision-Recall and t-SNE analysis on a trained MuBeA model "
        "or regenerate plots from saved pickle files."
    )
    add_common_args(parser)
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./saved_analysis_data",
        help="Directory to save/load analysis pickle files (default: ./saved_analysis_data).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Directory to save generated PNG plots (default: current directory).",
    )
    parser.add_argument(
        "--perplexity",
        type=int,
        default=30,
        help="t-SNE perplexity parameter (default: 30).",
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=1000,
        help="Number of t-SNE optimization iterations (default: 1000).",
    )
    parser.add_argument(
        "--load_saved",
        action="store_true",
        help="Load saved pickle data from --save_dir instead of running model inference.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib plots interactively.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.load_saved:
        run_from_saved(args.save_dir, args.output_dir, show=args.show)
        return

    from dataset import CustomDataset
    from train import build_config, build_model, load_splits

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    config = build_config(
        device=args.device,
        video_encoder=args.video_encoder,
        audio_encoder=args.audio_encoder,
        results_dir=args.results_dir,
    )
    print(f"Using device: {config.device}")

    _, _, df_test = load_splits(
        data_csv=args.data_csv,
        test_csv=args.test_csv,
        video_dir=args.video_dir,
        audio_dir=args.audio_dir,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    model, tokenizer = build_model(
        config=config,
        batch_size=args.batch_size,
        text_encoder=args.text_encoder,
    )
    state_dict = torch.load(args.checkpoint_path, map_location=config.device)
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint from {args.checkpoint_path}")

    test_ds = CustomDataset(dataframe=df_test, tokenizer=tokenizer, train=False)
    test_dataloader = DataLoader(
        test_ds, batch_size=args.batch_size, num_workers=args.num_workers
    )

    # 1. Precision-Recall analysis
    print("Extracting model logits and probabilities...")
    y_true, logits, y_proba = get_logits_and_labels(model, test_dataloader, config)
    y_pred_proba = y_proba[:, 1]

    print(f"Ground truth shape: {y_true.shape}")
    print(f"Class distribution: {np.bincount(y_true)}")
    print(
        f"Probability stats (Abusive): min={y_pred_proba.min():.4f}, "
        f"max={y_pred_proba.max():.4f}, mean={y_pred_proba.mean():.4f}, "
        f"median={np.median(y_pred_proba):.4f}"
    )

    pr_analyzer = PrecisionRecallAnalyzer(
        y_true=y_true,
        y_pred_proba=y_pred_proba,
        class_names=["Non-Abusive", "Abusive"],
    )
    pr_analyzer.print_detailed_metrics()
    pr_analyzer.plot_pr_curve_with_f1_isocurves(
        figsize=(14, 10),
        dpi=300,
        f1_values=[0.2, 0.4, 0.6, 0.8],
        save_path=os.path.join(args.output_dir, "pr_curve_with_f1_isocurves.png"),
        show=args.show,
    )

    # 2. t-SNE embedding analysis
    embeddings, true_labels = extract_hidden_embeddings(model, test_dataloader, config)
    tsne_analyzer = TSNEEmbeddingAnalyzer(
        embeddings=embeddings,
        labels=true_labels,
        label_names={0: "Non-Abusive", 1: "Abusive"},
        random_state=42,
    )
    tsne_analyzer.fit_tsne(
        perplexity=args.perplexity,
        n_components=2,
        early_exaggeration=12.0,
        n_iter=args.n_iter,
        verbose=1,
    )
    tsne_analyzer.print_summary_report()
    tsne_analyzer.plot_tsne_embedding(
        figsize=(14, 10),
        dpi=300,
        alpha=0.65,
        marker_size=60,
        save_path=os.path.join(args.output_dir, "tsne_embedding_visualization.png"),
        title_suffix=f"Perplexity={args.perplexity}, Early Exaggeration=12",
        show=args.show,
    )
    tsne_analyzer.plot_silhouette_analysis(
        figsize=(12, 8),
        dpi=300,
        save_path=os.path.join(args.output_dir, "silhouette_analysis.png"),
        show=args.show,
    )

    # 3. Save analysis data for later reuse
    f1_save_path = os.path.join(args.save_dir, "f1_curve_data.pkl")
    with open(f1_save_path, "wb") as f:
        pickle.dump(
            {
                "y_true": y_true,
                "logits": logits,
                "y_pred_proba": y_pred_proba,
                "pr_analyzer": pr_analyzer,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"F1 curve data saved to {f1_save_path}")

    tsne_save_path = os.path.join(args.save_dir, "tsne_analysis_data.pkl")
    with open(tsne_save_path, "wb") as f:
        pickle.dump(
            {
                "embeddings": embeddings,
                "true_labels": true_labels,
                "tsne_embeddings": tsne_analyzer.tsne_embeddings,
                "tsne_analyzer": tsne_analyzer,
                "scaler": tsne_analyzer.scaler,
                "pca": None,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"t-SNE analysis data saved to {tsne_save_path}")


if __name__ == "__main__":
    main()
