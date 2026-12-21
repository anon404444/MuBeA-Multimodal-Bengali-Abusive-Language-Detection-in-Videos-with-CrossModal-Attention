import argparse
import json
import os
import warnings

import torch
from torch.utils.data import DataLoader

from dataset import CustomDataset
from iteration import validate
from train import add_common_args, build_config, build_model, load_splits

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained MuBeA checkpoint on the test split."
    )
    add_common_args(parser)
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="Save task metrics, labels, and predictions to a JSON file in results_dir.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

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
    print(f"Test samples: {len(df_test)}")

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

    task_metrics, all_labels, all_predictions = validate(model, test_dataloader, config)

    print("Task metrics:", task_metrics)
    print("All labels:", all_labels)
    print("All predictions:", all_predictions)

    if args.save_predictions:
        os.makedirs(args.results_dir, exist_ok=True)
        out_path = os.path.join(args.results_dir, "test_evaluation.json")
        with open(out_path, "w") as f:
            json.dump(
                {
                    "task_metrics": task_metrics,
                    "all_labels": all_labels,
                    "all_predictions": all_predictions,
                },
                f,
                indent=2,
            )
        print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
