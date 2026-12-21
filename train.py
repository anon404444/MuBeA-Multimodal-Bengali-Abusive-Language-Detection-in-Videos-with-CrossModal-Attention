import argparse
import os
import warnings
from argparse import Namespace

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from dataset import CustomDataset
from iteration import train_model, validate
from model import Multimodal_LLM

warnings.filterwarnings("ignore")


def get_default_device():
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_media_paths(df, video_dir=None, audio_dir=None):
    """Optionally remap CSV media paths (e.g. Kaggle paths) to local directories."""
    df = df.copy()

    def _remap(path_value, base_dir):
        if not isinstance(path_value, str) or not base_dir:
            return path_value
        basename = os.path.basename(path_value)
        candidate = os.path.join(base_dir, basename)
        return candidate

    if video_dir is not None:
        df["video_path"] = df["video_path"].apply(lambda p: _remap(p, video_dir))
    if audio_dir is not None:
        df["audio_path"] = df["audio_path"].apply(lambda p: _remap(p, audio_dir))

    return df


def build_config(
    device=None,
    video_encoder="facebook/timesformer-base-finetuned-k400",
    audio_encoder="openai/whisper-small",
    results_dir="./results",
    file_name="gpt2_timesformer_whisper_abusive_0",
):
    tasks_bool = {"abusive": True}
    tasks = [k for k, v in tasks_bool.items() if v]

    resolved_device = torch.device(device if device is not None else get_default_device())

    return Namespace(
        file_name=file_name,
        device=resolved_device,
        tokenizer_path="ckpts",
        tasks=tasks,
        abusive_bool=tasks_bool["abusive"],
        video_encoder=video_encoder,
        audio_encoder=audio_encoder,
        lstm_or_conv=False,
        image_conv_kernel=23,
        image_conv_stride=3,
        image_conv_padding=8,
        video_conv_kernel=36,
        video_conv_stride=24,
        video_conv_padding=0,
        audio_conv_kernel=50,
        audio_conv_stride=23,
        audio_conv_padding=1,
        llm_embed_dim=768,
        llm_output_dim=768,
        attn_dropout=0.1,
        is_add_bias_kv=True,
        is_add_zero_attn=True,
        attention_heads=8,
        image_dim=768,
        video_dim=768,
        audio_dim=768,
        image_seq_len=197,
        video_seq_len=1569,  # TimeSformer (1568 + 1 CLS token)
        audio_seq_len=1500,
        min_mm_seq_len=64,
        lstm_num_layers=1,
        tokenizer_max_len=128,
        add_pooling=False,
        train=True,
        directory="./",
        results_directory=results_dir,
    )


def build_model(config, batch_size=2, text_encoder="sagorsarker/bangla-bert-base"):
    tokenizer = AutoTokenizer.from_pretrained(text_encoder)
    adapter_llm = AutoModel.from_pretrained(text_encoder)
    tokenizer.bos_token_id = 1
    tokenizer.eos_token_id = 2

    model = Multimodal_LLM(
        batch_size=batch_size,
        config=config,
        tokenizer=tokenizer,
        adapter_llm=adapter_llm,
    )
    return model, tokenizer


def load_splits(
    data_csv="BALD.csv",
    test_csv=None,
    video_dir=None,
    audio_dir=None,
    sample_size=None,
    test_size=0.1,
    val_size=0.1,
    seed=28703,
):
    df = pd.read_csv(data_csv)
    required_columns = {"text", "abusive", "video_path", "audio_path"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset CSV is missing required columns: {', '.join(sorted(missing_columns))}"
        )
    df = resolve_media_paths(df, video_dir=video_dir, audio_dir=audio_dir)

    if sample_size is not None:
        df = df.sample(sample_size, random_state=seed)

    df_train_val, df_test = train_test_split(
        df, stratify=df["abusive"], test_size=test_size, random_state=seed
    )
    df_train, df_val = train_test_split(
        df_train_val,
        stratify=df_train_val["abusive"],
        test_size=val_size,
        random_state=seed,
    )

    if test_csv is not None:
        df_extra_test = pd.read_csv(test_csv)
        missing_columns = required_columns.difference(df_extra_test.columns)
        if missing_columns:
            raise ValueError(
                f"Additional test CSV is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        df_extra_test = resolve_media_paths(
            df_extra_test, video_dir=video_dir, audio_dir=audio_dir
        )
        df_test = pd.concat([df_test, df_extra_test], ignore_index=True)

    return df_train, df_val, df_test


def add_common_args(parser):
    parser.add_argument(
        "--data_csv",
        type=str,
        default="BALD.csv",
        help="Path to the dataset CSV file (default: BALD.csv).",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default=None,
        help="Optional additional test CSV to concatenate to the test split.",
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        default=None,
        help="Local directory containing the .mp4 video files (overrides CSV directory).",
    )
    parser.add_argument(
        "--audio_dir",
        type=str,
        default=None,
        help="Local directory containing the .npy audio files (overrides CSV directory).",
    )
    parser.add_argument(
        "--text_encoder",
        type=str,
        default="sagorsarker/bangla-bert-base",
        help="HuggingFace text encoder model name.",
    )
    parser.add_argument(
        "--video_encoder",
        type=str,
        default="facebook/timesformer-base-finetuned-k400",
        help="HuggingFace video encoder model name.",
    )
    parser.add_argument(
        "--audio_encoder",
        type=str,
        default="openai/whisper-small",
        help="HuggingFace audio encoder model name.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size for DataLoader (default: 2).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes (default: 4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=get_default_device(),
        help="Device to run on (e.g. cuda:0, cpu). Defaults to cuda:0 if available else cpu.",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Optional subset size to sample from data_csv for quick experiments.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=28703,
        help="Random seed for train/val/test splits (default: 28703).",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="./model_save.pth",
        help="Path to save or load model checkpoint (default: ./model_save.pth).",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./results",
        help="Directory to store JSON metrics and outputs (default: ./results).",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train MuBeA multimodal Bengali abusive language detection model."
    )
    add_common_args(parser)
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Learning rate for AdamW optimizer (default: 1e-5).",
    )
    parser.add_argument(
        "--eval_after_train",
        action="store_true",
        help="Run test-set evaluation using the best checkpoint after training finishes.",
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

    df_train, df_val, df_test = load_splits(
        data_csv=args.data_csv,
        test_csv=args.test_csv,
        video_dir=args.video_dir,
        audio_dir=args.audio_dir,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    print(f"Dataset splits -> train: {len(df_train)}, val: {len(df_val)}, test: {len(df_test)}")

    model, tokenizer = build_model(
        config=config,
        batch_size=args.batch_size,
        text_encoder=args.text_encoder,
    )

    train_ds = CustomDataset(dataframe=df_train, tokenizer=tokenizer, train=True)
    val_ds = CustomDataset(dataframe=df_val, tokenizer=tokenizer, train=False)

    train_dataloader = DataLoader(
        train_ds, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True
    )
    val_dataloader = DataLoader(
        val_ds, batch_size=args.batch_size, num_workers=args.num_workers
    )

    train_model(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        num_epochs=args.epochs,
        track_task="abusive",
        track_metric="f1",
        lr=args.lr,
        checkpoint_path=args.checkpoint_path,
    )

    if args.eval_after_train:
        print(f"\nLoading best checkpoint from {args.checkpoint_path} for test evaluation...")
        state_dict = torch.load(args.checkpoint_path, map_location=config.device)
        model.load_state_dict(state_dict)
        test_ds = CustomDataset(dataframe=df_test, tokenizer=tokenizer, train=False)
        test_dataloader = DataLoader(
            test_ds, batch_size=args.batch_size, num_workers=args.num_workers
        )
        validate(model, test_dataloader, config)


if __name__ == "__main__":
    main()
