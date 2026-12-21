"""Evaluate a Hugging Face vision-language model on the MuBeA video/text CSV."""

import argparse
import json
import os
import re

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm
from transformers import AutoProcessor

from vision_data import extract_middle_frame, load_evaluation_data, remap_video_path


INSTRUCTION = (
    "You are a content moderator. Consider both the video frame and its accompanying "
    "Bengali text. Decide whether the content contains abusive language or behavior. "
    'Reply with exactly one label: "Abusive" or "Non-Abusive".\n\nText: '
)
CLASS_NAMES = ["Non-Abusive", "Abusive"]


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_prediction(text):
    """Return 0/1 when a label is present, otherwise None (not silently guessed)."""
    normalized = re.sub(r"[\s_]+", "-", text.lower()).strip()
    if re.search(r"\b(non-?abusive|not-abusive|nonabusive)\b", normalized):
        return 0
    if re.search(r"\babusive\b", normalized):
        return 1
    return None


def load_model(args, device):
    """Load a Transformers-compatible VLM and an optional PEFT adapter."""
    try:
        from transformers import AutoModelForImageTextToText as VisionModel
    except ImportError:
        from transformers import AutoModelForVision2Seq as VisionModel

    load_kwargs = {}
    if args.dtype != "auto":
        load_kwargs["torch_dtype"] = getattr(torch, args.dtype)
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        load_kwargs["device_map"] = "auto"
    elif device.startswith("cuda"):
        load_kwargs["device_map"] = "auto"

    model = VisionModel.from_pretrained(args.model_name, **load_kwargs)
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    if not args.load_in_4bit and not device.startswith("cuda"):
        model.to(device)

    processor = AutoProcessor.from_pretrained(args.model_name)
    return model.eval(), processor


def predict(model, processor, image, text, device, max_new_tokens):
    """Generate a short classification response for one image/text pair."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": INSTRUCTION + str(text)},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    inputs = processor(
        images=image,
        text=prompt,
        add_special_tokens=False,
        return_tensors="pt",
    )
    model_device = getattr(model, "device", torch.device(device))
    inputs = {key: value.to(model_device) for key, value in inputs.items()}

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    input_length = inputs["input_ids"].shape[1]
    response = processor.decode(
        generated[0][input_length:], skip_special_tokens=True
    ).strip()
    return response


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a large vision-language model on MuBeA video/text samples."
    )
    parser.add_argument("--data-csv", default="BALD.csv", help="CSV dataset manifest.")
    parser.add_argument(
        "--video-dir",
        default=None,
        help="Optional local video directory; filenames are matched by basename.",
    )
    parser.add_argument(
        "--split",
        choices=("test", "all"),
        default="test",
        help="Evaluate the seeded held-out test split or every row (default: test).",
    )
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=28703)
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit.")
    parser.add_argument(
        "--model-name",
        default="unsloth/Llama-3.2-11B-Vision-Instruct",
        help="Transformers-compatible vision-language model ID or local model folder.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Optional PEFT/LoRA adapter directory to apply to --model-name.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load with bitsandbytes 4-bit quantization (CUDA/Linux recommended).",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
        help="Model weight dtype when not using 4-bit quantization.",
    )
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output-dir", default="./vision_evaluation")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.test_size <= 0 or args.test_size >= 1:
        raise ValueError("--test-size must be between 0 and 1")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment.")
    if args.load_in_4bit and not args.device.startswith("cuda"):
        raise ValueError("--load-in-4bit requires CUDA with bitsandbytes support.")

    dataframe = load_evaluation_data(
        args.data_csv,
        split=args.split,
        test_size=args.test_size,
        seed=args.seed,
        limit=args.limit,
    )
    print(f"Evaluating {len(dataframe)} rows with {args.model_name} on {args.device}")

    model, processor = load_model(args, args.device)
    records = []
    for row_index, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc="Evaluating"):
        video_path = remap_video_path(row["video_path"], args.video_dir)
        record = {
            "row": int(row_index),
            "video_path": video_path,
            "text": str(row["text"]),
            "true_label": CLASS_NAMES[int(row["_true_label"])],
            "raw_prediction": "",
            "predicted_label": "Unclear",
            "error": "",
        }
        try:
            if not os.path.isfile(video_path):
                raise FileNotFoundError(f"Video file not found: {video_path}")
            image = extract_middle_frame(video_path)
            raw_prediction = predict(
                model,
                processor,
                image,
                row["text"],
                args.device,
                args.max_new_tokens,
            )
            predicted_label = parse_prediction(raw_prediction)
            record["raw_prediction"] = raw_prediction
            if predicted_label is not None:
                record["predicted_label"] = CLASS_NAMES[predicted_label]
        except Exception as error:  # Record failures and continue with other rows.
            record["error"] = f"{type(error).__name__}: {error}"
            print(f"\nRow {row_index} failed: {record['error']}")
        records.append(record)

    os.makedirs(args.output_dir, exist_ok=True)
    predictions_path = os.path.join(args.output_dir, "vision_predictions.csv")
    import pandas as pd

    results = pd.DataFrame(records)
    results.to_csv(predictions_path, index=False)

    successful = results[
        results["error"].eq("") & results["predicted_label"].isin(CLASS_NAMES)
    ]
    true_labels = [CLASS_NAMES.index(label) for label in successful["true_label"]]
    predicted_labels = [CLASS_NAMES.index(label) for label in successful["predicted_label"]]
    if successful.empty:
        metrics = {"message": "No rows produced a parseable prediction."}
    else:
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predicted_labels, average="binary", zero_division=0
        )
        metrics = {
            "model_name": args.model_name,
            "adapter_path": args.adapter_path,
            "requested_rows": len(results),
            "evaluated_rows": len(successful),
            "failed_rows": int(results["error"].ne("").sum()),
            "unclear_predictions": int(
                (results["error"].eq("") & results["predicted_label"].eq("Unclear")).sum()
            ),
            "coverage": len(successful) / len(results) if len(results) else 0.0,
            "accuracy": accuracy_score(true_labels, predicted_labels),
            "precision_abusive": precision,
            "recall_abusive": recall,
            "f1_abusive": f1,
            "confusion_matrix": confusion_matrix(
                true_labels, predicted_labels, labels=[0, 1]
            ).tolist(),
            "classification_report": classification_report(
                true_labels,
                predicted_labels,
                labels=[0, 1],
                target_names=CLASS_NAMES,
                output_dict=True,
                zero_division=0,
            ),
        }

    metrics_path = os.path.join(args.output_dir, "vision_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2, ensure_ascii=False)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Predictions saved to {predictions_path}")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()