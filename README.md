# MuBeA-Multimodal-Bengali-Abusive-Language-Detection-in-Videos-with-CrossModal-Attention 

MuBeA is a multimodal Bengali abusive-language classifier that combines text, video, and audio features with cross-modal attention. The notebook workflow is available as standard Python scripts so that training, evaluation, and analysis can be run from a terminal.

## Project files

- `train.py` — split the dataset, train the model, save the best checkpoint, and optionally evaluate it.
- `evaluate.py` — evaluate a saved checkpoint.
- `analysis.py` — generate precision-recall and t-SNE plots, or regenerate plots from saved analysis data.
- `dataset.py`, `utils.py`, `model.py`, `additional_modules.py`, and `iteration.py` — shared dataset, preprocessing, model, and training code.
- `BALD.csv` — example dataset manifest. The media assets are downloaded separately.

## Requirements and installation

Python 3.10 or 3.11 is recommended. PyTorch can use a CPU, CUDA, or Apple Silicon MPS device; install a platform-appropriate PyTorch build if the default pip wheels do not match your system.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first run downloads the text, video, and audio encoder weights from Hugging Face, so an internet connection and sufficient disk space are required.

## Dataset and media

Download the video files from the [MuBeA video folder on Google Drive](https://drive.google.com/drive/folders/1zcqWQDm9_p-jXAQITfNwm7LBdF_YHMh5?usp=sharing), then extract them locally. Place the `.mp4` video files together in one directory. The CSV manifest must include `text`, `abusive`, `video_path`, and `audio_path` columns. The audio paths must point to pre-extracted `.npy` audio waveforms sampled at 16 kHz; provide their directory separately if needed.

The scripts can replace the directory portion of media paths in the CSV using `--video_dir` and `--audio_dir`, matching files by basename. This is useful when the manifest contains paths from another environment (for example, Kaggle paths). Keep `BALD.csv` in the project directory or pass another manifest with `--data_csv`.

## Train

Run from the project directory and replace the example media locations with your local paths:

```bash
python train.py \
	--data_csv BALD.csv \
	--video_dir /path/to/videos \
	--audio_dir /path/to/audio_npy \
	--epochs 1 \
	--batch_size 2 \
	--eval_after_train
```

Training writes the best model to `model_save.pth` and validation history under `results/`. For a quick smoke test, `--sample_size N` trains on a stratified subset; both classes need enough samples for the train/validation/test splits. Use `python train.py --help` to see all options.

## Evaluate a checkpoint

```bash
python evaluate.py \
	--data_csv BALD.csv \
	--video_dir /path/to/videos \
	--audio_dir /path/to/audio_npy \
	--checkpoint_path ./model_save.pth \
	--save_predictions
```

Evaluation results and optional predictions are written to `results/`. To include an additional test manifest, pass `--test_csv /path/to/extra_test.csv` to either training/evaluation workflow.

## Run analysis

Run inference on the test split and save precision-recall and t-SNE plots plus reusable analysis data:

```bash
python analysis.py \
	--data_csv BALD.csv \
	--video_dir /path/to/videos \
	--audio_dir /path/to/audio_npy \
	--checkpoint_path ./model_save.pth \
	--output_dir ./analysis_output \
	--save_dir ./saved_analysis_data
```

Regenerate plots from the saved analysis files without running model inference:

```bash
python analysis.py --load_saved \
	--save_dir ./saved_analysis_data \
	--output_dir ./analysis_output
```

The t-SNE embedding analysis uses the classifier logits as a proxy representation, matching the notebook implementation. Plots are saved as PNG files; add `--show` to display them interactively.