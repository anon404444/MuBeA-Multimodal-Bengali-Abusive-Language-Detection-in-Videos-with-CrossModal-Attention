import json
import os

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm


def train_one_epoch(model, train_dataloader, optimizer, config, devices=None):
    model = model.to(config.device)
    model.train()
    total_loss = 0.0

    for batch in tqdm(train_dataloader, desc="Training"):
        batch = {key: value.to(config.device) for key, value in batch.items()}

        optimizer.zero_grad()
        outputs = model(batch)
        loss = outputs["loss"]

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_dataloader)
    return average_loss


def validate(model, val_dataloader, config, devices=None):
    model = model.to(config.device)
    model.eval()
    task_metrics = {task: {"accuracy": 0.0, "f1": 0.0} for task in config.tasks}
    all_labels = {task: [] for task in config.tasks}
    all_predictions = {task: [] for task in config.tasks}

    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Evaluating"):
            inputs = {key: value.to(config.device) for key, value in batch.items()}
            outputs = model(inputs)

            for task in config.tasks:
                task_predictions = (
                    torch.argmax(outputs[task], dim=1).detach().cpu().numpy()
                )
                task_labels = torch.argmax(batch[task], dim=1).detach().cpu().numpy()

                task_accuracy = accuracy_score(task_labels, task_predictions)
                task_f1 = f1_score(task_labels, task_predictions, average="weighted")

                task_metrics[task]["accuracy"] += task_accuracy
                task_metrics[task]["f1"] += task_f1

                all_labels[task].extend(task_labels.tolist())
                all_predictions[task].extend(task_predictions.tolist())

    for task in config.tasks:
        task_metrics[task]["accuracy"] /= len(val_dataloader)
        task_metrics[task]["f1"] /= len(val_dataloader)
        task_metrics[task]["classification_report"] = classification_report(
            all_labels[task], all_predictions[task]
        )
        print(
            task,
            "\n",
            task_metrics[task]["accuracy"],
            "\n",
            task_metrics[task]["f1"],
            "\n",
            task_metrics[task]["classification_report"],
            "\n",
        )

    return task_metrics, all_labels, all_predictions


def train_model(
    model,
    train_dataloader,
    val_dataloader,
    config,
    num_epochs,
    track_task,
    track_metric,
    lr=1e-5,
    checkpoint_path="./model_save.pth",
    devices=None,
):
    model = model.to(config.device)
    history = {"train_validation": []}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best_val_metric = 0.0

    os.makedirs(config.results_directory, exist_ok=True)
    json_save_path = os.path.join(
        config.results_directory, f"results_{config.file_name}.json"
    )

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1} out of {num_epochs}")

        train_loss = train_one_epoch(model, train_dataloader, optimizer, config)
        print(f"Train loss: {train_loss}")

        val_metrics, _, _ = validate(model, val_dataloader, config)

        epoch_data = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_metrics": val_metrics,
        }
        history["train_validation"].append(epoch_data)

        with open(json_save_path, "w") as json_file:
            json.dump(history, json_file, indent=2)

        if val_metrics[track_task][track_metric] > best_val_metric:
            best_val_metric = val_metrics[track_task][track_metric]
            ckpt_dir = os.path.dirname(checkpoint_path)
            if ckpt_dir:
                os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model checkpoint to {checkpoint_path}")

    print("Training finished!")
    return history
