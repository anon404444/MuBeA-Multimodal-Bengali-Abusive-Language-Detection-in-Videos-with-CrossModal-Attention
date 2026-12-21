from ast import literal_eval

import torch
from pytorchvideo.transforms import RandomShortSideScale
from torch.utils.data import Dataset
from torchvision.transforms import (
    Compose,
    Lambda,
    Normalize,
    RandomCrop,
    RandomHorizontalFlip,
)

from utils import prepare_batch, return_audio_tensor, return_video_tensor


class CustomDataset(Dataset):
    def __init__(self, dataframe, tokenizer, train=True):
        self.dataframe = dataframe
        self.train = train
        self.tokenizer = tokenizer

        if self.train:
            self.video_transform = Compose(
                [
                    Lambda(lambda x: x / 255.0),
                    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    RandomShortSideScale(min_size=256, max_size=320),
                    RandomCrop((224, 224)),
                    RandomHorizontalFlip(p=0.5),
                ]
            )
        else:
            self.video_transform = Compose(
                [
                    Lambda(lambda x: x / 255.0),
                    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        dialogue = self.dataframe["text"].iloc[idx]
        abusive_labels = torch.tensor(
            literal_eval(self.dataframe["abusive"].iloc[idx]), device="cpu"
        )

        video_path = self.dataframe["video_path"].iloc[idx]
        audio_path = self.dataframe["audio_path"].iloc[idx]

        audio = return_audio_tensor(audio_path)
        video = return_video_tensor(video_path, clip_len=8, frame_sample_rate=4)
        video = self.video_transform(video)

        sample = {
            "dialogue": dialogue,
            "abusive": abusive_labels,
            "video": video,
            "audio": audio,
        }
        sample = prepare_batch(batch=sample, tokenizer=self.tokenizer)
        return sample
