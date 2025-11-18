import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np


class DigitDataset(Dataset):
    def __init__(self, images, labels=None, transform=None):
        """
        images: numpy array (N, 28, 28)
        labels: numpy array (N,) or None
        """
        self.images = images
        self.labels = labels
        self.transform = transform or transforms.ToTensor()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 画像を 0~255 の uint8 に戻して PIL に変換
        img = Image.fromarray((self.images[idx] * 255).astype(np.uint8))

        # transform適用（Tensor化）
        img = self.transform(img)

        # ラベルあり/なしで返すものを変える
        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return img, label
        else:
            return img
