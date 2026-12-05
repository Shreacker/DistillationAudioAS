from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import soundfile as sf
from torch import Tensor
from torch.utils.data import Dataset

from data_utils.rawboost_aug import RawBoostConfig, apply_rawboost

def genSpoof_list(dir_meta, is_train=False, is_eval=False):
    d_meta = {}
    file_list = []
    with open(dir_meta, "r") as f:
        l_meta = f.readlines()

    if is_train:
        for line in l_meta:
            _, key, _, _, label = line.strip().split(" ")
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list

    elif is_eval:
        for line in l_meta:
            _, key, _, _, _ = line.strip().split(" ")
            file_list.append(key)
        return file_list
    else:
        for line in l_meta:
            _, key, _, _, label = line.strip().split(" ")
            file_list.append(key)
            d_meta[key] = 1 if label == "bonafide" else 0
        return d_meta, file_list


def pad(x, max_len=64600):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


def pad_random(x: np.ndarray, max_len: int = 64600):
    x_len = x.shape[0]
    # if duration is already long enough
    if x_len >= max_len:
        stt = np.random.randint(x_len - max_len + 1)
        return x[stt:stt + max_len]

    # if too short
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (num_repeats))[:max_len]
    return padded_x

class Dataset_ASVspoof2019_train(Dataset):
    def __init__(
            self, list_IDs, labels, base_dir,
            rawboost_config: Optional[RawBoostConfig]=RawBoostConfig(),
            rawboost_algo: Union[int, Sequence[int]]=0,
            rawboost_proba: float=1.0
    ):
        """
        list_IDs	: list of strings (each string: utt key)
        labels      : dictionary (key: utt key, value: label integer)
        base_dir    : Path to the folder than contains flac/
        rawboost_algo : 0 = off; 1-8 = algo types of RawBoost;
                        or a list such as [1, 2, 3] -> one random algo per utterance
        rawboost_proba : probability that an utterance is augmented (the rest stay clean)
        """
        self.list_IDs = list_IDs
        self.labels = labels
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)
        self.rawboost_config = rawboost_config or RawBoostConfig()
        self.rawboost_algo = rawboost_algo
        self.rawboost_proba = rawboost_proba

    def __len__(self):
        return len(self.list_IDs)

    def _rawboost(self, x: np.ndarray, fs: int) -> np.ndarray:
        if self.rawboost_algo == 0 or np.random.rand() >= self.rawboost_proba:
            return x
        algo = self.rawboost_algo
        if not isinstance(algo, int):
            algo = int(np.random.choice(algo))

        return apply_rawboost(x, fs, self.rawboost_config, algo) 

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X, fs = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X_pad = pad_random(X, self.cut)
        X_aug = self._rawboost(X_pad, fs)
        x_inp = Tensor(X_aug)
        y = self.labels[key]
        
        return x_inp, y, index


class Dataset_ASVspoof2019_devNeval(Dataset):
    def __init__(self, list_IDs, base_dir):
        """
        list_IDs	: list of strings (each string: utt key),
        base_dir    : Path to the folder than contains flac/
        """
        self.list_IDs = list_IDs
        self.base_dir = base_dir
        self.cut = 64600  # take ~4 sec audio (64600 samples)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        key = self.list_IDs[index]
        X, _ = sf.read(str(self.base_dir / f"flac/{key}.flac"))
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        
        return x_inp, key