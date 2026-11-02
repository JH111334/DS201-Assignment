import json
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def read_data(path):
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


class NerVocab:
    def __init__(self, train_path):
        data = read_data(train_path)
        words, tags = set(), set()
        for item in data:
            words.update(item["words"])
            tags.update(item["tags"])
        self.w2i = {"<pad>": 0, "<unk>": 1}
        for i, word in enumerate(sorted(words), 2):
            self.w2i[word] = i
        self.t2i = {tag: i for i, tag in enumerate(sorted(tags))}
        self.i2t = {i: tag for tag, i in self.t2i.items()}


class PhoNER(Dataset):
    def __init__(self, path, vocab):
        self.data = read_data(path)
        self.vocab = vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_ids = [self.vocab.w2i.get(word, 1) for word in item["words"]]
        labels = [self.vocab.t2i[tag] for tag in item["tags"]]
        return {"input_ids": torch.tensor(input_ids), "label": torch.tensor(labels)}


def collate_fn(items):
    lengths = torch.tensor([len(item["input_ids"]) for item in items])
    max_len = int(lengths.max())
    inputs, labels = [], []
    for item in items:
        inputs.append(F.pad(item["input_ids"], (0, max_len - len(item["input_ids"])), value=0))
        labels.append(F.pad(item["label"], (0, max_len - len(item["label"])), value=-100))
    return {"input_ids": torch.stack(inputs), "lengths": lengths,
            "label": torch.stack(labels)}
