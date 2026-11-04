import json
import pickle
from collections import Counter
from underthesea import word_tokenize

class Vocabulary:
    def __init__(self, freq_threshold: int = 3):
        self.freq_threshold = freq_threshold
        self.itos = {0: "<pad>", 1: "<sos>", 2: "<eos>", 3: "<unk>"}
        self.stoi = {v: k for k, v in self.itos.items()}

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        text = text.lower().strip()
        segmented = word_tokenize(text, format="text")
        return segmented.split()

    def build_vocabulary(self, sentence_list: list[str]):
        frequencies = Counter()
        idx = 4

        for sentence in sentence_list:
            for word in self.tokenize(sentence):
                frequencies[word] += 1
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

    def numericalize(self, text: str) -> list[int]:
        tokenized_text = self.tokenize(text)
        return [self.stoi.get(token, self.stoi["<unk>"]) for token in tokenized_text]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"itos": self.itos, "stoi": self.stoi}, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.itos = data["itos"]
            self.stoi = data["stoi"]