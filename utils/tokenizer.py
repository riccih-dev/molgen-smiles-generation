import re
import pickle
from collections import Counter

# Regex that splits a SMILES string into tokens
# handles multi-character atoms first (Cl, Br, Si...)
SMILES_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|Si|Se|N|O|S|P|F|I|b|c|n|o|s|p"
    r"|\(|\)|\.|=|#|-|\+|\\|\/|:|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)

# special token
PAD = "<pad>"
SOS = "<sos>"
EOS = "<eos>"
UNK = "<unk>"


class Tokenizer:
    """
    Tokenizer
    Before model can learn, convert each character into a number or a special token:
        - <sos> = start of sequence
        - <eos> = end of sequence
        - <pad> = blank filler to make all sequences the same length
    vocabulary has 66 unique tokens covering all characters found in drug-like SMILES
    """

    def __init__(self):
        self.char2idx: dict[str, int] = {}
        self.idx2char: dict[int, str] = {}

    def tokenize(self, smiles: str) -> list[str]:
        return SMILES_REGEX.findall(smiles)

    def build_vocab(self, smiles_list: list[str]) -> "Tokenizer":
        """
        reads all training molecules, counts every unique token that appears,
        sorts them, assigns each a number + adds 4 special tokens
        """
        counter: Counter = Counter()
        for smi in smiles_list:
            counter.update(self.tokenize(smi))
        specials = [PAD, SOS, EOS, UNK]
        vocab = specials + sorted(counter.keys())
        self.char2idx = {c: i for i, c in enumerate(vocab)}
        self.idx2char = {i: c for c, i in self.char2idx.items()}
        return self

    def encode(
        self, smiles: str, add_sos: bool = True, add_eos: bool = True
    ) -> list[int]:
        """
        encode text to numbers for the model
        """
        ids = []
        if add_sos:
            ids.append(self.char2idx[SOS])
        for t in self.tokenize(smiles):
            ids.append(self.char2idx.get(t, self.char2idx[UNK]))
        if add_eos:
            ids.append(self.char2idx[EOS])
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        converts numbers back to text for the result, stops as soon as it sees <eos> (end of sequence)
        """
        special = {
            self.char2idx[PAD],
            self.char2idx[SOS],
            self.char2idx[EOS],
            self.char2idx[UNK],
        }
        tokens = []
        for i in ids:
            if i == self.char2idx[EOS]:
                break
            if i in special:
                if not skip_special:
                    tokens.append(self.idx2char[i])
            else:
                tokens.append(self.idx2char.get(i, ""))
        return "".join(tokens)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Tokenizer":
        with open(path, "rb") as f:
            return pickle.load(f)

    @property
    def vocab_size(self) -> int:
        return len(self.char2idx)

    @property
    def pad_idx(self) -> int:
        return self.char2idx[PAD]

    @property
    def sos_idx(self) -> int:
        return self.char2idx[SOS]

    @property
    def eos_idx(self) -> int:
        return self.char2idx[EOS]
