"""Ein ganz einfacher Seq2Seq-Converter ohne externe Abhängigkeiten."""

from __future__ import annotations

import math
import random


class SimpleSeq2Seq:
    def __init__(self, vocab: str, hidden_size: int = 16, seed: int = 42) -> None:
        self.vocab = vocab
        self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

        self.start_token = "^"
        self.end_token = "$"
        if self.start_token not in self.stoi or self.end_token not in self.stoi:
            raise ValueError("Vokabular muss '^' und '$' enthalten.")

        self.vocab_size = len(vocab)
        self.hidden_size = hidden_size

        rng = random.Random(seed)

        def rand_matrix(rows: int, cols: int) -> list[list[float]]:
            return [[rng.uniform(-0.2, 0.2) for _ in range(cols)] for _ in range(rows)]

        self.embedding = rand_matrix(self.vocab_size, hidden_size)
        self.encoder_w = rand_matrix(hidden_size, hidden_size)
        self.decoder_w = rand_matrix(hidden_size, hidden_size)
        self.out_w = rand_matrix(hidden_size, self.vocab_size)

    @staticmethod
    def tanh_vec(v: list[float]) -> list[float]:
        return [math.tanh(x) for x in v]

    @staticmethod
    def vec_mat_mul(v: list[float], m: list[list[float]]) -> list[float]:
        cols = len(m[0])
        out = [0.0] * cols
        for j in range(cols):
            s = 0.0
            for i in range(len(v)):
                s += v[i] * m[i][j]
            out[j] = s
        return out

    @staticmethod
    def vec_add(a: list[float], b: list[float]) -> list[float]:
        return [x + y for x, y in zip(a, b)]

    def encode(self, text: str) -> list[float]:
        h = [0.0] * self.hidden_size
        for ch in text:
            if ch not in self.stoi:
                raise ValueError(f"Unbekanntes Zeichen: {ch!r}")
            x = self.embedding[self.stoi[ch]]
            h = self.tanh_vec(self.vec_add(self.vec_mat_mul(h, self.encoder_w), x))
        return h

    def decode(self, context: list[float], max_len: int = 30) -> str:
        h = context[:]
        current_id = self.stoi[self.start_token]
        result = []

        for _ in range(max_len):
            x = self.embedding[current_id]
            h = self.tanh_vec(self.vec_add(self.vec_mat_mul(h, self.decoder_w), x))
            logits = self.vec_mat_mul(h, self.out_w)

            next_id = max(range(len(logits)), key=lambda i: logits[i])
            next_ch = self.itos[next_id]

            if next_ch == self.end_token:
                break

            result.append(next_ch)
            current_id = next_id

        return "".join(result)

    def convert(self, text: str, max_len: int = 30) -> str:
        return self.decode(self.encode(text), max_len=max_len)


if __name__ == "__main__":
    vocab = "^$ abcdefghijklmnopqrstuvwxyzäöüß"
    model = SimpleSeq2Seq(vocab=vocab, hidden_size=24, seed=7)

    beispiele = ["hallo welt", "ich mag seq seq", "wie funktioniert das"]

    print("=== Einfacher Seq2Seq-Converter (Demo) ===")
    for text in beispiele:
        cleaned = "".join(ch for ch in text.lower() if ch in model.stoi)
        out = model.convert(cleaned, max_len=20)
        print(f"Input : {cleaned}")
        print(f"Output: {out}\n")
