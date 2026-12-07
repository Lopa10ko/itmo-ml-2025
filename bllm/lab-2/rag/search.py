from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .corpus import ART, CORPUS, FIX, INDEX, ROOT, chunks, download, read_json, write_json


K = 5
REV = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL = "Xenova/multilingual-e5-small"
ASSETS = {"onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
          "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"}


def weights(fetch=False):
    for remote, checksum in ASSETS.items():
        path = ROOT / "models" / Path(remote).name
        if fetch and not path.is_file():
            download(f"https://huggingface.co/{MODEL}/resolve/{REV}/{remote}", path)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise ValueError(f"Wrong encoder file: {path.name}")


class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ROOT / "models/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.model = ort.InferenceSession(str(ROOT / "models/model_quantized.onnx"), options,
                                          providers=["CPUExecutionProvider"])

    def encode(self, texts, prefix):
        result = []
        for offset in range(0, len(texts), 8):
            batch = self.tokenizer.encode_batch([prefix + t for t in texts[offset:offset+8]])
            ids = np.asarray([x.ids for x in batch], dtype=np.int64)
            mask = np.asarray([x.attention_mask for x in batch], dtype=np.int64)
            states = self.model.run(None, dict(input_ids=ids, attention_mask=mask,
                                                token_type_ids=np.zeros_like(ids)))[0]
            pooled = (states * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
            result.append((pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype("float32"))
        return np.vstack(result)


def ranked(matrix, vector, rows):
    return [rows[i] for i in np.argsort(-(matrix @ vector), kind="stable")[:K]]


def build():
    weights(fetch=True)
    encoder = Encoder()
    questions = read_json(FIX / "pilot.json")
    queries = encoder.encode([q["question"] for q in questions], "query: ")
    INDEX.mkdir(parents=True, exist_ok=True)
    evidence = {}
    for strategy in ("fixed", "structure"):
        rows = chunks(strategy)
        matrix = encoder.encode([r["text"] for r in rows], "passage: ")
        np.save(INDEX / f"{strategy}.npy", matrix, allow_pickle=False)
        write_json(INDEX / f"{strategy}.json", rows)
        trials = []
        for case, query in zip(questions, queries, strict=True):
            top = ranked(matrix, query, rows)
            # A pilot hit must contain the predeclared passage, not just its chapter.
            ranks = [i for i, row in enumerate(top, 1)
                     if case["source"] in row["urls"] and
                     case["needle"].casefold() in " ".join(row["text"].split()).casefold()]
            trials.append(dict(question=case["question"], ids=[r["id"] for r in top],
                               first_relevant=min(ranks, default=None)))
        rr = [1/t["first_relevant"] if t["first_relevant"] else 0 for t in trials]
        evidence[strategy] = dict(chunks=len(rows), trials=trials, hits=sum(x>0 for x in rr),
                                  mrr=sum(rr)/len(rr))
    selected = max(evidence, key=lambda s: (evidence[s]["hits"], evidence[s]["mrr"],
                                            s == "structure"))
    rows = read_json(INDEX / f"{selected}.json")
    tmp = INDEX / "fulltext.next"
    with sqlite3.connect(tmp) as db:
        db.execute("DROP TABLE IF EXISTS passages")
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(id UNINDEXED, body)")
        db.executemany("INSERT INTO passages VALUES (?,?)", [(r["id"],r["text"]) for r in rows])
    os.replace(tmp, INDEX / "fulltext.sqlite")
    write_json(ART / "pilot.json", dict(k=K, encoder=MODEL, revision=REV,
                                        selected=selected, comparison=evidence))
    write_json(INDEX / "selected.json", dict(strategy=selected, k=K, revision=REV))
    print("Selected", selected, [(s,v["hits"],v["mrr"]) for s,v in evidence.items()])


class Search:
    def __init__(self):
        strategy = read_json(INDEX / "selected.json")["strategy"]
        self.rows = read_json(INDEX / f"{strategy}.json")
        self.by_id = {r["id"]: r for r in self.rows}
        self.matrix = np.load(INDEX / f"{strategy}.npy", allow_pickle=False)
        if len(self.rows) != len(self.matrix):
            raise ValueError("Index metadata and vectors disagree")
        self.encoder = Encoder()

    def vector(self, query):
        return ranked(self.matrix, self.encoder.encode([query], "query: ")[0], self.rows)

    def words(self, query):
        terms = re.findall(r"\w+", query, re.UNICODE)[:32]
        if not terms:
            return []
        expression = " OR ".join(f'"{t}"' for t in terms)
        with sqlite3.connect((INDEX / "fulltext.sqlite").as_uri()+"?mode=ro", uri=True) as db:
            hits = db.execute("SELECT id FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?",
                              (expression, K)).fetchall()
        return [self.by_id[i] for i, in hits]

    def mapped(self, path, start, end):
        return [r for r in self.rows if r["path"] == path and r["start"] <= end and start <= r["end"]]


def safe_path(relative):
    target = (CORPUS / relative).resolve()
    if not target.is_relative_to(CORPUS.resolve()) or Path(relative).is_absolute():
        raise ValueError("Path must be relative and inside the corpus.")
    return target
