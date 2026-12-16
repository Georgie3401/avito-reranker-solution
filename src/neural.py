"""Frozen multilingual relevance, scored once per distinct query/title pair."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, DynamicCache

from src.checkpoint import WORK, check_space, save_frame
from src.download import MODELS, model_files
from src.paths import BASIC


PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the '
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    '<|im_end|>\n<|im_start|>user\n<Instruct>: Given a buyer’s search query, retrieve '
    'marketplace listings whose titles match the product and specifications the buyer wants.'
    '\n<Query>:'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
BLOCK = 8192


def model_directory(name):
    """Validate a frozen encoder only when it is needed for scoring."""
    directory = BASIC/name
    meta = directory/"revision.json"
    hint = f"Run python -m src.download {name}"
    if not meta.is_file():
        raise FileNotFoundError(f"Missing {meta}. {hint}")
    info = json.loads(meta.read_text())
    revision = info.get("sha")
    if revision != MODELS[name][1]:
        raise ValueError(f"Unexpected revision for {name}: {revision}")
    sizes = {f["rfilename"]: f["size"] for f in info.get("siblings", [])}
    for filename in model_files(name):
        path = directory/filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. {hint}")
        if not sizes.get(filename) or path.stat().st_size != sizes[filename]:
            raise ValueError(f"Incomplete model file: {path}")
    return directory


class BatchedScorer:
    def score(self, texts, batch):
        encoded = self.encode(texts)
        order = np.argsort(list(map(len, encoded)), kind="stable")
        result = np.empty(len(order), dtype=np.float32)
        for start in range(0, len(order), batch):
            check_space()
            idx = order[start:start+batch]
            result[idx] = self.safe_forward([encoded[i] for i in idx])
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite neural output")
        return result

    def safe_forward(self, sequences):
        try:
            return self.forward(sequences)
        except torch.cuda.OutOfMemoryError:
            if len(sequences) == 1:
                raise
        torch.cuda.empty_cache()
        mid = len(sequences)//2
        return np.concatenate([self.safe_forward(s) for s in (sequences[:mid], sequences[mid:])])


class Qwen(BatchedScorer):
    @torch.no_grad()
    def __init__(self, name="qwen", quantized=False, prefix=PREFIX, max_length=128):
        source = model_directory(name)
        kwargs = {}
        if quantized:
            from transformers import BitsAndBytesConfig
            kwargs["device_map"] = {"": 0}
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
        indices = self.tok.convert_tokens_to_ids(["no", "yes"])
        if None in indices or indices[0] == indices[1]:
            raise ValueError("Expected distinct yes/no tokens")
        kwargs.update(local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
        if name == "qwen8":
            # The 8B output weights are untied. Keep only the two required rows
            # instead of allocating a second full vocabulary matrix on the GPU.
            from safetensors import safe_open
            from transformers import AutoModel
            if not quantized:
                raise ValueError("8B requires quantization on this device")
            index = json.loads((source/"model.safetensors.index.json").read_text())
            shard = source/index["weight_map"]["lm_head.weight"]
            with safe_open(shard, framework="pt", device="cpu") as f:
                head = f.get_slice("lm_head.weight")
                self.head = torch.cat([head[i:i+1] for i in indices]).float().cuda()
            self.body, info = AutoModel.from_pretrained(source, output_loading_info=True, **kwargs)
            if info.get("missing_keys") or info.get("mismatched_keys"):
                raise ValueError("Incomplete 8B transformer weights")
            self.body.eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(source, **kwargs).eval()
            if not quantized:
                model.cuda()
            self.body = model.model
            self.head = model.lm_head.weight[indices].float()
        if not all(p.is_cuda for p in self.body.parameters()):
            raise RuntimeError("Transformer is not fully on the NVIDIA device")
        if quantized:
            from bitsandbytes.nn import Linear4bit
            layers = [m for m in self.body.modules() if isinstance(m, Linear4bit)]
            if not layers or any(m.weight.quant_state.quant_type != "nf4" for m in layers):
                raise RuntimeError("Expected NF4 transformer layers")
            print(name, len(layers), "NF4 layers, CUDA allocated GiB",
                  round(torch.cuda.memory_allocated()/2**30, 2))
        self.prefix = self.tok.encode(prefix, add_special_tokens=False)
        self.suffix = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.budget = max_length-len(self.prefix)-len(self.suffix)
        if self.budget <= 0:
            raise ValueError("No space for the document")
        self.refresh_cache()

    @torch.no_grad()
    def refresh_cache(self):
        prefix = torch.tensor([self.prefix], device="cuda")
        past = self.body(prefix, use_cache=True).past_key_values
        self.kv = [(layer.keys, layer.values) for layer in past.layers]

    def encode(self, texts):
        messages = [f" {q}\n<Document>: {t}" for q, t in texts]
        encoded = self.tok(messages, add_special_tokens=False, return_attention_mask=False,
                           truncation=True, max_length=self.budget)
        return [ids+self.suffix for ids in encoded.input_ids]

    @torch.inference_mode()
    def forward(self, sequences, cached=True):
        return self.logit_difference(sequences, cached).cpu().numpy()

    def logit_difference(self, sequences, cached=False):
        if cached and torch.is_grad_enabled():
            raise RuntimeError("Training must recompute the full prefix")
        cache = None
        n = len(sequences)
        if cached:
            cache = DynamicCache([(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1))
                                  for k, v in self.kv])
        else:
            sequences = [self.prefix+seq for seq in sequences]
        # In a causal model trailing padding cannot affect the last real token.
        width = max(map(len, sequences))
        ids = torch.tensor([s+[0]*(width-len(s)) for s in sequences], device="cuda")
        positions = torch.tensor([len(s)-1 for s in sequences], device="cuda")
        hidden = self.body(ids, past_key_values=cache, use_cache=cached).last_hidden_state
        last = hidden[torch.arange(n, device="cuda"), positions]
        logits = last.float() @ self.head.T
        return logits[:, 1]-logits[:, 0]


class BGE(BatchedScorer):
    def __init__(self):
        source = model_directory("bge")
        self.tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval().cuda()

    def encode(self, texts):
        queries, titles = zip(*texts)
        return self.tok(list(queries), list(titles), max_length=128, truncation=True,
                        return_attention_mask=False).input_ids

    @torch.inference_mode()
    def forward(self, sequences):
        padded = self.tok.pad({"input_ids": sequences}, return_tensors="pt", padding=True)
        logits = self.model(**padded.to("cuda")).logits
        return logits[:, 0].float().cpu().numpy()


def main(batch, benchmark, split, name):
    check_space()
    model = Qwen() if name == "qwen" else BGE()
    pairs = pd.read_parquet(WORK/"pairs.parquet")
    if benchmark:
        sample = pairs.sample(5000, random_state=42)
        tests = [("велосипед детский", "Детский велосипед 16 дюймов"),
                 ("велосипед детский", "Телевизор 50 дюймов"),
                 ("айфон 13", "Apple iPhone 13 128GB"), ("айфон 13", "Чехол iPhone 13")]
        enc = model.encode(tests)
        print("Sanity checks:", model.forward(enc))
        if name == "qwen":
            print("Full prefix:", model.forward(enc, cached=False))
        start = time.perf_counter()
        scores = model.score(zip(sample["query"], sample.title), batch)
        speed = len(scores)/(time.perf_counter()-start)
        print(f"{speed:.1f} pairs/s, {len(pairs)/speed/3600:.2f} h total, "
              f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB peak")
        print("Quantiles", np.quantile(scores, [0, .1, .5, .9, 1]))
        return
    boundary = pd.read_parquet(WORK/"train_map.parquet", columns=["pair"]).pair.max()+1
    lo, hi = (0, boundary) if split == "train" else (boundary, len(pairs))
    for start in range(lo, hi, BLOCK):
        path = WORK/f"{name}_scores"/f"{start:07}.parquet"
        if path.exists():
            continue
        part = pairs.iloc[start:min(hi, start+BLOCK)]
        begin = time.perf_counter()
        scores = model.score(zip(part["query"], part.title), batch)
        save_frame(part[["pair"]].assign(**{name: scores}), path)
        print(split, start+len(part), hi, f"{len(part)/(time.perf_counter()-begin):.0f} pairs/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--model", choices=["qwen", "bge"], default="qwen")
    args = parser.parse_args()
    main(args.batch, args.benchmark, args.split, args.model)
