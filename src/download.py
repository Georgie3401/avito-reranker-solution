"""Explicit, resumable downloads of the approved model files only."""
import argparse
import hashlib
import json
import urllib.request
from urllib.parse import urlparse

from src.checkpoint import WORK, check_space
from src.paths import BASIC


MODELS = {
    "qwen8": ("Qwen/Qwen3-Reranker-8B", "77d193c791ed757ca307ee72715aa132723da912"),
    "qwen4": ("Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5"),
    "qwen": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
    "bge": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
}
FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
         "sentencepiece.bpe.model", "model.safetensors")


class StorageOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or not (parsed.hostname == "huggingface.co" or
                parsed.hostname.endswith((".hf.co", ".huggingface.co"))):
            raise ValueError(f"Unapproved redirect: {parsed.hostname}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(name):
    opener = urllib.request.build_opener(StorageOnly())
    model, revision = MODELS[name]
    directory = BASIC/name
    directory.mkdir(parents=True, exist_ok=True)
    meta = directory/"revision.json"
    if not meta.exists():
        url = f"https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true"
        if name in ("qwen4", "qwen8"):
            url = f"https://huggingface.co/api/models/{model}?blobs=true"
        with opener.open(url, timeout=60) as r:
            data = json.load(r)
        tmp = meta.with_suffix(".partial")
        tmp.write_text(json.dumps(data))
        tmp.replace(meta)
    data = json.loads(meta.read_text())
    if data["sha"] != revision:
        raise ValueError(f"Unexpected revision for {model}")
    remote = {s["rfilename"]: s for s in data["siblings"]}
    files = FILES
    if name in ("qwen4", "qwen8"):
        count = 5 if name == "qwen8" else 2
        extra = ("model.safetensors.index.json", *(
            f"model-{i:05}-of-{count:05}.safetensors" for i in range(1, count+1)))
        if not set(extra).issubset(remote):
            raise ValueError("Missing Qwen model shards")
        files += extra
    elif "model.safetensors" not in remote:
        raise ValueError("No safetensors file available")
    required = 0
    for file in files:
        if file in remote and not (directory/file).exists():
            partial = directory/(file+".part")
            required += max(0, remote[file]["size"]-(partial.stat().st_size if partial.exists() else 0))
    print("Remaining download GiB", round(required/2**30, 3))
    check_space(required)
    for file in files:
        if file not in remote:
            continue
        info = remote[file]
        size = info["size"]
        path = directory/file
        tmp = directory/(file+".part")
        if path.exists():
            tmp = path
        offset = tmp.stat().st_size if tmp.exists() else 0
        if tmp == path and offset != size:
            raise ValueError(f"Incorrect size for {file}")
        check_space(size-offset)
        print(file, size, "bytes, starting at", offset)
        if offset < size:
            url = f"https://huggingface.co/{model}/resolve/{data['sha']}/{file}"
            req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with opener.open(req, timeout=120) as r:
                if offset and r.status != 206:
                    offset = 0
                with tmp.open("ab" if offset else "wb") as out:
                    while chunk := r.read(4*1024**2):
                        check_space(len(chunk))
                        out.write(chunk)
        if tmp.stat().st_size != size:
            raise ValueError(f"Incomplete {file}; rerun for resume")
        if "lfs" in info:
            with tmp.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            valid = digest == info["lfs"]["sha256"]
        else:
            digest = hashlib.sha1(f"blob {size}\0".encode()+tmp.read_bytes()).hexdigest()
            valid = digest == info["blobId"]
        if not valid:
            raise ValueError(f"Checksum mismatch: {file}")
        if tmp != path:
            tmp.replace(path)
        print("Verified", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    download(parser.parse_args().model)
