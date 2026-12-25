"""可选的本地 Cross-Encoder。仅显式运行下载命令时访问模型仓库。"""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent / "data" / "mmarco-minilm"
REPO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REV = "1427fd652930e4ba29e8149678df786c240d8825"
FILES = {
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    "onnx/model_quint8_avx2.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
}


def download():
    import requests

    ROOT.mkdir(exist_ok=True, parents=True)
    for name, expected in FILES.items():
        dest = ROOT / Path(name).name
        if dest.exists() and sha256(dest.read_bytes()).hexdigest() == expected:
            print("已校验", dest.name)
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
        print("下载", name, flush=True)
        digest = sha256()
        with NamedTemporaryFile(dir=ROOT, delete=False) as out:
            tmp = Path(out.name)
        try:
            with requests.get(url, stream=True, timeout=(12, 60)) as response:
                response.raise_for_status()
                with tmp.open("wb") as file:
                    for chunk in response.iter_content(1024 * 1024):
                        digest.update(chunk)
                        file.write(chunk)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"{name} 校验失败，请重新下载。")
            tmp.replace(dest)
            print("已校验", dest.name)
        finally:
            tmp.unlink(missing_ok=True)


class CrossEncoder:
    """成对输入问题和候选正文，输出与输入顺序一致的相关性分数。"""

    def __init__(self):
        if not all((ROOT / Path(name).name).is_file() for name in FILES):
            raise RuntimeError("缺少本地重排模型，请运行 python reranker.py")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("请运行 python -m pip install -r requirements-rerank.txt") from exc
        self.tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.session = ort.InferenceSession(str(ROOT / "model_quint8_avx2.onnx"),
                                            providers=["CPUExecutionProvider"])

    def __call__(self, query, documents):
        import numpy as np

        scores = []
        for start in range(0, len(documents), 8):
            pairs = [(query, text) for text in documents[start:start + 8]]
            encoded = self.tokenizer.encode_batch(pairs)
            if any(len(item.ids) > 512 for item in encoded):
                raise ValueError("问题与笔记合计超过 512 个 token，请拆分长笔记或先用 RRF。")
            inputs = {
                "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": np.array([item.attention_mask for item in encoded], dtype=np.int64),
            }
            logits = self.session.run(["logits"], inputs)[0]
            scores.extend(logits[:, 0].tolist())
        return scores


if __name__ == "__main__":
    download()
