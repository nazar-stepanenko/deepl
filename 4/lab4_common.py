from __future__ import annotations

import os
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
BATCH = 64
INPUT_NAME, OUTPUT_NAME = "input", "logits"

EXPECTED_TOTALS = {"train": (1200, 11993084), "test": (1502, 33351444)}
CALIB_EXPECTED = {"n": 200, "sum": 1921470,
                  "per_class": {"buildings": 40, "forest": 35, "glacier": 36,
                                "mountain": 33, "sea": 29, "street": 27}}


def load_split(path: Path) -> pd.DataFrame:

    df = pd.read_csv(path, dtype={"file": str, "label": str, "part": str})
    check = {}

    for part, (n_exp, s_exp) in EXPECTED_TOTALS.items():

        sub = df[df["part"] == part]
        n, s = len(sub), int(sum(int(Path(f).stem) for f in sub["file"]))
        check[part] = {"n": n, "sum": s, "ok": (n, s) == (n_exp, s_exp)}

    if not all(c["ok"] for c in check.values()):

        raise SystemExit(f"Поділ не збігається з контрольними числами: {check}. "
                         "Виправте поділ у ЛР3 до початку ЛР4.")

    df.attrs["split_check"] = check

    return df


def image_path(root: Path, label: str, file: str, part: str) -> Path:

    base = "seg_train" if part == "train" else "seg_test"

    return Path(root) / base / base / label / file


def labels_of(df: pd.DataFrame) -> np.ndarray:

    index = {c: i for i, c in enumerate(CLASSES)}
    return df["label"].map(index).to_numpy(dtype=np.int64)


def preprocess_transform(size: int):

    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def load_images(df: pd.DataFrame, root: Path, size: int) -> np.ndarray:

    tf = preprocess_transform(size)
    out = np.empty((len(df), 3, size, size), dtype=np.float32)

    for i, r in enumerate(df.itertuples()):

        with Image.open(image_path(root, r.label, r.file, r.part)) as im:
            img = im.convert("RGB")

        out[i] = tf(img).numpy()

    return out


def calibration_rows(df: pd.DataFrame) -> pd.DataFrame:

    train = df[df["part"] == "train"].sort_values("file", kind="stable").reset_index(drop=True)
    idx = np.random.default_rng(0).permutation(len(train))[:200]

    return train.iloc[idx].reset_index(drop=True)


def check_calibration(rows: pd.DataFrame) -> dict:

    per_class = {c: int((rows["label"] == c).sum()) for c in CLASSES}
    info = {"n": len(rows), "sum": int(sum(int(Path(f).stem) for f in rows["file"])),
            "per_class": per_class}
    info["ok"] = (info["n"] == CALIB_EXPECTED["n"] and info["sum"] == CALIB_EXPECTED["sum"]
                  and per_class == CALIB_EXPECTED["per_class"])

    if not info["ok"]:

        raise SystemExit(f"Калібрувальна вибірка не збігається з контролем: {info}")

    return info


class ImageReader(CalibrationDataReader):

    def __init__(self, images: np.ndarray):
        self.images = images
        self._it = iter(images)

    def get_next(self):

        a = next(self._it, None)
        return None if a is None else {INPUT_NAME: a[None, ...]}

    def rewind(self):
        self._it = iter(self.images)


def load_model(path: Path) -> tuple[torch.nn.Module, dict]:

    ckpt = torch.load(path, map_location="cpu", weights_only=True)

    if list(ckpt["classes"]) != CLASSES:
        raise SystemExit(f"Порядок класів у моделі {ckpt['classes']} не збігається з ЛР3")

    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])

    return model.eval(), {"regime": ckpt["regime"], "seed": int(ckpt["seed"]),
                          "img_size": int(ckpt["img_size"])}


def export_onnx(model: torch.nn.Module, path: Path, size: int) -> None:

    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(model, dummy, str(path), dynamo=False, opset_version=17,
                      input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                      dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}})


def count_nodes(path: Path) -> dict:

    counts = Counter(n.op_type for n in onnx.load(str(path)).graph.node)

    return {"Conv": counts.get("Conv", 0), "BatchNormalization": counts.get("BatchNormalization", 0),
            "all": dict(counts)}


@torch.no_grad()
def torch_logits(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:

    model.eval()

    return np.concatenate([model(torch.from_numpy(x[i:i + BATCH])).numpy()

                           for i in range(0, len(x), BATCH)])


def make_session(path: Path) -> ort.InferenceSession:

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def ort_logits(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:

    return np.concatenate([sess.run(None, {INPUT_NAME: x[i:i + BATCH]})[0]

                           for i in range(0, len(x), BATCH)])


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:

    return float(f1_score(y, pred, average="macro", labels=list(range(6)), zero_division=0))


def quality_row(y: np.ndarray, pred: np.ndarray, pred_fp32: np.ndarray) -> dict:

    return {"macro_f1": macro_f1(y, pred), "accuracy": float((pred == y).mean()),
            "agreement_with_fp32": float((pred == pred_fp32).mean())}


def paired_comparison(y: np.ndarray, pred_q: np.ndarray, pred_fp32: np.ndarray) -> dict:

    ok_q, ok_f = pred_q == y, pred_fp32 == y
    b, c, n = int(np.sum(ok_q & ~ok_f)), int(np.sum(~ok_q & ok_f)), len(y)
    se = float(np.sqrt(b + c) / n)
    within = abs(b - c) <= 2 * np.sqrt(b + c)
    verdict = "в межах шуму" if within else ("краща за FP32" if b > c else "гірша за FP32")
    changed = pred_q != pred_fp32

    return {"b": b, "c": c, "n": n, "delta_acc": (b - c) / n, "se_paired": se,
            "within_noise": bool(within), "verdict": verdict,
            "flips_total": int(changed.sum()),
            "flips_wrong_to_wrong": int(np.sum(changed & ~ok_q & ~ok_f)),
            "flips_right_to_wrong": c, "flips_wrong_to_right": b}


def conv_ranges(fp32_path: Path) -> list[dict]:

    m = onnx.load(str(fp32_path))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    rows = []

    for node in m.graph.node:

        if node.op_type != "Conv":
            continue

        if node.input[1] not in inits:

            raise SystemExit(f"Ваги {node.input[1]} вузла {node.name} не є initializer")

        w = inits[node.input[1]]                                   # (Cout, Cin, kH, kW)
        alpha = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)      # по одному значенню на вихідний канал
        rows.append({"node": node.name, "weight": node.input[1], "shape": list(w.shape),
                     "alpha_max": float(alpha.max()), "alpha_median": float(np.median(alpha)),
                     "r": float(alpha.max() / np.median(alpha))})

    return rows


def cpu_info() -> dict:
    info = {"processor": platform.processor(), "machine": platform.machine(),
            "logical_cores": os.cpu_count(), "name": None, "flags_of_interest": []}

    try:

        import cpuinfo
        d = cpuinfo.get_cpu_info()
        info["name"] = d.get("brand_raw")
        want = {"avx", "avx2", "fma", "avx512f", "avx512_vnni", "avx512vnni", "avx_vnni", "avxvnni",
                "amx_int8", "neon", "asimd", "sve", "i8mm", "dotprod", "asimddp"}
        info["flags_of_interest"] = sorted(f for f in d.get("flags", []) if f in want)

    except Exception:
        pass

    return info
