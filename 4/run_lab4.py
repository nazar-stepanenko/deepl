from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from lab4_common import (CLASSES, ImageReader, calibration_rows, check_calibration, conv_ranges,
                         count_nodes, cpu_info, export_onnx, labels_of, load_images, load_model,
                         load_split, macro_f1, make_session, ort_logits, paired_comparison,
                         quality_row, torch_logits)

ROUNDS, WARMUP, N_TIMED = 3, 20, 100


def to_py(o):

    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}

    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]

    if isinstance(o, np.generic):
        return o.item()

    if isinstance(o, np.ndarray):
        return o.tolist()

    return o


def quantize(prep: Path, out: Path, images: np.ndarray, per_channel: bool) -> float:

    t0 = time.perf_counter()
    quantize_static(str(prep), str(out), ImageReader(images),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=per_channel, calibrate_method=CalibrationMethod.MinMax)

    return time.perf_counter() - t0


def latency(sessions: dict, x: np.ndarray) -> dict:

    rounds = {name: [] for name in sessions}

    for _ in range(ROUNDS):

        for name in ("fp32", "int8"):

            sess = sessions[name]
            feed = {"input": x}

            for _ in range(WARMUP):
                sess.run(None, feed)

            ts = []

            for _ in range(N_TIMED):

                t0 = time.perf_counter()
                sess.run(None, feed)
                t1 = time.perf_counter()
                ts.append((t1 - t0) * 1000.0)

            rounds[name].append(ts)
    out = {}

    for name, rs in rounds.items():

        allv = np.array([v for r in rs for v in r])
        out[name] = {"all_ms": allv.tolist(), "rounds_ms": rs,
                     "p50_ms": float(np.percentile(allv, 50)), "p95_ms": float(np.percentile(allv, 95)),
                     "p50_by_round_ms": [float(np.percentile(r, 50)) for r in rs]}
    a, b = out["fp32"]["p50_by_round_ms"], out["int8"]["p50_by_round_ms"]
    out["intervals_disjoint"] = bool(max(b) < min(a) or max(a) < min(b))   # відрізки [min, max] p50 за раундами
    out["speedup_p50"] = out["fp32"]["p50_ms"] / out["int8"]["p50_ms"]
    out["speedup_p95"] = out["fp32"]["p95_ms"] / out["int8"]["p95_ms"]

    return out


def main() -> None:

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="lab3_model.pt")
    ap.add_argument("--split", type=Path, required=True, help="split.csv з ЛР3")
    ap.add_argument("--data", type=Path, required=True, help="Тека, де лежать seg_train і seg_test")
    ap.add_argument("--workdir", type=Path, default=Path("."), help="Куди писати .onnx і lab4_results.json")
    ap.add_argument("--prediction", type=Path, default=Path("prediction.txt"),
                    help="Прогноз до досліду з потензорними вагами (пишеться ДО запуску)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    started = dt.datetime.now(dt.timezone.utc)

    if not args.prediction.exists():
        raise SystemExit(f"Немає {args.prediction}. Спершу запишіть прогноз (пункт 4), потім запускайте.")
    pred_text = args.prediction.read_text(encoding="utf-8")
    pred_mtime = dt.datetime.fromtimestamp(args.prediction.stat().st_mtime, dt.timezone.utc)
    root, model_path, split_path = args.data.resolve(), args.model.resolve(), args.split.resolve()
    args.workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.workdir)
    fp32_p, prep_p = Path("lab4_fp32.onnx"), Path("lab4_fp32_prep.onnx")
    int8_p, int8_pt_p = Path("lab4_int8.onnx"), Path("lab4_int8_per_tensor.onnx")
    res: dict = {"started_at_utc": started.isoformat(),
                 "prediction": {"text": pred_text, "file_mtime_utc": pred_mtime.isoformat(),
                                "written_before_run": bool(pred_mtime < started),
                                "sha256": hashlib.sha256(pred_text.encode("utf-8")).hexdigest()}}

    df = load_split(split_path)
    res["split_check"] = df.attrs["split_check"]
    print("Поділ збігається з контролем:", res["split_check"])
    model, meta = load_model(model_path)
    size = meta["img_size"]
    res["model"] = {**meta, "file": str(args.model), "classes": CLASSES}
    test_df = df[df["part"] == "test"].reset_index(drop=True)
    y = labels_of(test_df)
    print(f"Модель: режим {meta['regime']}, seed {meta['seed']}, img_size {size}. Завантаження test ({len(test_df)}) ...")
    x_test = load_images(test_df, root, size)
    ref = model_path.parent / "results" / "test_summary.json"          # необов'язкова звірка з ЛР3
    lab3_f1 = json.loads(ref.read_text(encoding="utf-8"))["macro_f1_test"] if ref.exists() else None

    calib = calibration_rows(df)
    res["calibration"] = check_calibration(calib)
    print("Калібрувальна вибірка збігається з контролем:", res["calibration"])
    x_calib = load_images(calib, root, size)

    t0 = time.perf_counter()
    export_onnx(model, fp32_p, size)
    t_export = time.perf_counter() - t0
    z_pt = torch_logits(model, x_test)
    sess_fp32 = make_session(fp32_p)
    z_fp = ort_logits(sess_fp32, x_test)
    nodes = count_nodes(fp32_p)
    pred_pt, pred_fp = z_pt.argmax(1), z_fp.argmax(1)
    res["export"] = {
        "export_time_sec": t_export, "file_mb": fp32_p.stat().st_size / 1e6,
        "max_abs_logit_diff": float(np.abs(z_fp - z_pt).max()),
        "class_agreement_pytorch_onnx": float((pred_pt == pred_fp).mean()),
        "macro_f1_pytorch": macro_f1(y, pred_pt), "macro_f1_onnx_fp32": macro_f1(y, pred_fp),
        "macro_f1_lab3": lab3_f1, "nodes": nodes,
    }
    e = res["export"]
    print(f"Експорт: {e['export_time_sec']:.2f} с, max|Δ логіт|={e['max_abs_logit_diff']:.3e}, "
          f"згода класів {e['class_agreement_pytorch_onnx']:.4f}, F1 PyTorch {e['macro_f1_pytorch']:.4f}, "
          f"F1 ONNX {e['macro_f1_onnx_fp32']:.4f}, Conv={nodes['Conv']}, BN={nodes['BatchNormalization']}")
    ok = (e["max_abs_logit_diff"] < 1e-3 and e["class_agreement_pytorch_onnx"] == 1.0
          and e["macro_f1_pytorch"] == e["macro_f1_onnx_fp32"]
          and nodes["Conv"] == 20 and nodes["BatchNormalization"] == 0)
    res["export"]["checks_ok"] = bool(ok)
    if lab3_f1 is not None and abs(lab3_f1 - e["macro_f1_pytorch"]) > 1e-9:
        print(f"УВАГА: macro-F1 PyTorch {e['macro_f1_pytorch']:.4f} не збігається з ЛР3 {lab3_f1:.4f}")
    if not ok:
        raise SystemExit("Перевірка експорту не пройдена: не переходимо до квантизації "
                         "(інше перетворення входу, модель не в eval() або інший порядок класів).")

    t0 = time.perf_counter()
    quant_pre_process(str(fp32_p), str(prep_p), skip_symbolic_shape=True)
    t_pre = time.perf_counter() - t0
    t_q = quantize(prep_p, int8_p, x_calib, per_channel=True)
    res["quantization"] = {"pre_process_time_sec": t_pre, "quantize_static_time_sec": t_q,
                           "int8_file_mb": int8_p.stat().st_size / 1e6}
    print(f"Квантизація: pre_process {t_pre:.2f} с, quantize_static {t_q:.2f} с, INT8 {res['quantization']['int8_file_mb']:.2f} МБ")

    sess_int8 = make_session(int8_p)
    pred_q = ort_logits(sess_int8, x_test).argmax(1)
    res["quality"] = {"fp32": quality_row(y, pred_fp, pred_fp), "int8": quality_row(y, pred_q, pred_fp),
                      "paired_int8_vs_fp32": paired_comparison(y, pred_q, pred_fp)}
    p = res["quality"]["fp32"]["accuracy"]
    res["quality"]["se_single_model"] = float(np.sqrt(p * (1 - p) / len(y)))
    q = res["quality"]
    print("Якість:", json.dumps(to_py({k: q[k] for k in ("fp32", "int8")}), ensure_ascii=False))
    print("Парне порівняння:", json.dumps(to_py(q["paired_int8_vs_fp32"]), ensure_ascii=False),
          f"| SE однієї моделі {q['se_single_model']:.4f}")

    ranges = conv_ranges(fp32_p)
    top3 = sorted(ranges, key=lambda r: -r["r"])[:3]
    r_med = float(np.median([r["r"] for r in ranges]))
    t_q_pt = quantize(prep_p, int8_pt_p, x_calib, per_channel=False)
    sess_pt = make_session(int8_pt_p)
    pred_pt8 = ort_logits(sess_pt, x_test).argmax(1)
    res["per_tensor_experiment"] = {
        "n_conv": len(ranges), "conv_ranges": ranges, "top3_by_r": top3,
        "median_r": r_med, "median_r_bits_cost": float(np.log2(r_med)),
        "quantize_time_sec": t_q_pt, "file_mb": int8_pt_p.stat().st_size / 1e6,
        "quality": quality_row(y, pred_pt8, pred_fp),
        "paired_vs_fp32": paired_comparison(y, pred_pt8, pred_fp),
        "paired_vs_per_channel": paired_comparison(y, pred_pt8, pred_q),
    }
    ex = res["per_tensor_experiment"]
    print("Три згортки з найбільшим r:", [(r["node"], round(r["r"], 2)) for r in top3])
    print(f"Медіана r за {len(ranges)} згортками: {r_med:.2f} ({ex['median_r_bits_cost']:.2f} біта)")
    print("Потензорні ваги:", json.dumps(to_py(ex["quality"]), ensure_ascii=False))
    print("Парне порівняння (потензорні vs FP32):", json.dumps(to_py(ex["paired_vs_fp32"]), ensure_ascii=False))
    print("Прогноз, записаний до запуску:\n" + pred_text)

    x1 = np.ascontiguousarray(x_test[:1], dtype=np.float32)        # перше зображення test, 1x3x160x160
    lat = latency({"fp32": sess_fp32, "int8": sess_int8}, x1)
    lat["file_mb"] = {"fp32": fp32_p.stat().st_size / 1e6, "int8": int8_p.stat().st_size / 1e6}
    lat["size_ratio"] = lat["file_mb"]["fp32"] / lat["file_mb"]["int8"]
    res["latency"] = lat
    for name in ("fp32", "int8"):
        d = lat[name]
        print(f"{name}: p50={d['p50_ms']:.3f} мс, p95={d['p95_ms']:.3f} мс, p50 за раундами={[round(v, 3) for v in d['p50_by_round_ms']]}")
    print(f"Прискорення p50: {lat['speedup_p50']:.2f}; p95: {lat['speedup_p95']:.2f}; "
          f"відрізки p50 не перетинаються (зміна виміряна): {lat['intervals_disjoint']}; "
          f"розмір FP32/INT8: {lat['size_ratio']:.2f}")

    res["environment"] = {
        "cpu": cpu_info(), "os": platform.platform(), "python": platform.python_version(),
        "torch": str(torch.__version__), "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "numpy": np.__version__, "intra_op_num_threads": 1, "inter_op_num_threads": 1,
        "providers": ["CPUExecutionProvider"], "latency_batch_size": 1, "quality_batch_size": 64,
        "note": "Ноутбук підключено до живлення, важкі програми закрито (заповнюється вручну в README)"}
    Path("lab4_results.json").write_text(json.dumps(to_py(res), ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print("\nЗаписано lab4_results.json")


if __name__ == "__main__":
    main()
