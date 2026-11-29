import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from functions import get_function
from optimizer import DEFAULTS, optimize

METHODS = {"hybrid": "ГА + Нелдер–Мид", "ga": "Только ГА", "nm": "Только Нелдер–Мид"}


class CountedF:
    def __init__(self, tf, max_nfe, timeout_s=60.0):
        self.tf = tf
        self.max_nfe = max_nfe
        self.timeout_s = timeout_s
        self.nfe = 0
        self.started = time.perf_counter()

    def __call__(self, x):
        if time.perf_counter() - self.started > self.timeout_s:
            raise RuntimeError("Превышено время 60 секунд")
        if self.nfe >= self.max_nfe:
            raise RuntimeError("Превышен бюджет вычислений")
        self.nfe += 1
        return self.tf(x)


def run_once(tf, seed, nfe, method="hybrid", **params):
    cf = CountedF(tf, nfe)
    row = {"func": tf.name, "method": method, "seed": seed}
    res = {}
    start = time.perf_counter()
    cf.started = start
    try:
        res = optimize(cf, list(tf.bounds), max_nfe=nfe, seed=seed,
                       constraints=list(tf.constraints), method=method, **params)
        elapsed = time.perf_counter() - start
        if elapsed > cf.timeout_s:
            raise RuntimeError("Превышено время 60 секунд")
        x = np.asarray(res["x"], dtype=float)
        if x.shape != (2,) or not np.all(np.isfinite(x)):
            raise RuntimeError("Получены некорректные координаты")
        if np.any(x < tf.lower) or np.any(x > tf.upper):
            raise RuntimeError("Полученная точка находится за границами области")
        if int(res["nfe"]) != cf.nfe:
            raise RuntimeError("Внутренний и внешний счётчики не совпали")
        fx = tf(x) 
        if not np.isfinite(fx):
            raise RuntimeError("Получено нечисловое значение функции")
        error = float(tf.error(fx))
        row.update(x1=float(x[0]), x2=float(x[1]), f=fx, e=error,
                   success=bool(error <= tf.eps and tf.is_feasible(x)),
                   status="ok", nfe=cf.nfe, time_s=elapsed,
                   stage_nfe={key: int(value) for key, value in res.get("stage_nfe", {}).items()},
                   local_calls=int(res.get("local_calls", 0)),
                   local_improvements=int(res.get("local_improvements", 0)))
    except Exception as exc:
        row.update(x1=None, x2=None, f=None, e=None, success=False,
                   status="error", message=f"{type(exc).__name__}: {exc}",
                   nfe=cf.nfe, time_s=time.perf_counter() - start)
    return row, res


def print_run(row):
    if row["status"] != "ok":
        print(f"seed={row['seed']}: ошибка — {row['message']}")
        return
    result = "успех" if row["success"] else "порог успеха не достигнут"
    print(f"seed={row['seed']:<3} x* = ({row['x1']:.10f}, {row['x2']:.10f})  "
          f"f(x*) = {row['f']:.10g}  NFE = {row['nfe']}  "
          f"время = {row['time_s']:.4f} с  {result}")


def collect_runs(tf, runs, nfe, method="hybrid", first_seed=1, verbose=True):
    warmup, _ = run_once(tf, 0, nfe, method)
    if warmup["status"] != "ok":
        raise RuntimeError("Ошибка прогревочного запуска: " + warmup["message"])
    rows = []
    for seed in range(first_seed, first_seed + runs):
        row, _ = run_once(tf, seed, nfe, method)
        rows.append(row)
        if verbose:
            print_run(row)
    return rows


def summarize(rows):
    f = np.array([r["f"] if r["f"] is not None else np.inf for r in rows])
    log_e = np.array([np.log10(max(r["e"], 1e-12))
                      if r["e"] is not None else np.inf for r in rows])

    def finite(value):
        return float(value) if np.isfinite(value) else None

    return {"runs": len(rows), "completed": sum(r["status"] == "ok" for r in rows),
            "best_f": finite(f.min()), "median_f": finite(np.median(f)),
            "worst_f": finite(f.max()),
            "successes": sum(r["success"] for r in rows),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "median_log_error": finite(np.median(log_e)),
            "mean_time_s": float(np.mean([r["time_s"] for r in rows])),
            "median_time_s": float(np.median([r["time_s"] for r in rows])),
            "mean_nfe": float(np.mean([r["nfe"] for r in rows]))}


def environment():
    processor = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                processor = line.split(":", 1)[1].strip()
                break
    return {"utc_time": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "numpy": np.__version__,
            "matplotlib": version("matplotlib"), "os": platform.platform(),
            "processor": processor, "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"]}


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def print_summary(summary):
    def fmt(value):
        return "ошибка" if value is None else f"{value:.8g}"

    print("| Лучшее f | Медиана f | Худшее f | Доля успехов | Среднее время, с | Среднее NFE |")
    print("|---|---|---|---|---|---|")
    print(f"| {fmt(summary['best_f'])} | {fmt(summary['median_f'])} | "
          f"{fmt(summary['worst_f'])} | {summary['success_rate']:.4f} | "
          f"{summary['mean_time_s']:.4f} | {summary['mean_nfe']:.1f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", default="rastrigin")
    parser.add_argument("--method", choices=METHODS, default="hybrid")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--nfe", type=int, default=10_000)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--output", help="сохранить результаты в JSON")
    args = parser.parse_args()
    if args.runs < 1 or args.nfe < 1:
        parser.error("--runs и --nfe должны быть положительными")
    tf = get_function(args.func)
    if args.runs == 1:
        row, _ = run_once(tf, args.seed, args.nfe, args.method)
        rows = [row]
        print_run(row)
        print("JSON:", json.dumps(row, ensure_ascii=False))
    else:
        rows = collect_runs(tf, args.runs, args.nfe, args.method, args.seed)
        print_summary(summarize(rows))
    if args.output:
        save_json(args.output, {"function": args.func, "method": args.method,
                  "max_nfe": args.nfe, "parameters": {**DEFAULTS, "method": args.method},
                  "environment": environment(), "rows": rows, "summary": summarize(rows)})
        print("Результаты сохранены:", args.output)
    if any(r["status"] != "ok" for r in rows):
        raise SystemExit(1)
