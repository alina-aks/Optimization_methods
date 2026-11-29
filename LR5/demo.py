import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from functions import get_function
from optimizer import DEFAULTS
from run import METHODS, collect_runs, environment, print_run, run_once, save_json, summarize


def grid(tf, n=241):
    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)
    X1, X2 = np.meshgrid(x1, x2)
    points = np.column_stack((X1.ravel(), X2.ravel()))
    Z = np.array([tf(p) for p in points]).reshape(X1.shape)
    return X1, X2, Z


def plot_surface(tf, X1, X2, Z, folder):
    fig = plt.figure(figsize=(9, 6.5), layout="constrained")
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.plot_surface(X1, X2, Z, cmap="viridis", rcount=121, ccount=121,
                    linewidth=0, antialiased=True, alpha=0.95, zorder=2)
    for point in tf.x_star:
        ax.scatter(*point, tf(point), c="#d62728", marker="*", s=120,
                   edgecolors="white", linewidths=0.9, depthshade=False, zorder=10)
    ax.set_title(f"Функция {tf.title}\nобласть поиска и известный глобальный минимум", pad=14)
    ax.set_xlabel("x₁", labelpad=8)
    ax.set_ylabel("x₂", labelpad=8)
    ax.set_zlabel("")
    ax.text2D(0.01, 0.95, "Вертикальная ось: f(x₁, x₂)", transform=ax.transAxes,
              fontsize=10, color="#333333")
    ax.view_init(elev=32, azim=-130)
    fig.savefig(folder / "surface.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_contour(tf, res, X1, X2, Z, folder):
    snapshots = res["snapshots"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    levels = np.linspace(Z.min(), Z.max(), 25)
    for ax, (nfe, name, points) in zip(axes.flat, snapshots):
        contour = ax.contourf(X1, X2, Z, levels=levels, cmap="viridis", alpha=0.95)
        ax.contour(X1, X2, Z, levels=levels[::3], colors="white", linewidths=0.25, alpha=0.3)
        points = np.asarray(points)
        ax.scatter(points[:, 0], points[:, 1], s=24, facecolors="#ffda5b",
                   edgecolors="#202020", linewidths=0.65, zorder=4)
        track = np.array([x for evaluation, x in res["trajectory"] if evaluation <= nfe])
        if len(track):
            ax.plot(track[:, 0], track[:, 1], "-o", color="#ff6b53", lw=1.4,
                    markersize=3, zorder=5)
            ax.plot(*track[-1], "x", color="#ff1d1d", ms=9, mew=2.1, zorder=7)
        for point in tf.x_star:
            ax.plot(*point, "*", color="white", ms=14, mec="black", mew=0.7, zorder=6)
        ax.set_title(f"{name}\nNFE = {nfe}", fontsize=11, pad=9)
        ax.set_xlabel("x₁")
        ax.set_ylabel("x₂")
        ax.set_aspect("equal")
        ax.set_xlim(tf.bounds[0])
        ax.set_ylim(tf.bounds[1])
    for ax in axes.flat[len(snapshots):]:
        ax.set_visible(False)
    fig.colorbar(contour, ax=list(axes.flat), label="Значение функции f", shrink=0.8, pad=0.02)
    handles = [Line2D([], [], marker="o", ls="", color="#ffda5b", mec="#202020", label="Популяция"),
               Line2D([], [], marker="o", color="#ff6b53", ms=3, label="Траектория лучшей точки"),
               Line2D([], [], marker="x", ls="", color="red", label="Лучшая точка к этому моменту"),
               Line2D([], [], marker="*", ls="", color="white", mec="black", ms=12, label="Известный минимум")]
    fig.suptitle(f"Функция {tf.title}: поиск гибридом, seed = 1", fontsize=15)
    fig.legend(handles=handles, loc="outside lower center", ncol=2, fontsize=10, frameon=False)
    fig.savefig(folder / "contour.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(tf, res, folder):
    history = np.asarray(res["history"], dtype=float)
    error = np.maximum((history - tf.f_star) / max(1, abs(tf.f_star)), 1e-12)
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    switches = res["switches"]
    for index, (nfe, name) in enumerate(switches):
        if nfe > 0:
            ax.axvline(nfe, color="#555555", linestyle="--", lw=0.65, alpha=0.45)
        if name in ("Нелдер–Мид", "NM"):
            end = switches[index + 1][0] if index + 1 < len(switches) else res["nfe"]
            ax.axvspan(nfe, end, color="#ffcf88", alpha=0.45, linewidth=0)
    ax.semilogy(np.arange(1, len(error) + 1), error, lw=1.8, color="#176b9b", label="Ошибка лучшего решения")
    ax.axhline(tf.eps, color="#b83333", linestyle=":", lw=1.6, label="Порог успеха 10⁻⁴")
    ax.axvspan(0, 0, color="#ffcf88", alpha=0.65, label="Работа Нелдера–Мида")
    ax.plot([], [], color="#555555", ls="--", lw=0.8, label="Переключение метода")
    ax.set_xlabel("Число вычислений функции, NFE")
    ax.set_ylabel("Нормированная ошибка, логарифмическая шкала")
    ax.set_title("Сходимость гибрида, seed = 1\nДля отображения ошибки меньше 10⁻¹² заменены на 10⁻¹²")
    ax.grid(alpha=0.2, which="both")
    ax.set_xlim(0, max(1, res["nfe"]))
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig.savefig(folder / "convergence.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_box(tf, data, folder):
    methods = list(METHODS)
    errors = []
    for method in methods:
        rows = data["rows"][method]
        if any(r["status"] != "ok" for r in rows):
            raise RuntimeError("Есть ошибочные запуски; сначала исправьте метод и повторите эксперимент")
        errors.append([np.log10(max(r["e"], 1e-12)) for r in rows])
    fig, ax = plt.subplots(figsize=(9.5, 5.8), layout="constrained")
    box = ax.boxplot(errors, patch_artist=True, widths=0.45,
                     medianprops={"color": "black", "linewidth": 1.8},
                     flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "white"})
    for patch, color in zip(box["boxes"], ["#69bcb7", "#8cb8e8", "#e8b67d"]):
        patch.set_facecolor(color)
    labels = []
    for method in methods:
        summary = data["summary"][method]
        labels.append(f"{METHODS[method]}\nуспех: {summary['successes']}/{summary['runs']}")
    ax.set_xticks([1, 2, 3], labels)
    ax.axhline(np.log10(tf.eps), ls=":", color="#b83333", label="Порог успеха 10⁻⁴")
    ax.set_ylabel("lg нормированной ошибки")
    ax.set_title(f"Сравнение на функции {tf.title}: по {data['runs']} запусков\n"
                 f"Одинаковый предел — {data['max_nfe']} вычислений на запуск")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    fig.savefig(folder / "boxplot.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def compare(tf, runs, nfe):
    data = {"function": tf.name, "runs": runs, "max_nfe": nfe,
            "seeds": list(range(1, runs + 1)), "warmup_seed": 0,
            "parameters": dict(DEFAULTS), "environment": environment(),
            "rows": {}, "summary": {}}
    for method, label in METHODS.items():
        print("\n" + label, flush=True)
        rows = collect_runs(tf, runs, nfe, method)
        data["rows"][method] = rows
        data["summary"][method] = summarize(rows)
    return data


def print_comparison(data):
    print("\n| Метод | Доля успехов | Медиана lg e | Среднее время, с | Среднее NFE |")
    print("|---|---|---|---|---|")
    for method, label in METHODS.items():
        s = data["summary"][method]
        log_error = s["median_log_error"]
        error_text = "ошибка" if log_error is None else f"{log_error:.6g}"
        print(f"| {label} | {s['success_rate']:.4f} | {error_text} | "
              f"{s['mean_time_s']:.4f} | {s['mean_nfe']:.1f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", default="rastrigin")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--nfe", type=int, default=10_000)
    parser.add_argument("--results", help="прочитать готовую серию из JSON")
    args = parser.parse_args()
    if args.runs < 1 or args.nfe < 1:
        parser.error("--runs и --nfe должны быть положительными")
    tf = get_function(args.func)
    folder = Path("img")
    folder.mkdir(exist_ok=True)
    if args.results:
        data = json.loads(Path(args.results).read_text(encoding="utf-8"))
        if (data["function"], data["runs"], data["max_nfe"]) != (args.func, args.runs, args.nfe):
            parser.error("В сохранённых результатах другая функция, число запусков или бюджет")
        if data["parameters"] != dict(DEFAULTS):
            parser.error("Параметры метода отличаются от параметров сохранённого эксперимента")
    else:
        data = compare(tf, args.runs, args.nfe)
        save_json("results/comparison.json", data)
    print_comparison(data)
    out, res = run_once(tf, 1, args.nfe)
    print("\nЗапуск для траектории и сходимости:")
    print_run(out)
    if out["status"] != "ok":
        raise SystemExit(1)
    X1, X2, Z = grid(tf)
    plot_surface(tf, X1, X2, Z, folder)
    plot_contour(tf, res, X1, X2, Z, folder)
    plot_convergence(tf, res, folder)
    plot_box(tf, data, folder)
    save_json("results/demo_run.json", {"row": out, "switches": res["switches"],
              "history": res["history"],
              "trajectory": [(n, np.asarray(x).tolist()) for n, x in res["trajectory"]],
              "snapshots": [(n, name, np.asarray(x).tolist()) for n, name, x in res["snapshots"]]})
    print("\nЧетыре рисунка сохранены в img/. Результаты — в results/.")
