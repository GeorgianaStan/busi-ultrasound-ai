"""Pipeline-ul ML complet, rulabil cu o singură comandă.

    python -m busi.pipeline all        # date -> EDA -> antrenare -> evaluare
    python -m busi.pipeline data|eda|train|evaluate

Fiecare pas salvează rezultatele pe disc (data/, artifacts/, reports/), deci pașii
pot fi rulați și separat, iar API-ul folosește direct artifacts/.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from . import eda  # noqa: E402
from . import evaluate as ev  # noqa: E402
from .config import CLASSES, CLASSES_RO, MODEL_NAMES, Config  # noqa: E402
from .data import (  # noqa: E402
    class_weights,
    get_transforms,
    load_rgb,
    load_union_mask,
    make_loaders,
    prepare_index,
)
from .gradcam import GradCAM, overlay, peak_in_mask  # noqa: E402
from .models import build_model, count_params, gradcam_layer, slug  # noqa: E402
from .train import get_device, predict_loader, train_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("busi").info


def _clean(obj):
    """NaN/Infinity nu sunt JSON valid (browserul le refuză) -> null."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _dump(obj, path):
    path.write_text(json.dumps(_clean(obj), indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- pași
def step_data(cfg: Config) -> pd.DataFrame:
    df, report = prepare_index(cfg)
    log(f"Date pregătite: {len(df)} imagini | curățare: {report}")
    log("Split: " + str(df.groupby(["split", "label"]).size().unstack().to_dict("index")))
    return df


def step_eda(cfg: Config) -> dict:
    df, report = prepare_index(cfg)
    stats = eda.run_eda(df, report, cfg.figures_dir, log=log)
    _dump(stats, cfg.reports_dir / "eda_summary.json")
    log(f"EDA gata: {stats}")
    return stats


def step_train(cfg: Config, models: list[str]) -> None:
    df, _ = prepare_index(cfg)
    loaders = make_loaders(df, cfg)
    weights = class_weights(df)
    log(f"Dispozitiv: {get_device()} | ponderi clase: {weights.numpy().round(2).tolist()}")
    (cfg.artifacts_dir / "models").mkdir(parents=True, exist_ok=True)
    hist_path, info_path = cfg.reports_dir / "histories.json", cfg.reports_dir / "train_info.json"
    histories = json.loads(hist_path.read_text()) if hist_path.exists() else {}
    infos = json.loads(info_path.read_text()) if info_path.exists() else {}
    for name in models:
        model, history, info = train_model(name, loaders, weights, cfg, log=log)
        info["params"] = count_params(model)
        info["file"] = f"models/{slug(name)}.pth"
        torch.save(model.state_dict(), cfg.artifacts_dir / info["file"])
        histories[name], infos[name] = history, info
        _dump(histories, hist_path)
        _dump(infos, info_path)
        log(f"[{name}] salvat. Cea mai bună epocă {info['best_epoch']} "
            f"F1 val={info['best_val_f1']:.3f} în {info['train_time_s']}s")
    ev.plot_history(histories, infos, cfg.figures_dir / "11_curbe_antrenare.png")


def step_evaluate(cfg: Config) -> pd.DataFrame:
    df, _ = prepare_index(cfg)
    loaders = make_loaders(df, cfg)
    infos = json.loads((cfg.reports_dir / "train_info.json").read_text())
    device = get_device()

    models, val_probs, test_probs = {}, {}, {}
    y_val = y_test = None
    for name, info in infos.items():
        model = build_model(name, pretrained=False)
        model.load_state_dict(torch.load(cfg.artifacts_dir / info["file"], map_location="cpu"))
        model.to(device).eval()
        _, y_val, val_probs[name] = predict_loader(model, loaders["val"], device)
        _, y_test, test_probs[name] = predict_loader(model, loaders["test"], device)
        models[name] = model.cpu()

    # Ensemble: media probabilităților celor mai bune 2 modele (după F1 pe VALIDARE)
    ranked = sorted(infos, key=lambda n: ev.compute_metrics(y_val, val_probs[n])["f1_macro"],
                    reverse=True)
    members_of = {n: [n] for n in infos}
    if len(ranked) >= 2:
        ens = f"Ensemble ({ranked[0]} + {ranked[1]})"
        members_of[ens] = ranked[:2]
        val_probs[ens] = np.mean([val_probs[n] for n in ranked[:2]], 0)
        test_probs[ens] = np.mean([test_probs[n] for n in ranked[:2]], 0)

    rows, metrics = [], {}
    for name in val_probs:
        m_val = ev.compute_metrics(y_val, val_probs[name])
        m_test = ev.compute_metrics(y_test, test_probs[name])
        metrics[name] = {"val": m_val, "test": m_test}
        params = sum(infos[n]["params"] for n in members_of[name])
        ttime = sum(infos[n]["train_time_s"] for n in members_of[name])
        rows.append({"model": name, "val_f1_macro": m_val["f1_macro"],
                     **{k: v for k, v in m_test.items() if k != "per_class"},
                     "params_mil": round(params / 1e6, 2), "train_time_s": ttime})
    table = pd.DataFrame(rows).sort_values("val_f1_macro", ascending=False)

    # Modelul final se alege după VALIDARE (testul rămâne o evaluare 'nevăzută' și corectă)
    final = table.iloc[0]["model"]
    table["final"] = table["model"] == final
    table.to_csv(cfg.reports_dir / "comparatie_modele.csv", index=False)
    _dump(metrics, cfg.reports_dir / "metrics.json")
    log("\n" + table.round(3).to_string(index=False))
    log(f"MODEL FINAL: {final}")

    fig = cfg.figures_dir
    ev.plot_confusion_matrices(test_probs, y_test, fig / "12_confusion_toate_modelele.png")
    ev.plot_single_confusion(y_test, test_probs[final], f"Confusion matrix - {final}",
                             fig / "13_confusion_model_final.png")
    ev.plot_roc(y_test, test_probs[final], f"Curbe ROC - {final}", fig / "14_roc_model_final.png")
    ev.plot_comparison(table, fig / "15_comparatie_modele.png")

    test_df = df[df["split"] == "test"].reset_index(drop=True)
    pred = test_df[["filename", "label"]].copy()
    pred["predictie"] = [CLASSES[i] for i in test_probs[final].argmax(1)]
    for i, c in enumerate(CLASSES):
        pred[f"p_{c}"] = test_probs[final][:, i].round(4)
    pred.to_csv(cfg.reports_dir / "predictii_test.csv", index=False)

    error_analysis(test_df, test_probs[final], fig / "16_analiza_erori.png")
    explain_name = members_of[final][0]
    pointing = gradcam_figure(test_df, models[explain_name], explain_name, cfg,
                              fig / "17_gradcam.png")

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classes": CLASSES,
        "classes_ro": CLASSES_RO,
        "img_size": cfg.img_size,
        "final_model": {"name": final, "members": members_of[final]},
        "models": {n: {"file": infos[n]["file"], "params": infos[n]["params"]} for n in infos},
        "test_metrics": {k: v for k, v in metrics[final]["test"].items()},
        "gradcam_pointing_game": pointing,
        "n_test": int(len(y_test)),
    }
    _dump(metadata, cfg.artifacts_dir / "metadata.json")
    return table


# --------------------------------------------------------------------------- analize
def error_analysis(test_df, probs, path, n=8):
    """Arată imaginile pe care modelul final le-a greșit, cu probabilitatea dată."""
    pred = probs.argmax(1)
    wrong = np.where(pred != test_df["label_id"].to_numpy())[0]
    # cele mai 'sigure' greșeli întâi: sunt cele mai instructive
    wrong = wrong[np.argsort(-probs[wrong].max(1))][:n]
    cols = 4
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong, strict=False):
        row = test_df.iloc[i]
        ax.imshow(load_rgb(row["path"]))
        ax.set_title(f"Real: {CLASSES_RO[row['label']]}\nPrezis: {CLASSES_RO[CLASSES[pred[i]]]}"
                     f" ({probs[i].max():.0%})", fontsize=9, color="#c0392b")
    if len(wrong) == 0:
        axes[0, 0].text(0.5, 0.5, "Nicio eroare pe setul de test", ha="center")
    fig.suptitle(f"Analiza erorilor: {len(np.where(pred != test_df['label_id'])[0])} "
                 f"greșeli din {len(test_df)} imagini de test")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def gradcam_figure(test_df, model, name, cfg, path, n=5) -> dict:
    """Grad-CAM pe imagini de test cu tumoră + 'pointing game' pe tot setul de test."""
    tf = get_transforms(cfg.img_size, train=False)
    cam_tool = GradCAM(model, gradcam_layer(model, name))
    tumors = test_df[(test_df["label"] != "normal") & (test_df["n_masks"] > 0)]
    hits = []
    shown = []
    for _, row in tumors.iterrows():
        img = load_rgb(row["path"])
        cam, idx = cam_tool(tf(img).unsqueeze(0))
        mask = load_union_mask(str(row["mask_paths"]).split("|"), (cfg.img_size, cfg.img_size))
        hits.append(peak_in_mask(cam, mask))
        if len(shown) < n:
            shown.append((img, cam, mask, row["label"], CLASSES[idx]))
    cam_tool.remove()

    fig, axes = plt.subplots(2, max(len(shown), 1), figsize=(3.2 * max(len(shown), 1), 6.6),
                             squeeze=False)
    for c, (img, cam, mask, true, pred) in enumerate(shown):
        small = img.resize((cfg.img_size, cfg.img_size))
        axes[0, c].imshow(small)
        axes[0, c].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
        axes[0, c].set_title(f"Real: {CLASSES_RO[true]}", fontsize=9)
        axes[1, c].imshow(overlay(small, cam))
        axes[1, c].contour(mask, levels=[0.5], colors="white", linewidths=1)
        axes[1, c].set_title(f"Prezis: {CLASSES_RO[pred]}", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    rate = float(np.mean(hits)) if hits else float("nan")
    fig.suptitle(f"Grad-CAM ({name}): sus = conturul medicului, jos = unde 'se uită' modelul | "
                 f"vârful hărții e în tumoră în {rate:.0%} din cazuri")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"model": name, "hit_rate": rate, "n_images": len(hits)}


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(description="Pipeline ML - clasificare ecografii mamare")
    parser.add_argument("step", choices=["data", "eda", "train", "evaluate", "all"])
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    args = parser.parse_args(argv)
    cfg = Config()
    cfg.make_dirs()
    if args.step in ("data", "all"):
        step_data(cfg)
    if args.step in ("eda", "all"):
        step_eda(cfg)
    if args.step in ("train", "all"):
        step_train(cfg, args.models)
    if args.step in ("evaluate", "all"):
        step_evaluate(cfg)


if __name__ == "__main__":
    main()
