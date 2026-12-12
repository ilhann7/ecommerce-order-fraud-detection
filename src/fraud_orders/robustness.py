import argparse
from pathlib import Path

import pandas as pd

from fraud_orders.build_dataset import build_dataset
from fraud_orders.config import SimConfig, load_config
from fraud_orders.evaluate import K, PHASES, _md_table, evaluate
from fraud_orders.features import build_features
from fraud_orders.models import load_models

VARIANTS = {"resampled": "kontrol", "camouflaged": "kamuflajlı"}


def robustness(raw_dir: Path, config: SimConfig, models: dict, k: int = K) -> dict[str, dict[str, pd.DataFrame]]:
    return {
        variant: evaluate(build_features(build_dataset(raw_dir, config, test_fraud=variant)), models, k)
        for variant in VARIANTS
    }


def summary_table(results: dict[str, dict[str, pd.DataFrame]], phase: str) -> pd.DataFrame:
    cols = {}
    for variant, label in VARIANTS.items():
        t = results[variant][phase]
        cols[f"P@k/tavan ({label})"] = t.precision_at_k / t.ceiling
        cols[f"PR-AUC ({label})"] = t.pr_auc
    return pd.DataFrame(cols)


def write_robustness_report(results: dict[str, dict[str, pd.DataFrame]], path: Path, k: int = K) -> None:
    parts = [
        "# Sağlamlık testi\n\n"
        "Modeller değiştirilmeden yalnızca test dönemindeki dolandırıcılık siparişleri yeniden üretilir. "
        "**Kontrol**: aynı kurallar ve zamanla artan kamuflaj payı, yeni rastgele çekiliş. "
        "**Kamuflajlı**: test dönemindeki tüm dolandırıcılık (kart testi hariç) normal siparişlere benzeyen "
        "varyantlarla üretilir (fiyat referansın %15–45'i; ele geçirilmiş hesapta gündüz, >100 km, 1.5–3× tutar; "
        "toplu alımda 8–14 adet, %75–90 fiyat; kupon istismarında 10 güne kadar hesap yaşı ve iki cihaz). "
        f"Günlük k = {k}. `P@k/tavan`, ulaşılabilir en yüksek değere göre oran (1.0 = kusursuz)."
    ]
    for phase, title in PHASES.items():
        parts.append(f"## {title}\n\n### Özet\n\n{_md_table(summary_table(results, phase))}")
        t = results["camouflaged"][phase]
        rec = [c for c in t.columns if c.startswith("recall_") and c not in ("recall_camouflaged", "recall_plain")]
        parts.append(f"### Kamuflajlı sette senaryo bazında recall@k\n\n"
                     f"{_md_table(t[rec].rename(columns=lambda c: c[7:]))}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Test dönemi dolandırıcılığı kamuflajlı üretilince modelleri sınar.")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=K)
    args = ap.parse_args(argv)
    results = robustness(args.raw, load_config(args.config), load_models(args.models), args.k)
    write_robustness_report(results, args.out, args.k)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        for phase in PHASES:
            print(f"== {phase} ==\n{summary_table(results, phase)}")
    print(f"Rapor -> {args.out}")


if __name__ == "__main__":
    main()
