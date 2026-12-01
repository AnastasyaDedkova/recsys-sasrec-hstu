"""Воспроизводимые эксперименты SASRec / HSTU. Запускается из ноутбука и CLI."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import urllib.request
from dataclasses import asdict, dataclass

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from pytorch_lightning import Trainer, seed_everything
from rectools.dataset import Dataset
from rectools.models import SASRecModel, HSTUModel
from rectools.models.nn.item_net import IdEmbeddingsItemNet

ROOT = Path(__file__).resolve().parent
DATASETS = ("beauty", "ml1m", "retailrocket")
MODELS = ("SASRec", "HSTU")
SAS_SHA = "e3738967fddab206d6eeb4fda433e7a7034dd8b1"
HF_SHA = "8fd99d33aec35ddce7cbcf5f94d9e51f644be5ca"
SOURCES = {
    "beauty": ("Beauty.txt", f"https://raw.githubusercontent.com/kang205/SASRec/{SAS_SHA}/data/Beauty.txt"),
    # HTTPS сертификат files.grouplens.org истёк на момент подготовки.
    # Зеркало полного ratings.dat, проверяются SHA-256 и исходная статистика.
    "ml1m": ("ratings.dat", "https://dlsun.github.io/pods/data/ml-1m/ratings.dat"),
    "retailrocket": ("events.csv", f"https://huggingface.co/datasets/DanielKiani/RetailRocket-Recommender-Data/resolve/{HF_SHA}/data/RetailRocket-Recommender-Data/data/events.csv"),
}
EXPECTED_HASHES = {
    "beauty": "3cd3d56cee682f5118f22d0443d5d27116075c719ec83bfdfa3e45df33a95e12",
    "ml1m": "506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f",
    "retailrocket": "3745aa83238b1e6d44d8fda209807899f420084398f94ddf745f3cbcfecbf9e7",
}
PIPELINE_VERSION = "1.0"


@dataclass
class ExperimentConfig:
    mode: str = "quick"
    seed: int = 42
    max_users: int | None = 2000
    epochs: int = 3
    eval_every: int = 1
    patience: int = 5  # число проверок без улучшения
    batch_size: int = 64
    n_factors: int = 50
    n_blocks: int = 2
    n_heads: int = 1
    max_len: int = 50
    lr: float = 0.001
    n_negatives: int = 64
    device: str = "auto"
    protocol: str = "common"

    @classmethod
    def for_mode(cls, mode="quick", seed=42):
        if mode == "quick":
            return cls(seed=seed)
        if mode == "full":
            return cls(mode=mode, seed=seed, max_users=None, epochs=100,
                       eval_every=5, patience=4, n_negatives=128, max_len=200)
        raise ValueError(mode)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_data(name):
    filename, url = SOURCES[name]
    path = ROOT / "data" / "raw" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Скачивание {name}: {url}", flush=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        part.replace(path)
    checksum = sha256(path)
    expected = EXPECTED_HASHES.get(name)
    if expected and checksum != expected:
        raise ValueError(f"Контрольная сумма {path} не совпадает; файл не используется")
    write_json(ROOT / "data" / "raw" / f"{name}_source.json",
               {"url": url, "sha256": checksum, "bytes": path.stat().st_size})
    return path


def load_raw(name):
    path = download_data(name)
    if name == "beauty":
        df = pd.read_csv(path, sep=" ", names=["user_id", "item_id"], dtype="int64")
        # Только порядок, НЕ реальные интервалы времени.
        df["datetime"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(df.groupby("user_id").cumcount(), unit="s")
    elif name == "ml1m":
        df = pd.read_csv(path, sep="::", engine="python", names=["user_id", "item_id", "rating", "timestamp"])
        assert (len(df), df.user_id.nunique(), df.item_id.nunique()) == (1000209, 6040, 3706)
        df["datetime"] = pd.to_datetime(df.timestamp, unit="s")
    else:
        df = pd.read_csv(path, usecols=["timestamp", "visitorid", "event", "itemid"])
        assert len(df) == 2756101
        # Предсказываем следующий новый просмотр товара, НЕ покупку.
        df = df.loc[df.event == "view"].rename(columns={"visitorid": "user_id", "itemid": "item_id"})
        df["datetime"] = pd.to_datetime(df.timestamp, unit="ms")
    df["weight"] = 1.0
    df = df[["user_id", "item_id", "weight", "datetime"]].copy()
    df["event_id"] = np.arange(len(df), dtype="int64")
    return df.sort_values(["user_id", "datetime", "event_id"], kind="stable").reset_index(drop=True)


def k_core(df, k=5):
    """Итеративное k-core после удаления повторов user/item."""
    while True:
        n = len(df)
        uc = df.user_id.value_counts()
        ic = df.item_id.value_counts()
        df = df[df.user_id.isin(uc[uc >= k].index) & df.item_id.isin(ic[ic >= k].index)]
        if len(df) == n:
            return df.reset_index(drop=True)


def prepare_data(name, cfg):
    raw = load_raw(name)
    # Первое взаимодействие с каждым объектом: согласованная задача new-item.
    clean = raw.drop_duplicates(["user_id", "item_id"], keep="first")
    clean = k_core(clean)
    population_users = clean.user_id.nunique()
    if cfg.max_users and population_users > cfg.max_users:
        # Один и тот же набор пользователей для моделей и random seeds обучения.
        chosen = np.random.default_rng(42).choice(np.sort(clean.user_id.unique()), cfg.max_users, replace=False)
        clean = clean[clean.user_id.isin(chosen)].copy()
        # После семплирования не применяем k-core заново: это диагностическая подвыборка.
    clean = clean.sort_values(["user_id", "datetime", "event_id"], kind="stable").reset_index(drop=True)
    reverse_pos = clean.groupby("user_id").cumcount(ascending=False)
    train = clean[reverse_pos >= 2].copy()
    valid = clean[reverse_pos == 1].copy()
    test = clean[reverse_pos == 0].copy()
    assert set(train.event_id).isdisjoint(valid.event_id)
    assert set(train.event_id).isdisjoint(test.event_id)
    assert set(valid.event_id).isdisjoint(test.event_id)
    assert train.groupby("user_id").size().min() >= 3
    assert (train.groupby("user_id").datetime.max() <= valid.set_index("user_id").datetime).all()
    assert (valid.set_index("user_id").datetime <= test.set_index("user_id").datetime).all()
    stats = dict(dataset=name, raw_events=len(raw), population_users=population_users,
                 users=clean.user_id.nunique(), items=clean.item_id.nunique(), interactions=len(clean),
                 train=len(train), validation=len(valid), test=len(test),
                 mean_sequence=len(clean) / clean.user_id.nunique(),
                 density=len(clean) / (clean.user_id.nunique() * clean.item_id.nunique()),
                 train_catalog_test_coverage=float(test.item_id.isin(train.item_id).mean()),
                 has_real_timestamps=name != "beauty", mode=cfg.mode)
    folder = ROOT / "data" / "prepared" / cfg.mode / name
    folder.mkdir(parents=True, exist_ok=True)
    for split, df in [("train", train), ("validation", valid), ("test", test)]:
        df.to_csv(folder / f"{split}.csv", index=False)
    write_json(folder / "stats.json", stats)
    return {"train": train, "validation": valid, "test": test, "stats": stats}


def as_dataset(frame):
    return Dataset.construct(frame[["user_id", "item_id", "weight", "datetime"]])


def trainer_factory(epochs=1, device="auto"):
    return Trainer(max_epochs=epochs, min_epochs=0, accelerator=device,
                   devices=1, logger=False, enable_checkpointing=False,
                   enable_progress_bar=False, enable_model_summary=False,
                   num_sanity_val_steps=0, deterministic=True)


def make_model(name, dataset_name, cfg):
    max_len = cfg.max_len if dataset_name == "ml1m" else min(cfg.max_len, 50)
    params = dict(n_blocks=cfg.n_blocks, n_heads=cfg.n_heads, n_factors=cfg.n_factors,
                  session_max_len=max_len, batch_size=cfg.batch_size, epochs=cfg.epochs,
                  lr=cfg.lr, dropout_rate=0.2 if dataset_name == "ml1m" else 0.5,
                  loss="sampled_softmax", n_negatives=cfg.n_negatives,
                  similarity_module_kwargs={"distance": "cosine"},
                  lightning_module_kwargs={"logits_t": 0.05},
                  item_net_block_types=(IdEmbeddingsItemNet,),
                  get_trainer_func=__import__("recsys_lab").trainer_factory,
                  get_trainer_func_kwargs={"epochs": cfg.epochs, "device": cfg.device},
                  dataloader_num_workers=0, verbose=0,
                  recommend_batch_size=64)
    if cfg.protocol == "sasrec_bce":
        if name != "SASRec":
            raise ValueError("sasrec_bce предназначен для дополнительного запуска SASRec")
        params.update(loss="BCE", n_negatives=1, similarity_module_kwargs={"distance": "dot"},
                      lightning_module_kwargs={"logits_t": 1.0})
    if name == "HSTU":
        return HSTUModel(relative_time_attention=dataset_name != "beauty",
                         relative_pos_attention=True, **params)
    return SASRecModel(**params)


def inference_batches(model, history, users, batch_size=64):
    """Тот же encoder / similarity, что в recommend; выдаёт полный score-вектор.

    Использует data_preparator API RecTools 0.19.0, чтобы одновременно считать
    full-catalog, sampled metrics и softmax по ВСЕМ доступным товарам.
    """
    prep = model.data_preparator
    context = None
    if isinstance(model, HSTUModel) and model.relative_time_attention:
        # Следующий запрос сразу после истории. Истинное время test не передаём.
        context = history.groupby("user_id", as_index=False).datetime.max()
        context = context[context.user_id.isin(users)].copy()
        context["datetime"] += pd.Timedelta(seconds=1)
        context["weight"] = 1.0
    transformed = prep.transform_dataset_u2i(as_dataset(history), np.asarray(users), context=context)
    order = transformed.user_id_map.get_external_sorted_by_internal()
    loader = prep.get_dataloader_recommend(transformed, batch_size)
    device = next(model.torch_model.parameters()).device
    net = model.torch_model
    net.eval()
    known_internal = prep.get_known_items_sorted_internal_ids()
    known_external = prep.get_known_item_ids().astype("int64")
    ids = torch.as_tensor(known_internal, device=device)
    offset = 0
    with torch.inference_mode():
        embeddings = net.item_model.get_all_embeddings()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            sessions = net.encode_sessions(batch, embeddings)[:, -1:, :]
            scores = net.similarity_module(sessions, embeddings).squeeze(1)
            scores = scores.index_select(1, ids).float().cpu().numpy()
            count = len(scores)
            yield order[offset:offset + count], known_external, scores
            offset += count


def rank_of_target(scores, target_index):
    """Ранг с детерминированным tie-break по индексу кандидата."""
    target = scores[target_index]
    return int(1 + (scores > target).sum() + ((scores == target) & (np.arange(len(scores)) < target_index)).sum())


def rank_metrics(ranks, prefix="full"):
    ranks = np.asarray(ranks, dtype=float)
    output = {}
    for k in (10, 50):
        output[f"{prefix}_HR@{k}"] = float(np.mean(ranks <= k))
        output[f"{prefix}_NDCG@{k}"] = float(np.mean(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0)))
    output[f"{prefix}_MRR@10"] = float(np.mean(np.where(ranks <= 10, 1 / ranks, 0)))
    return output


def evaluate(model, history, targets, train, sampled=True):
    """Full catalog: история исключена; cold targets дают 0 и входят в знаменатель.

    Sampled diagnostic: 100 уникальных negatives из того же допустимого каталога,
    фиксированы по user_id, одинаковы для моделей. Не точная копия util.py авторов.
    """
    users = targets.user_id.to_numpy()
    truth = targets.set_index("user_id").item_id.to_dict()
    seen = history.groupby("user_id").item_id.agg(set).to_dict()
    rows = []
    coverage = set()
    if model is None:
        catalog = np.sort(train.item_id.unique())
        popular = train.item_id.value_counts().reindex(catalog).to_numpy(dtype=float)
        batches = ((users[i:i + 64], catalog, np.tile(popular, (len(users[i:i + 64]), 1)))
                   for i in range(0, len(users), 64))
    else:
        batches = inference_batches(model, history, users)
    for batch_users, catalog, scores in batches:
        index = {int(item): j for j, item in enumerate(catalog)}
        for user, score in zip(batch_users, scores):
            user = int(user)
            target = int(truth[user])
            for old in seen[user]:
                if old in index:
                    score[index[old]] = -np.inf
            finite = np.flatnonzero(np.isfinite(score))
            if len(finite):
                top = finite[np.argsort(-score[finite], kind="stable")[:10]]
                coverage.update(catalog[top].tolist())
            known = target in index
            rank = rank_of_target(score, index[target]) if known else np.inf
            sample_rank = np.inf
            if sampled and known:
                pool = finite[finite != index[target]]
                rng = np.random.default_rng(np.random.SeedSequence([2026, user]))
                negatives = rng.choice(pool, min(100, len(pool)), replace=False)
                # Target tie-breaking follows catalog order, not privileged index 0.
                candidates = np.sort(np.append(negatives, index[target]))
                sample_rank = rank_of_target(score[candidates], int(np.flatnonzero(candidates == index[target])[0]))
            rows.append(dict(user_id=user, target_item=target, known_target=known,
                             full_rank=rank, sampled_rank=sample_rank))
    per_user = pd.DataFrame(rows).set_index("user_id").reindex(users).reset_index()
    per_user["known_target"] = per_user.known_target.fillna(False).astype(bool)
    per_user[["full_rank", "sampled_rank"]] = per_user[["full_rank", "sampled_rank"]].fillna(np.inf)
    metrics = rank_metrics(per_user.full_rank)
    if sampled:
        metrics.update(rank_metrics(per_user.sampled_rank, "sampled100"))
    metrics.update(n_test_users=len(users), target_coverage=float(per_user.known_target.mean()),
                   catalog_coverage_at10=len(coverage) / len(catalog), n_catalog=len(catalog))
    return metrics, per_user


def environment_info():
    return {"python": os.sys.version, "torch": torch.__version__,
            "rectools": importlib.metadata.version("rectools"), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def run_experiment(name, dataset_name, data, cfg, reuse=True):
    if cfg.mode == "full" and cfg.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Установите CUDA-сборку PyTorch или явно выберите device='cpu'.")
    signature = dict(config=asdict(cfg), model=name, dataset=dataset_name,
                     pipeline=PIPELINE_VERSION, code_sha256=sha256(__file__),
                     data_sha256=sha256(download_data(dataset_name)))
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    folder = ROOT / "runs" / cfg.mode / f"{dataset_name}_{name}_{cfg.protocol}_s{cfg.seed}_{fingerprint}"
    result_file = folder / "metrics.json"
    if reuse and result_file.exists() and (folder / "best.ckpt").exists():
        return json.loads(result_file.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", signature)
    write_json(folder / "environment.json", environment_info())
    seed_everything(cfg.seed, workers=True)
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train, valid, test = (data[s] for s in ("train", "validation", "test"))
    train_ds = as_dataset(train)
    model = make_model(name, dataset_name, cfg)
    best, bad_checks, best_epoch = -1.0, 0, 0
    logs = []
    t0 = time.perf_counter()
    for start_epoch in range(0, cfg.epochs, cfg.eval_every):
        step = min(cfg.eval_every, cfg.epochs - start_epoch)
        model.fit_partial(train_ds, min_epochs=step, max_epochs=step)
        val_metrics, _ = evaluate(model, train, valid, train, sampled=False)
        epoch = start_epoch + step
        score = val_metrics["full_NDCG@10"]
        loss = float(model.fit_trainer.callback_metrics.get("train_loss", float("nan")))
        logs.append(dict(epoch=epoch, train_loss=loss, val_ndcg10=score,
                         val_hr10=val_metrics["full_HR@10"], seconds=time.perf_counter() - t0))
        pd.DataFrame(logs).to_csv(folder / "learning_curve.csv", index=False)
        print(f"{dataset_name:12} {name:6} epoch={epoch:3} loss={loss:.4f} val_NDCG@10={score:.4f}", flush=True)
        if score > best:
            best, best_epoch, bad_checks = score, epoch, 0
            # Прямой checkpoint работает и под Windows; model.save использует временный файл.
            model.fit_trainer.save_checkpoint(folder / "best.ckpt")
        else:
            bad_checks += 1
        if bad_checks >= cfg.patience:
            break
    train_seconds = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    checkpoint = torch.load(folder / "best.ckpt", map_location="cpu", weights_only=False)
    model.lightning_model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    history = pd.concat([train, valid]).sort_values(["user_id", "datetime", "event_id"], kind="stable")
    eval_start = time.perf_counter()
    metrics, per_user = evaluate(model, history, test, train)
    metrics.update(dataset=dataset_name, model=name, mode=cfg.mode, seed=cfg.seed,
                   protocol=cfg.protocol, best_epoch=best_epoch, epochs_completed=epoch,
                   validation_NDCG10=best, train_seconds=train_seconds,
                   test_seconds=time.perf_counter() - eval_start, peak_gpu_GB=peak_gb,
                   n_parameters=sum(p.numel() for p in model.torch_model.parameters()),
                   run_dir=str(folder), checkpoint=str(folder / "best.ckpt"))
    per_user.to_csv(folder / "per_user.csv", index=False)
    # Три полные истории; 2–3 отдельные строки обычно недостаточны для рекомендации.
    demo_users = test.user_id.head(3)
    history[history.user_id.isin(demo_users)].to_csv(folder / "demo_history.csv", index=False)
    test[test.user_id.isin(demo_users)].to_csv(folder / "demo_targets.csv", index=False)
    write_json(result_file, metrics)
    del model, train_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def run_grid(prepared, cfg, reuse=True):
    results = []
    for dataset_name, data in prepared.items():
        for name in MODELS:
            results.append(run_experiment(name, dataset_name, data, cfg, reuse=reuse))
        history = pd.concat([data["train"], data["validation"]])
        metrics, _ = evaluate(None, history, data["test"], data["train"])
        metrics.update(dataset=dataset_name, model="Popularity", mode=cfg.mode,
                       protocol="common", seed=cfg.seed)
        results.append(metrics)
    result = pd.DataFrame(results)
    out = ROOT / "results" / cfg.mode
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / f"comparison_seed{cfg.seed}.csv", index=False)
    return result


def paired_bootstrap(results, repeats=1000):
    rows = []
    for dataset_name in results.dataset.unique():
        subset = results[(results.dataset == dataset_name) & results.model.isin(MODELS)]
        if len(subset) != 2:
            continue
        paths = subset.set_index("model").run_dir
        left = pd.read_csv(Path(paths["SASRec"]) / "per_user.csv")
        right = pd.read_csv(Path(paths["HSTU"]) / "per_user.csv")
        both = left.merge(right, on="user_id", suffixes=("_sas", "_hstu"), validate="one_to_one")
        def ndcg(x):
            return np.where(x <= 10, 1 / np.log2(x + 1), 0)
        diff = ndcg(both.full_rank_hstu.to_numpy()) - ndcg(both.full_rank_sas.to_numpy())
        rng = np.random.default_rng(42)
        draws = [rng.choice(diff, len(diff), replace=True).mean() for _ in range(repeats)]
        rows.append(dict(dataset=dataset_name, delta_HSTU_minus_SASRec=float(diff.mean()),
                         ci_low=float(np.quantile(draws, .025)), ci_high=float(np.quantile(draws, .975))))
    return pd.DataFrame(rows)


def predict(checkpoint, history_path, k=5, device="auto"):
    # Загружаем только собственный checkpoint, указанный пользователем.
    checkpoint = Path(checkpoint).resolve()
    metadata = json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8"))
    cls = SASRecModel if metadata["model"] == "SASRec" else HSTUModel
    model = cls.load_from_checkpoint(checkpoint, map_location="cpu",
                                    model_params_update={"get_trainer_func": "recsys_lab.trainer_factory",
                                                         "get_trainer_func_kwargs.device": "cpu"})
    chosen_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    model.torch_model.to(chosen_device)
    history = pd.read_csv(history_path, parse_dates=["datetime"])
    if not {"user_id", "item_id", "datetime"}.issubset(history.columns):
        raise ValueError("Нужны user_id,item_id,datetime")
    history["weight"] = 1.0
    seen = history.groupby("user_id").item_id.agg(set).to_dict()
    records = []
    for users, catalog, scores in inference_batches(model, history, history.user_id.unique()):
        for user, score in zip(users, scores):
            score[np.isin(catalog, list(seen[user]))] = -np.inf
            finite = np.isfinite(score)
            if not finite.any():
                continue
            logits = score / model.lightning_model.logits_t
            probs = np.exp(logits - logits[finite].max())
            probs /= probs.sum()
            ids = np.flatnonzero(finite)
            top = ids[np.argsort(-score[ids], kind="stable")[:k]]
            for rank, i in enumerate(top, 1):
                records.append(dict(user_id=int(user), rank=rank, item_id=int(catalog[i]),
                                    score=float(score[i]), model_probability=float(probs[i])))
    # Вероятности нормированы по всему доступному каталогу, НЕ только по top-k.
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--mode", choices=["quick", "full"], default="quick")
    train.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int)
    train.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    pred = sub.add_parser("predict")
    pred.add_argument("--checkpoint", required=True)
    pred.add_argument("--history", required=True)
    pred.add_argument("--k", type=int, default=5)
    pred.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.command == "predict":
        print(predict(args.checkpoint, args.history, args.k, args.device).to_string(index=False))
    else:
        cfg = ExperimentConfig.for_mode(args.mode, args.seed)
        cfg.device = args.device
        if args.epochs:
            cfg.epochs = args.epochs
        prepared = {name: prepare_data(name, cfg) for name in args.datasets}
        print(run_grid(prepared, cfg).to_string(index=False))


if __name__ == "__main__":
    main()
