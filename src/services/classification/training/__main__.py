"""Reproducible preparation, model selection and held-out evaluation."""

import argparse
import json
from pathlib import Path

from ..ClassificationService import ClassificationService
from ..ClassifierFactory import registry
from ..evaluate import evaluate
from .Dataset import collect, load_split, prepare, read


def main():
    """Dispatch the classification training command from command-line arguments.

    Raises:
        SystemExit: If argument parsing fails or help is requested.
        FileExistsError: If a new output path already exists.
        ValueError: If the input data or training configuration is invalid.

    Notes:
        Collect exports, prepare splits, train a model or evaluate held-out data.
        Evaluation writes a new report and prints summary metrics.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("folder", type=Path)
    collect_parser.add_argument("out", type=Path)
    p = sub.add_parser("prepare")
    p.add_argument("source", help="JSONL file or 'demo' for generated examples")
    for command in ("prepare", "train", "transformer", "evaluate"):
        if command != "prepare":
            p = sub.add_parser(command)
        p.add_argument("dataset", type=Path)
        if command != "prepare":
            p.add_argument("out", type=Path)
        if command == "transformer":
            p.add_argument("base", help="mbert, xlmr or local checkpoint")
            p.add_argument("--epochs", type=int, default=3)
            p.add_argument("--max-length", type=int, default=256)
            p.add_argument("--batch-size", type=int, default=4)
        if command == "evaluate":
            p.add_argument("--ml")
            p.add_argument("--transformer")
    args = parser.parse_args()
    if args.action == "collect":
        print(collect(args.folder, args.out))
        return
    if args.action == "prepare":
        if args.source == "demo":
            from .Demo import samples

            rows = samples()
        else:
            rows = read(args.source)
        print(json.dumps(prepare(rows, args.dataset), indent=2))
        return
    if args.action == "evaluate":
        test = load_split(args.dataset, "test")
        chain = registry(args.ml, args.transformer)
        services = {
            provider.method: ClassificationService(provider)
            for provider in chain.providers
        }
        if len(chain.providers) > 1:
            services["hybrid"] = chain
        reports = {}
        for name, service in services.items():
            reports[name] = evaluate(service, test)
            reports[name]["versions"] = [
                provider.version for provider in service.providers
            ]
            print(
                name,
                {
                    k: reports[name][k]
                    for k in ("macro_f1", "unknown_recall", "review_rate", "p95_ms")
                },
            )
        with args.out.open("x", encoding="utf8") as stream:
            json.dump(reports, stream, indent=2)
        return
    train = load_split(args.dataset, "train")
    val = load_split(args.dataset, "validation")
    if args.action == "train":
        from .TrainML import train_models

        print(train_models(train, val, args.out))
    else:
        from .TrainTransformer import fine_tune

        print(
            fine_tune(
                train,
                val,
                args.out,
                args.base,
                args.epochs,
                args.max_length,
                args.batch_size,
            )
        )


if __name__ == "__main__":
    main()
