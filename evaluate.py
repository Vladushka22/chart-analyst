"""Один реальный сеанс по явной команде. Пример: python evaluate.py line.png --freemium"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns


def compute_metrics(truth, session):
    """Пустые знаменатели дают None. Сопоставление не зависит от порядка строк."""
    df = session.df
    if truth is None:
        return {"no_table": df is None}

    def norm(label):
        return " ".join(label.casefold().split())

    single = len(truth["series"]) == 1 and df is not None and len(df.columns) == 1
    expected = {
        (norm(cat), "" if single else norm(row["name"])): y
        for row in truth["series"]
        for cat, y in zip(truth["categories"], row["values"], strict=True)
    }
    actual = {}
    duplicates = set()
    if df is not None:
        for col in df:
            for cat, y in df[col].items():
                key = norm(cat), "" if single else norm(col)
                if key in actual:
                    duplicates.add(key)
                actual[key] = float(y)

    keys = sorted((expected.keys() & actual.keys()) - duplicates)
    errors = [abs(expected[k] - actual[k]) for k in keys]
    percentages = [e / abs(expected[k]) * 100 for k, e in zip(keys, errors) if expected[k]]
    count = 0 if df is None else int(df.size)
    return {
        "type_ok": session.chart_type == truth["chart_type"],
        "expected": len(expected), "predicted": count, "matched": len(keys),
        "exact_fraction": errors.count(0) / count if count else None,
        "coverage": len(keys) / len(expected),
        "mae": sum(errors) / len(errors) if errors else None,
        "mape_pct": sum(percentages) / len(percentages) if percentages else None,
    }


def main():
    from agent import run_agent, AgentError
    from tools import ChartSession
    folder = Path("testset")
    truth = json.loads((folder / "ground_truth.json").read_text(encoding="utf8"))
    cli = argparse.ArgumentParser(description="Проверка одного изображения через GigaChat")
    cli.add_argument("file", choices=truth.keys())
    cli.add_argument("--freemium", required=True, action="store_true",
                     help="Подтверждаю бесплатный тариф и достаточную квоту на сеанс")
    args = cli.parse_args()
    image = (folder / args.file).read_bytes()
    log = []
    with TemporaryDirectory() as folder:
        session = ChartSession(out_dir=folder)
        start = perf_counter()
        result = {"file": args.file}
        try:
            result["report"] = run_agent(image, session, log, progress=lambda *a: None)
        except AgentError as error:
            result["error"] = str(error)
        result["seconds"] = perf_counter() - start
        result["log"] = log
        if "error" not in result:
            result["metrics"] = compute_metrics(truth[args.file], session)
        if session.df is not None:
            result["table"] = session.df.to_dict()
            result["estimated"] = session.estimated.to_dict()
    path = Path("results") / f"{args.file}_{time_ns()}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print("Результаты записаны в", path)
    if "error" in result:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
