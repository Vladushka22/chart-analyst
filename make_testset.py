"""Создание фиксированного тестового набора. Запуск: python make_testset.py"""
from pathlib import Path
from PIL import Image, ImageDraw
import json
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MONTHS = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"]
QUARTERS = ["1 кв.", "2 кв.", "3 кв.", "4 кв."]
PRODUCTS = ["Ноутбуки", "Смартфоны", "Планшеты", "Наушники", "Мониторы", "Принтеры", "Клавиатуры"]
YEARS = ["2019", "2020", "2021", "2022", "2023", "2024"]
TIME_CATEGORY_SETS = [MONTHS[:6], MONTHS, QUARTERS, YEARS]
PRODUCT_CATEGORY_SETS = [PRODUCTS[:5], PRODUCTS]
TIME_TITLES = [
    ("Выручка компании", "тыс. руб."),
    ("Количество заказов", "шт."),
    ("Посещаемость сайта", "тыс. визитов"),
    ("Средняя температура", "°C"),
]
PRODUCT_TITLES = [("Продажи по категориям", "шт."), ("Выручка по категориям", "тыс. руб.")]
SERIES_NAMES = ["Магазин А", "Магазин Б", "Онлайн", "Офлайн"]


def random_values(rng: random.Random, n: int, lo: int, hi: int) -> list[int]:
    return [rng.randint(lo, hi) for _ in range(n)]


def make_chart(idx: int, chart_type: str, with_labels: bool, rng: random.Random, out_dir: str) -> dict:
    # заголовок должен соответствовать категориям: либо время, либо товары
    if rng.random() < 0.65:
        cats = rng.choice(TIME_CATEGORY_SETS)
        title, unit = rng.choice(TIME_TITLES)
    else:
        cats = rng.choice(PRODUCT_CATEGORY_SETS)
        title, unit = rng.choice(PRODUCT_TITLES)
    fname = f"chart_{idx:02d}_{chart_type}_{'lbl' if with_labels else 'nolbl'}.png"
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)

    if chart_type == "pie":
        k = rng.randint(4, 6)
        cats = rng.sample(PRODUCTS, k)
        raw = [rng.randint(5, 40) for _ in range(k)]
        total = sum(raw)
        values = [round(v / total * 100) for v in raw]
        values[-1] += 100 - sum(values)  # проценты в сумме дают ровно 100
        ax.pie(values, labels=None if not with_labels else cats,
               autopct=(lambda p: f"{p:.0f}%") if with_labels else None, startangle=90)
        if not with_labels:
            ax.legend(cats, loc="center left", bbox_to_anchor=(1, 0.5))
        ax.set_title(f"Доли продаж по категориям")
        series = [{"name": "Доля, %", "values": values}]
        title_text, y_label = "Доли продаж по категориям", ""
    else:
        n_series = 2 if idx == 2 else 1
        names = ["Значение"] if n_series == 1 else SERIES_NAMES[:2]
        series = [{"name": nm, "values": random_values(rng, len(cats), 20, 100)} for nm in names]
        if idx == 2:
            series[0]["values"] = list(range(25, 25+3*len(cats), 3))
            series[1]["values"] = list(range(95, 95-2*len(cats), -2))
        x = range(len(cats))
        if chart_type == "bar":
            width = 0.8 / n_series
            for j, s in enumerate(series):
                pos = [i + j * width - 0.4 + width / 2 for i in x]
                bars = ax.bar(pos, s["values"], width=width, label=s["name"])
                if with_labels:
                    ax.bar_label(bars, fontsize=8, padding=2)
        else:
            for s in series:
                ax.plot(list(x), s["values"], marker="o", label=s["name"])
                if with_labels:
                    for i, v in zip(x, s["values"]):
                        ax.annotate(str(v), (i, v), textcoords="offset points", xytext=(0, 6),
                                    ha="center", fontsize=8)
            ax.grid(alpha=0.3)
        ax.set_xticks(list(x))
        ax.set_xticklabels(cats, rotation=45 if len(cats) > 6 else 0)
        ax.set_ylabel(unit)
        ax.set_ylim(0, 120)
        if n_series > 1:
            ax.legend()
        ax.set_title(title)
        title_text, y_label = title, unit

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname))
    plt.close(fig)
    return {
        "file": fname,
        "chart_type": chart_type,
        "with_labels": with_labels,
        "title": title_text,
        "y_label": y_label,
        "categories": list(cats),
        "series": series,
    }



def main():
    folder = Path("testset")
    folder.mkdir(exist_ok=True)
    rng = random.Random(42)
    truth = {}
    for idx, (name, kind) in enumerate([
        ("line", "line"), ("bar", "bar"), ("multi", "line"),
        ("pie", "pie"), ("russian", "bar")
    ]):
        data = make_chart(idx, kind, idx != 4, rng, folder)
        (folder / data.pop("file")).replace(folder / (name + ".png"))
        truth[name + ".png"] = data
    with Image.open(folder / "line.png") as im:
        im.convert("RGB").resize((240, 150)).save(folder / "poor.jpg", quality=20)
    truth["poor.jpg"] = truth["line.png"]
    image = Image.new("RGB", (600, 400), "#bbdded")
    draw = ImageDraw.Draw(image)
    draw.ellipse((390, 35, 485, 130), fill="#ffcb57")
    draw.polygon([(0, 300), (190, 125), (350, 260), (480, 160), (600, 265),
                  (600, 400), (0, 400)], fill="#227558")
    image.save(folder / "negative.png")
    truth["negative.png"] = None
    (folder / "ground_truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
