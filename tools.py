"""
tools.py - инструменты агента (функции, которые модель вызывает через Function Calling).

Каждый инструмент состоит из двух частей:
1. Описание для модели (TOOL_DECLARATIONS): имя, назначение и JSON-схема параметров.
2. Реализация на Python (методы класса ChartSession): то, что реально выполняется.

Модель сама ничего не считает и не строит. Она только решает, какую функцию вызвать
и с какими аргументами. Выполняет функции наш код, а результат возвращается модели.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import matplotlib

matplotlib.use("Agg")  # рисуем в файл, без окна
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHART_TYPES = ("bar", "line", "pie")
CHART_TYPE_RU = {
    "bar": "столбчатая диаграмма",
    "line": "линейный график",
    "pie": "круговая диаграмма",
}

# ---------------------------------------------------------------------------
# 1. Описание функций для модели (JSON Schema)
# ---------------------------------------------------------------------------
TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "save_chart_data",
        "description": (
            "Сохраняет данные, которые ты считал с изображения графика. "
            "Вызывай первой, сразу после анализа изображения. "
            "Для каждого ряда данных нужно ровно столько значений, сколько категорий по оси X."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "pie"],
                    "description": "Тип графика: bar - столбчатая, line - линейный, pie - круговая.",
                },
                "title": {"type": "string", "description": "Заголовок графика с изображения."},
                "x_label": {"type": "string", "description": "Подпись оси X (если есть)."},
                "y_label": {"type": "string", "description": "Подпись оси Y, единицы измерения (если есть)."},
                "categories": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Подписи по оси X (или названия секторов круговой диаграммы), слева направо.",
                },
                "series": {
                    "type": "array",
                    "description": "Ряды данных. У круговой диаграммы ровно один ряд.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Название ряда (из легенды)."},
                            "estimated_indices": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "Индексы оценок по шкале с нуля. [] если все подписи точные. Без поля все значения приблизительные.",
                            },
                            "values": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "Значения ряда, по одному на каждую категорию.",
                            },
                        },
                        "required": ["name", "values"],
                    },
                },
            },
            "required": ["chart_type", "title", "categories", "series"],
        },
    },
    {
        "name": "validate_data",
        "description": "Проверяет заполненность таблицы и сообщает число приблизительных значений.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "calc_stats",
        "description": (
            "Считает статистику по сохранённым данным: минимум, максимум, среднее, сумму, "
            "изменение первого и последнего значения и направление тренда. "
            "Для круговой диаграммы считает доли секторов. Вызывай после save_chart_data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "series_name": {
                    "type": "string",
                    "description": "Название ряда. Если не указано, статистика считается по всем рядам.",
                }
            },
        },
    },
    {
        "name": "build_chart",
        "description": (
            "Строит график заново по сохранённым данным и сохраняет его как PNG-файл. "
            "Вызывай после save_chart_data."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "pie"],
                    "description": "Тип графика. Если не указан, используется тип исходного графика.",
                },
                "series_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Какие ряды показать. Если не указано, показываются все.",
                },
                "title": {"type": "string", "description": "Заголовок. Если не указан, берётся исходный."},
            },
        },
    },
    {
        "name": "export_csv",
        "description": "Сохраняет извлечённые данные в CSV-файл. Вызывай последней перед итоговым отчётом.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Имя файла, например chart_data.csv. По умолчанию chart_data.csv.",
                }
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 2. Реализация функций
# ---------------------------------------------------------------------------
def _error(message: str) -> dict[str, Any]:
    """Единый формат ошибки: модель читает message и может исправить вызов."""
    return {"status": "error", "message": message}


def _maybe_json(value: Any) -> Any:
    """Небольшие модели иногда передают список как JSON-строку '["Янв", "Фев"]'. Разбираем её."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in "[{":
            try:
                return json.loads(text)
            except ValueError:
                return value
    return value


def _to_float(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("bool is not a number")
    if isinstance(value, str):
        value = value.replace("\u00a0", "").replace(" ", "").replace("%", "").replace(",", ".")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("not finite")
    return number


@dataclass
class ChartSession:
    """Состояние одного запуска агента: что извлечено и какие файлы созданы."""

    out_dir: str = "outputs"
    chart_type: str | None = None
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    df: pd.DataFrame | None = None  # строки - категории, столбцы - ряды
    estimated: pd.DataFrame | None = None
    stats: dict[str, dict] = field(default_factory=dict)
    chart_path: str | None = None
    csv_path: str | None = None

    # --- функция 1 ---------------------------------------------------------
    def save_chart_data(
        self,
        chart_type: str,
        title: str,
        categories: list,
        series: list,
        x_label: str = "",
        y_label: str = "",
    ) -> dict[str, Any]:
        chart_type = str(chart_type).strip().lower()
        if chart_type not in CHART_TYPES:
            return _error(f"Неизвестный chart_type '{chart_type}'. Допустимо: bar, line, pie.")
        categories = _maybe_json(categories)
        series = _maybe_json(series)
        if isinstance(series, dict):  # один ряд вместо списка рядов
            series = [series]
        if not isinstance(categories, list) or not categories:
            return _error("categories должен быть непустым списком строк.")
        if not isinstance(series, list) or not series:
            return _error("series должен быть непустым списком объектов {name, values}.")

        if len(categories) > 100 or len(series) > 10:
            return _error("Допустимо до 100 категорий и до 10 рядов.")
        if any(not isinstance(c, str) or not c.strip() or len(c) > 100 for c in categories):
            return _error("Каждая категория должна иметь непустую подпись до 100 символов.")
        cats = [c.strip() for c in categories]
        if len(set(cats)) != len(cats):
            return _error("Категории повторяются. Уточни подписи.")
        flags = {}
        data: dict[str, list[float]] = {}
        for i, item in enumerate(series):
            item = _maybe_json(item)
            if not isinstance(item, dict) or "values" not in item:
                return _error(f"series[{i}] должен содержать поля name и values.")
            if set(item) - {"name", "values", "estimated_indices"}:
                return _error("Неизвестные поля ряда.")
            name = item.get("name")
            if not isinstance(name, str) or not name.strip() or len(name) > 100:
                return _error("Укажи непустое название ряда до 100 символов.")
            name = name.strip()
            indices = item.get("estimated_indices", list(range(len(cats))))
            if not isinstance(indices, list) or any(
                type(j) is not int or not 0 <= j < len(cats) for j in indices
            ):
                return _error("Неверные индексы приблизительных точек.")
            flags[name] = [j in indices for j in range(len(cats))]
            try:
                raw_values = _maybe_json(item["values"])
                if not isinstance(raw_values, (list, tuple)):
                    raise TypeError("values is not a list")
                values = [_to_float(v) for v in raw_values]
            except (ValueError, TypeError):
                return _error(f"В ряду '{name}' значения должны быть списком чисел.")
            if len(values) != len(cats):
                return _error(
                    f"В ряду '{name}' {len(values)} значений, а категорий {len(cats)}. Должно быть поровну."
                )
            if name in data:
                return _error("Названия рядов должны быть уникальны.")
            data[name] = values
        if chart_type == "pie" and len(data) != 1:
            return _error("Для круговой диаграммы нужен ровно один ряд данных.")

        if chart_type == "pie" and (min(values) < 0 or sum(values) <= 0):
            return _error("Размеры секторов должны быть неотрицательными с положительной суммой.")
        self.estimated = pd.DataFrame(flags, index=cats)
        self.csv_path = self.chart_path = None
        self.chart_type = chart_type
        self.title = title or ""
        self.x_label = x_label or ""
        self.y_label = y_label or ""
        self.df = pd.DataFrame(data, index=cats)
        self.stats = {}
        return {
            "status": "ok",
            "chart_type": chart_type,
            "n_categories": len(cats),
            "series": list(data),
        }

    # --- функция 2 ---------------------------------------------------------
    def validate_data(self):
        if self.df is None or self.df.empty:
            return _error("Нет данных для проверки.")
        if not np.isfinite(self.df.to_numpy()).all() or self.estimated.shape != self.df.shape:
            return _error("Таблица неполная или содержит некорректные значения.")
        return {"status": "ok", "cells": int(self.df.size),
                "estimated": int(self.estimated.to_numpy().sum())}

    def calc_stats(self, series_name: str | None = None) -> dict[str, Any]:
        if self.df is None:
            return _error("Данные ещё не сохранены. Сначала вызови save_chart_data.")
        names = [series_name] if series_name else list(self.df.columns)
        for n in names:
            if n not in self.df.columns:
                return _error(f"Ряда '{n}' нет. Доступные ряды: {list(self.df.columns)}.")

        result: dict[str, Any] = {}
        for n in names:
            s = self.df[n]
            vals = s.to_numpy(dtype=float)
            item: dict[str, Any] = {
                "min": round(float(vals.min()), 2),
                "min_category": str(s.idxmin()),
                "max": round(float(vals.max()), 2),
                "max_category": str(s.idxmax()),
                "mean": round(float(vals.mean()), 2),
                "sum": round(float(vals.sum()), 2),
            }
            if self.chart_type == "pie":
                total = float(vals.sum())
                item["share_pct"] = {
                    str(c): round(float(v) / total * 100, 1) if total else 0.0 for c, v in s.items()
                }
            elif len(vals) >= 2:
                slope = float(np.polyfit(np.arange(len(vals)), vals, 1)[0])
                mean = float(np.abs(vals).mean())
                rel = slope / abs(mean) if mean else 0.0
                item["first"] = round(float(vals[0]), 2)
                item["last"] = round(float(vals[-1]), 2)
                item["change_abs"] = round(float(vals[-1] - vals[0]), 2)
                item["change_pct"] = (
                    round(float((vals[-1] - vals[0]) / abs(vals[0]) * 100), 1) if vals[0] != 0 else None
                )
                item["trend_slope_per_step"] = round(slope, 3)
                item["trend"] = (
                    "рост" if rel > 0.02 else "снижение" if rel < -0.02 else "без выраженного тренда"
                )
            result[n] = item
        self.stats.update(result)
        return {"status": "ok", "stats": result}

    # --- функция 3 ---------------------------------------------------------
    def build_chart(
        self,
        chart_type: str | None = None,
        series_names: list | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        if self.df is None:
            return _error("Данные ещё не сохранены. Сначала вызови save_chart_data.")
        ct = str(chart_type).strip().lower() if chart_type else self.chart_type
        if ct not in CHART_TYPES:
            return _error(f"Неизвестный chart_type '{ct}'. Допустимо: bar, line, pie.")
        series_names = _maybe_json(series_names)
        if isinstance(series_names, str):
            series_names = [series_names]
        cols = list(series_names) if series_names else list(self.df.columns)
        for c in cols:
            if c not in self.df.columns:
                return _error(f"Ряда '{c}' нет. Доступные ряды: {list(self.df.columns)}.")
        df = self.df[cols]

        if len(set(cols)) != len(cols):
            return _error("Повторяющиеся названия рядов.")
        if ct == "pie" and (len(cols) != 1 or df.min().min() < 0 or df.sum().sum() <= 0):
            return _error("Выбери один неотрицательный ряд с положительной суммой.")
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        if ct == "pie":
            ax.pie(df.iloc[:, 0].clip(lower=0), labels=df.index, autopct="%1.1f%%", startangle=90)
            ax.axis("equal")
        elif ct == "bar":
            df.plot(kind="bar", ax=ax, rot=45 if len(df) > 6 else 0, width=0.8)
            for container in ax.containers:
                ax.bar_label(container, fmt="%.4g", fontsize=8, padding=2)
        else:
            df.plot(kind="line", ax=ax, marker="o")
            for col in df.columns:
                for x, y in enumerate(df[col]):
                    ax.annotate(f"{y:.4g}", (x, y), textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=8)
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels(df.index, rotation=45 if len(df) > 6 else 0)
            ax.grid(alpha=0.3)
        if ct != "pie":
            ax.set_xlabel(self.x_label)
            ax.set_ylabel(self.y_label)
            if len(cols) == 1:
                legend = ax.get_legend()
                if legend:
                    legend.remove()
        ax.set_title(title or self.title)
        fig.tight_layout()

        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "rebuilt_chart.png")
        fig.savefig(path)
        plt.close(fig)
        self.chart_path = path
        return {"status": "ok", "path": path, "chart_type": ct, "series": cols}

    # --- функция 4 ---------------------------------------------------------
    def export_csv(self, filename: str = "chart_data.csv") -> dict[str, Any]:
        if self.df is None:
            return _error("Данные ещё не сохранены. Сначала вызови save_chart_data.")
        name = os.path.basename(filename or "chart_data.csv")  # без путей: пишем только в out_dir
        name = re.sub(r"[^\w.\-]", "_", name)
        if not name.lower().endswith(".csv"):
            name += ".csv"
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, name)
        # ';' и ',' как десятичный знак, чтобы файл корректно открывался в русском Excel
        def safe(label):
            return "'" + label if label.lstrip().startswith(("=", "+", "-", "@")) else label

        self.df.rename(index=safe, columns=safe).to_csv(path, sep=";", decimal=",", encoding="utf-8-sig",
                       index_label=safe(self.x_label or "Категория"))
        self.csv_path = path
        return {"status": "ok", "path": path, "rows": int(len(self.df)), "columns": list(self.df.columns)}


def dispatch(session: ChartSession, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Выполняет функцию, которую запросила модель. Любая ошибка превращается в понятный ответ модели."""
    handlers = {
        "save_chart_data": session.save_chart_data,
        "validate_data": session.validate_data,
        "calc_stats": session.calc_stats,
        "build_chart": session.build_chart,
        "export_csv": session.export_csv,
    }
    handler = handlers.get(name) if isinstance(name, str) else None
    if handler is None:
        return _error(f"Неизвестная функция '{name}'. Доступны: {list(handlers)}.")
    if args is None:
        args = {}
    schema = next(d["parameters"] for d in TOOL_DECLARATIONS if d["name"] == name)
    if not isinstance(args, dict) or set(args) - schema["properties"].keys():
        return _error("Проверь список параметров функции.")
    for key, value in args.items():
        kind = schema["properties"][key]["type"]
        if kind == "string" and (not isinstance(value, str) or len(value) > 250):
            return _error(f"Параметр {key} должен быть строкой до 250 символов.")
        if kind == "array" and not isinstance(value, list):
            return _error(f"Параметр {key} должен быть массивом.")
    try:
        return handler(**args)
    except (TypeError, ValueError, OverflowError):
        return _error(f"Проверь обязательные параметры и типы значений для {name}.")
    except Exception:
        return _error(f"Ошибка выполнения {name}. Проверь данные и доступность папки результатов.")
