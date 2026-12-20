"""Русскоязычный интерфейс. Запуск из каталога проекта: streamlit run app.py"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pandas as pd
import streamlit as st

from agent import AgentError, configured, prepare_image, run_agent
from tools import ChartSession, CHART_TYPE_RU


def render_result(state):
    session, log, report, error, seconds = state
    if error:
        st.error(error)
    cleanup_failed = any(item["name"] == "Удаление вложения" for item in log)
    if cleanup_failed:
        st.warning("Не удалось удалить вложение. Проверьте хранилище GigaChat.")
    st.caption(f"Время обработки — {seconds:.1f} с  ·  Вызовов функций — {len(log) - int(cleanup_failed)}")
    data, stats, chart, text, trace = st.tabs(
        ["Данные", "Статистика", "Визуализация", "Отчёт", "Журнал"]
    )
    with data:
        if session.df is None:
            st.info("Таблица не сформирована. Проверьте отчёт и журнал.")
        else:
            st.text(f"{CHART_TYPE_RU.get(session.chart_type, 'График')} · {session.title}")
            st.text(f"Ось X — {session.x_label or 'без подписи'}     Ось Y — {session.y_label or 'без подписи'}")
            table = session.df.copy()
            if session.estimated is not None:
                for name in table:
                    table[name] = [
                        ("≈ " if flag else "") + str(value)
                        for value, flag in zip(table[name], session.estimated[name])
                    ]
            st.dataframe(table)
            st.caption("≈ обозначает оценку по шкале. Сверьте с оригиналом и числа, прочитанные по подписям.")
            if session.csv_path and Path(session.csv_path).is_file():
                st.download_button("Скачать CSV", Path(session.csv_path).read_bytes(),
                                   "table.csv", "text/csv")
            else:
                st.info("Агент не подготовил файл CSV.")
    with stats:
        if session.stats:
            labels = dict(min="Минимум", min_category="Категория минимума",
                          max="Максимум", max_category="Категория максимума",
                          mean="Среднее", sum="Сумма", first="Начало", last="Конец",
                          change_abs="Изменение", change_pct="Изменение, %",
                          trend_slope_per_step="Наклон за шаг", trend="Тенденция",
                          median="Медиана", count="Число точек")
            rows = {name: {labels[k]: str(v) if v is not None else "—"
                           for k, v in values.items() if k in labels}
                    for name, values in session.stats.items()}
            st.table(pd.DataFrame(rows))
            for name, values in session.stats.items():
                if "share_pct" in values:
                    st.table(pd.DataFrame({"Доля, %": values["share_pct"]}))
        else:
            st.info("Статистика не рассчитана.")
    with chart:
        if session.chart_path and Path(session.chart_path).is_file():
            png = Path(session.chart_path).read_bytes()
            st.image(png, caption="График по извлечённым значениям")
            st.download_button("Скачать график", png, "chart.png", "image/png")
        else:
            st.info("Агент не построил график.")
    with text:
        st.text(report or "Текстовый отчёт не получен.")
        if report:
            st.download_button("Скачать отчёт", report, "report.txt", "text/plain")
    with trace:
        if not log:
            st.info("Вызовов функций нет.")
        for index, item in enumerate(log, 1):
            with st.expander(f"{index}. {item['name']}", expanded=index == 1):
                st.caption("Аргументы")
                st.json(item["arguments"])
                st.caption("Результат")
                response = item["result"]
                if isinstance(response, dict) and isinstance(response.get("path"), str):
                    response = {**response, "path": Path(response["path"]).name}
                st.json(response)


st.set_page_config(page_title="Аналитик графиков", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer {max-width:1280px;padding-top:3rem}
[data-testid="stHeader"] {display:none}
[data-testid="stFileUploaderDropzoneInstructions"] {display:none}
[data-testid="stFileUploaderDropzone"]::before {content:"Перетащите файл сюда";font-size:14px}
[data-testid="stFileUploaderDropzone"]:has(button[kind="minimal"])::before {display:none}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"] > * {display:none}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"] {font-size:0}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"]::after {content:"Выбрать файл";font-size:14px}
</style>
<div style="color:#11786f;font-weight:700;letter-spacing:.14em;font-size:13px">
АНАЛИТИК ГРАФИКОВ &nbsp; / &nbsp; GIGACHAT</div>
""", unsafe_allow_html=True)
st.title("От графика к таблице")
st.write("Извлеките значения из изображения, сравните ряды и сохраните данные в CSV.")
source, result = st.columns([4, 5], gap="large")
with source:
    st.subheader("Исходное изображение")
    uploaded = st.file_uploader("PNG или JPEG до 10 МиБ", type=["png", "jpg", "jpeg"],
                                max_upload_size=10)
    raw = uploaded.getvalue() if uploaded is not None else None
    key = sha256(raw).hexdigest() if raw is not None else None
    if key != st.session_state.get("source"):
        st.session_state.source = key
        st.session_state.pop("result", None)
        st.session_state.pop("folder", None)
        st.session_state.pop("agreement", None)
        st.session_state.pop("preview", None)
    if raw is not None:
        try:
            if "preview" not in st.session_state:
                st.session_state.preview = prepare_image(raw)
            st.image(st.session_state.preview, caption="Предпросмотр")
        except AgentError as exc:
            st.error(str(exc))
with result:
    if "result" not in st.session_state:
        st.subheader("Анализ данных")
        st.write("Выберите график с видимыми делениями шкалы, подписями и легендой. "
                 "Лучше всего подходят линии и столбцы.")
        st.caption("После запуска изображение отправляется в GigaChat. Удалите с него личные данные.")
    ready = configured()
    if not ready:
        st.info("Для анализа добавьте ключ GigaChat в файл .env по инструкции в README.md.")
    consent = st.checkbox("Бесплатная квота проверена, разрешаю отправку", key="agreement",
                          disabled=not ready)
    if st.button("Начать анализ" if "result" not in st.session_state else "Повторить анализ",
                 type="primary", disabled=not (ready and consent and "preview" in st.session_state)):
        folder = TemporaryDirectory()
        st.session_state.folder = folder
        session = ChartSession(out_dir=folder.name)
        log = []
        report = error = ""
        start = monotonic()
        progress = st.empty()
        try:
            report = run_agent(raw, session, log, progress=progress.info)
        except AgentError as exc:
            error = str(exc)
        except Exception:
            error = "Не удалось завершить анализ. Проверьте настройки и доступность сервиса."
        st.session_state.result = (session, log, report, error, monotonic() - start)
        st.rerun()
    if "result" in st.session_state:
        render_result(st.session_state.result)
