"""Проверка OAuth и доступа к модели без генерации."""
from agent import API, MODEL, AgentError, authorize, request

if __name__ == "__main__":
    try:
        models = request("GET", API + "/models", headers=authorize()).get("data", [])
        names = [item["id"] for item in models]
        print("Модели проекта", ", ".join(names))
        if MODEL not in names:
            raise AgentError("Выбранная модель не найдена. Проверьте доступ в Studio.")
    except AgentError as error:
        raise SystemExit(str(error))
