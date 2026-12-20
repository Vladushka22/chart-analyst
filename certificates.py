"""Локальный набор CA. Системное хранилище не меняется."""
import ssl
from pathlib import Path
import certifi
import requests


def main():
    url = "https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt"
    response = requests.get(url, timeout=20, allow_redirects=False)
    response.raise_for_status()
    root = response.content.decode("ascii").strip()
    ssl.PEM_cert_to_DER_cert(root)
    bundle = Path(certifi.where()).read_bytes() + b"\n" + root.encode() + b"\n"
    ssl.create_default_context(cadata=bundle.decode("ascii"))
    Path(__file__).with_name("local.pem").write_bytes(bundle)
    print("Создан local.pem для запросов проекта.")


if __name__ == "__main__":
    main()
