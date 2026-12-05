#!/usr/bin/env python3
"""Gera data/cdc_artigos.json a partir do HTML compilado do Planalto.

O download do Planalto precisa de TLS 1.2. Exemplo:

    python scripts/parse_cdc.py --download
    python scripts/parse_cdc.py
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistente_cdc.corpus import dump_artigos, html_path  # noqa: E402
from assistente_cdc.parser import PLANATO_CDC_URL, parse_cdc_file, planalto_ssl_context  # noqa: E402


def download_cdc(destination: Path) -> None:
    """Baixa o compilado. O Planalto recusa o handshake se o TLS não for 1.2."""

    request = urllib.request.Request(
        PLANATO_CDC_URL,
        headers={"User-Agent": "assistente-cdc/0.1 (estudo; TLS 1.2)"},
    )
    with urllib.request.urlopen(request, context=planalto_ssl_context(), timeout=60) as response:
        destination.write_bytes(response.read())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Converte o CDC compilado em JSON por artigo.")
    parser.add_argument("--html", type=Path, default=html_path(), help="HTML do compilado")
    parser.add_argument("--saida", type=Path, default=ROOT / "data" / "cdc_artigos.json")
    parser.add_argument(
        "--download",
        action="store_true",
        help="baixa o compilado do Planalto (TLS 1.2) antes de analisar",
    )
    args = parser.parse_args(argv)
    if args.download:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        download_cdc(args.html)
        print(f"HTML salvo em {args.html}")
    artigos = parse_cdc_file(args.html)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    dump_artigos(artigos, args.saida)
    numeros = ", ".join(artigo.numero for artigo in artigos)
    print(f"{len(artigos)} artigos em {args.saida}")
    print(numeros)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
