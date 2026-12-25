"""Command line: accentuate text from the arguments or from stdin.

    python -m ruaccent "На воротах висел замок"
    echo "Все елки зеленые" | python -m ruaccent --yo
    python -m ruaccent --analyze "На воротах висел замок"   # JSON, one record per word

Exists so the thing can be tried without writing a script: one line in, one line out.
"""
import argparse
import json
import sys

from . import RUAccent


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ruaccent", description="Расстановка ударений и «ё» в русском тексте")
    ap.add_argument("text", nargs="*", help="текст; если не задан, читается stdin")
    ap.add_argument("--model", default="small", help="small | medium | large | cascade (по умолчанию small)")
    ap.add_argument("--legacy", metavar="NAME", default=None, help="вместо v2 взять модель 1.x, например turbo3.1")
    ap.add_argument("--yo", action="store_true", help="только «ё», без ударений")
    ap.add_argument("--analyze", action="store_true", help="выдать JSON с источником и уверенностью по словам")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workdir", default=None, help="папка с весами (без неё они скачиваются с Hugging Face)")
    a = ap.parse_args(argv)

    text = " ".join(a.text) if a.text else sys.stdin.read()
    if not text.strip():
        return 0
    acc = RUAccent()
    if a.legacy:
        acc.load(omograph_model_size=a.legacy, workdir=a.workdir)
    else:
        acc.load(model=a.model, threads=a.threads, workdir=a.workdir)
    if a.analyze:
        if a.legacy:
            ap.error("--analyze работает только с движком v2")
        json.dump(acc.analyze(text), sys.stdout, ensure_ascii=False, indent=1)
        print()
    else:
        print(acc.process_yo(text) if a.yo else acc.process_all(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
