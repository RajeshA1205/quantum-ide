import argparse

from quantum_engine.conversion import convert, verify


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bits", type=int, default=4)
    args = p.parse_args()

    artifact = convert(args.gguf, args.out, args.bits)
    report = verify(artifact)
    print(report)
    if not report.ok:
        raise SystemExit(f"verification failed: {report.reason}")


if __name__ == "__main__":
    main()
