"""Thin wrapper — logic moved to src/crosscheck.py.

Usage:
    python crosscheck_books.py           →  python -m src crosscheck
    python crosscheck_books.py --json    →  python -m src crosscheck --json-output
"""
from src.crosscheck import run_crosscheck, format_report

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Cross-reference reading list vs shelf detections")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of table")
    parser.add_argument("--output", "-o", default=None, help="Save final list to JSON file")
    parser.add_argument("--input", "-i", default="data/output/clustered_books_v2.json",
                        help="Path to clustered books JSON")
    parser.add_argument("--threshold", type=float, default=0.70, help="Match threshold (0-1)")
    args = parser.parse_args()

    shelf_path = Path(args.input)
    if not shelf_path.exists():
        print(f"Error: {shelf_path} not found. Run the pipeline first.")
        return

    result = run_crosscheck(shelf_path, output_path=args.output, threshold=args.threshold)

    if args.json:
        output = {
            "summary": {
                "reading_list_count": len(result["confirmed"]) + len(result["reading_only"]),
                "shelf_detection_count": result["shelf_count"],
                "confirmed_matches": len(result["confirmed"]),
                "reading_only": len(result["reading_only"]),
                "shelf_only": len(result["shelf_only"]),
                "combined_unique": len(result["final_list"]),
            },
            "confirmed": result["confirmed"],
            "reading_only": result["reading_only"],
            "shelf_only": result["shelf_only"],
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
    else:
        report = format_report(result, shelf_count=result["shelf_count"])
        print(report)
        if args.output:
            print(f"\nSaved {len(result['final_list'])} books to {args.output}")


if __name__ == "__main__":
    main()
