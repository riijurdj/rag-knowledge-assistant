import json
from pathlib import Path

from doc_classifier import classify_document
from text_extraction import extract_text


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).parent.parent

CORPUS_DIR = BASE_DIR / "data" / "test_corpus"
METADATA_FILE = BASE_DIR / "data" / "doc_metadata.json"


# --------------------------------------------------
# Load evaluation ground truth
# --------------------------------------------------

def load_ground_truth() -> dict:
    with METADATA_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# Evaluate classifier
# --------------------------------------------------

def evaluate_classifier():

    ground_truth = load_ground_truth()

    department_correct = 0
    doc_type_correct = 0
    exact_match_correct = 0

    total = 0

    results = []

    print("=" * 90)
    print("DOCUMENT CLASSIFIER EVALUATION")
    print("=" * 90)

    for filename, expected in ground_truth.items():

        file_path = CORPUS_DIR / filename

        if not file_path.exists():
            print(f"WARNING: Missing corpus file: {filename}")
            continue

        try:
            # Extract document text using existing extraction logic.
            file_bytes = file_path.read_bytes()

            text = extract_text(filename, file_bytes)

            # Run actual LLM classification.
            prediction = classify_document(text)

            predicted = prediction.model_dump()

            # Expected metadata comes exclusively from ground truth.
            department_match = (
                expected["department"] == predicted["department"]
            )

            doc_type_match = (
                expected["doc_type"] == predicted["doc_type"]
            )

            exact_match = department_match and doc_type_match

            department_correct += int(department_match)
            doc_type_correct += int(doc_type_match)
            exact_match_correct += int(exact_match)

            total += 1

            results.append({
                "filename": filename,
                "expected": expected,
                "predicted": predicted,
                "department_match": department_match,
                "doc_type_match": doc_type_match,
                "exact_match": exact_match,
            })

        except Exception as error:
            print(f"ERROR processing {filename}: {error}")

    # --------------------------------------------------
    # Results table
    # --------------------------------------------------

    print()
    print(
        f"{'Filename':30}"
        f"{'Expected':25}"
        f"{'Predicted':25}"
        f"{'Result':10}"
    )

    print("-" * 90)

    for result in results:

        filename = result["filename"]

        expected = (
            f'{result["expected"]["department"]}/'
            f'{result["expected"]["doc_type"]}'
        )

        predicted = (
            f'{result["predicted"]["department"]}/'
            f'{result["predicted"]["doc_type"]}'
        )

        status = "PASS" if result["exact_match"] else "FAIL"

        print(
            f"{filename:30}"
            f"{expected:25}"
            f"{predicted:25}"
            f"{status:10}"
        )

    # --------------------------------------------------
    # Accuracy calculations
    # --------------------------------------------------

    print()
    print("=" * 90)
    print("CLASSIFIER ACCURACY")
    print("=" * 90)

    if total == 0:
        print("No documents were successfully evaluated.")
        return

    department_accuracy = department_correct / total * 100
    doc_type_accuracy = doc_type_correct / total * 100
    exact_match_accuracy = exact_match_correct / total * 100

    print(
        f"Department accuracy: "
        f"{department_correct}/{total} "
        f"({department_accuracy:.2f}%)"
    )

    print(
        f"Document type accuracy: "
        f"{doc_type_correct}/{total} "
        f"({doc_type_accuracy:.2f}%)"
    )

    print(
        f"Overall exact match: "
        f"{exact_match_correct}/{total} "
        f"({exact_match_accuracy:.2f}%)"
    )

    print("=" * 90)


if __name__ == "__main__":
    evaluate_classifier()