import argparse
import json
from pathlib import Path

from app.rag import answer_question, retrieve

REFUSAL_MARKERS = (
    "do not cover",
    "does not cover",
    "do not contain",
    "does not contain",
    "not mentioned",
    "no information",
    "cannot answer",
    "unable to answer",
    "not provided",
)


def _kw_present(keyword: str, results: list) -> bool:
    kw_lower = keyword.lower().strip()
    return any(kw_lower in doc.page_content.lower() for doc, _ in results)


def _avg(values: list[float]) -> str:
    return f"{sum(values) / len(values):.4f}" if values else "n/a"


def evaluate(questions_path: Path, top_k: int, check_refusals: bool) -> None:
    cases = json.loads(questions_path.read_text(encoding="utf-8"))
    if not cases:
        raise SystemExit("Test set is empty.")

    single_total = 0
    single_hits = 0
    single_rr_sum = 0.0
    single_kw_hits = 0
    single_kw_total = 0

    cross_total = 0
    cross_all_src_hits = 0
    cross_src_hits = 0
    cross_src_total = 0
    cross_kw_hits = 0
    cross_kw_total = 0

    ooc_total = 0
    ooc_refusals = 0

    in_context_top1_dists: list[float] = []
    ooc_top1_dists: list[float] = []

    for case in cases:
        cid = case.get("id", "?")
        category = case.get("category", "single_document")
        question = case["question"]
        expected_sources = case.get("expected_sources") or (
            [case["expected_source"]] if case.get("expected_source") else []
        )
        expected_keywords = case.get("expected_keywords") or (
            [case["expected_keyword"]] if case.get("expected_keyword") else []
        )
        target_page = case.get("expected_page")

        results = retrieve(question, top_k=top_k)
        top1_dist = float(results[0][1]) if results else None

        if category == "out_of_context":
            ooc_total += 1
            if top1_dist is not None:
                ooc_top1_dists.append(top1_dist)

            if check_refusals:
                reply = answer_question(question, top_k=top_k)["answer"]
                lowered = reply.lower()
                refused = any(marker in lowered for marker in REFUSAL_MARKERS)
                if refused:
                    ooc_refusals += 1
                label = "REFUSED" if refused else "CHECK"
                snippet = reply.replace("\n", " ")[:120]
                print(
                    f"[{cid:02d}] OOC {label:<7} | d1={top1_dist:.4f} | {question} -> {snippet}"
                )
            else:
                print(
                    f"[{cid:02d}] OOC SKIPPED   | d1={top1_dist:.4f} | {question}"
                )
            continue

        if top1_dist is not None:
            in_context_top1_dists.append(top1_dist)

        if category == "cross_document":
            cross_total += 1
            retrieved_sources = {doc.metadata.get("source") for doc, _ in results}
            matched_srcs = [s for s in expected_sources if s in retrieved_sources]
            missing_srcs = [s for s in expected_sources if s not in retrieved_sources]

            cross_src_hits += len(matched_srcs)
            cross_src_total += len(expected_sources)
            if not missing_srcs:
                cross_all_src_hits += 1

            matched_kws = [kw for kw in expected_keywords if _kw_present(kw, results)]
            missing_kws = [kw for kw in expected_keywords if kw not in matched_kws]
            cross_kw_hits += len(matched_kws)
            cross_kw_total += len(expected_keywords)

            status = "HIT (all src)" if not missing_srcs else "PARTIAL/MISS"
            detail = (
                f"src {len(matched_srcs)}/{len(expected_sources)}, "
                f"kw {len(matched_kws)}/{len(expected_keywords)}"
            )
            print(f"[{cid:02d}] {status:<14} | {detail} | {question}")
            if missing_srcs or missing_kws:
                print(f"     missing_src={missing_srcs} missing_kw={missing_kws}")
            continue

        # Default: single_document
        single_total += 1
        target_src = expected_sources[0] if expected_sources else None

        rank = None
        for r_idx, (doc, _dist) in enumerate(results, start=1):
            src_match = doc.metadata.get("source") == target_src
            page_match = target_page is None or doc.metadata.get("page") == target_page
            if src_match and page_match:
                rank = r_idx
                break

        if rank is not None:
            single_hits += 1
            single_rr_sum += 1.0 / rank

        matched_kws = [kw for kw in expected_keywords if _kw_present(kw, results)]
        single_kw_hits += len(matched_kws)
        single_kw_total += len(expected_keywords)

        status = f"HIT @ rank {rank}" if rank is not None else "MISS"
        print(f"[{cid:02d}] {status:<14} | d1={top1_dist:.4f} | {question}")
        if rank is None:
            got = [
                (d.metadata.get("source"), d.metadata.get("page")) for d, _ in results
            ]
            print(f"     expected=({target_src}, p.{target_page}) got={got}")

    print("\n--- Retrieval Summary ---")
    print(f"Top-k                       : {top_k}")
    if single_total:
        print(
            f"Single-Doc Hit Rate@{top_k:<2}      : {single_hits}/{single_total} ({single_hits / single_total:.1%})"
        )
        print(
            f"Single-Doc MRR@{top_k:<2}           : {single_rr_sum / single_total:.3f}"
        )
    if single_kw_total:
        print(
            f"Single-Doc Keyword Recall@{top_k:<2}: {single_kw_hits}/{single_kw_total} ({single_kw_hits / single_kw_total:.1%})"
        )

    if cross_total:
        print(
            f"Cross-Doc All-Source@{top_k:<2}     : {cross_all_src_hits}/{cross_total} ({cross_all_src_hits / cross_total:.1%})"
        )
        print(
            f"Cross-Doc Source Recall@{top_k:<2}  : {cross_src_hits}/{cross_src_total} ({cross_src_hits / cross_src_total:.1%})"
        )
    if cross_kw_total:
        print(
            f"Cross-Doc Keyword Recall@{top_k:<2} : {cross_kw_hits}/{cross_kw_total} ({cross_kw_hits / cross_kw_total:.1%})"
        )

    total_kw = single_kw_total + cross_kw_total
    hit_kw = single_kw_hits + cross_kw_hits
    if total_kw:
        print(
            f"Overall Keyword Recall@{top_k:<2}   : {hit_kw}/{total_kw} ({hit_kw / total_kw:.1%})"
        )

    print(f"Avg Top-1 Cosine (in-ctx)   : {_avg(in_context_top1_dists)}")
    print(f"Avg Top-1 Cosine (OOC)      : {_avg(ooc_top1_dists)}")

    if ooc_total:
        if check_refusals:
            print(
                f"OOC Refusal Heuristic       : {ooc_refusals}/{ooc_total} (verify printed replies)"
            )
        else:
            print(
                f"OOC Questions               : {ooc_total} skipped from Hit/MRR (run with --check-refusals to test LLM refusals)"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=Path("eval/test_questions.json"))
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--check-refusals", action="store_true")
    args = parser.parse_args()
    evaluate(args.file, args.k, args.check_refusals)