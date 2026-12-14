import json
import time
from rag_pipeline import build_index, ask

# --- Load golden set ---
with open("golden_set.json") as f:
    golden_set = json.load(f)

print(f"Loaded {len(golden_set)} golden questions")
print("Building index...")
col, bm25, chunks = build_index()
print("Index ready. Running eval...\n")

results = []
for i, item in enumerate(golden_set):
    q = item["question"]
    print(f"[{i+1}/{len(golden_set)}] {q[:60]}...")
    t0 = time.time()
    result = ask(q, col, bm25, chunks)
    elapsed = time.time() - t0
    result["ground_truth"] = item["ground_truth"]
    result["time_sec"] = round(elapsed, 1)
    results.append(result)
    print(f"    -> {result['answer'][:80]}... ({elapsed:.1f}s)")
    time.sleep(1)

# --- Save raw results ---
with open("reports/raw_results.json", "w") as f:
    json.dump(results, f, indent=2)

# --- Print summary table ---
print("\n" + "="*80)
print(f"{'ID':<4} {'Question':<50} {'Answer (first 60 chars)':<62} {'Time'}")
print("="*80)
for r in results:
    print(f"{r['question'][:4]:<4} {r['question'][:48]:<50} {r['answer'][:60]:<62} {r['time_sec']}s")

print(f"\nTotal time: {sum(r['time_sec'] for r in results):.0f}s")
print("Results saved to reports/raw_results.json")   