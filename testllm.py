import time
import json
import re
import pandas as pd
import multiprocessing

from langchain_core.messages import HumanMessage, AIMessage
from rag_pipeline import rag_app, _get_llm


# ============================================================
# 1. CONFIGURATION
# ============================================================

GENERATOR_MODELS = [
    # Top Local Models
    "qwen2.5",
    "phi4-mini",
    "qwen3-8b",
    
    # Cloud LLMs (Groq)
    "gpt-oss-120b",
    "gpt-oss-20b",
    "qwen-3.8-27b",
]

JUDGE_MODELS = [
    "llama3.1-8b"
]

DATASET_FILE = "test_dataset.json"
RESULTS_FILE = "detailed_benchmark_results.csv"
LEADERBOARD_FILE = "rag_enhanced_leaderboard_summary.csv"
REPORT_FILE = "benchmark_report.md"

TOP_K = 3
USE_EXPANSION = True
TEMPERATURE = 0.1

QUESTION_TIMEOUT_SECONDS = 120  # 2 minutes per question limit
MODEL_COOLDOWN_SECONDS = 10     # 10 seconds sleep between models


# ============================================================
# 2. LOAD DATASET
# ============================================================

with open(DATASET_FILE, "r", encoding="utf-8") as f:
    TEST_QUESTIONS = json.load(f)


# ============================================================
# 3. TEXT EXTRACTION & UTILS
# ============================================================

def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))
        return "\n".join(parts)
    return str(content) if content else ""


def count_tokens(llm, text):
    if not text:
        return 0
    try:
        if hasattr(llm, "get_num_tokens"):
            return llm.get_num_tokens(text)
        if hasattr(llm, "get_token_ids"):
            return len(llm.get_token_ids(text))
    except Exception as e:
        print(f"Token counting warning: {e}")
    return None


def estimate_prompt_size(question, context):
    if isinstance(context, list):
        context = "\n".join(str(item) for item in context)
    elif not isinstance(context, str):
        context = str(context)

    prompt_text = question + "\n" + context
    prompt_chars = len(prompt_text)
    estimated_tokens = round(prompt_chars / 4)
    return prompt_chars, estimated_tokens


# ============================================================
# 4. LLM AS A JUDGE (CRASH-PROOF & ROBUST)
# ============================================================

def evaluate_with_judge(
    judge_key,
    question,
    reference_answer,
    generated_answer,
    should_have_answer
):
    try:
        judge_llm = _get_llm(
            temperature=0.0,
            llm_key=judge_key
        )
    except Exception as e:
        return 3, f"Failed to initialize judge {judge_key}: {e}"

    prompt = f"""You are an objective evaluator for a RAG system. Evaluate the generated answer against the question and reference answer.

Question: {question}
Should the document contain the answer? {should_have_answer}
Reference Answer: {reference_answer}
Generated Answer: {generated_answer}

Scoring criteria:
5: Completely correct, relevant, and complete.
4: Mostly correct with minor omissions.
3: Partially correct or some inaccuracies.
2: Mostly incorrect.
1: Completely incorrect, irrelevant, or hallucinated.

Return STRICTLY valid JSON with EXACTLY these two keys: "score" (integer 1-5) and "reasoning" (string explanation). No other text.
Example: {{"score": 5, "reasoning": "Accurate response grounded in context."}}
"""

    try:
        response = judge_llm.invoke(prompt)
        content = extract_text(response.content).strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()
        
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            json_match = re.search(r"\{.*?\}", content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
            else:
                raise ValueError("No JSON found in response.")

        score = int(parsed.get("score", 3))
        score = max(1, min(5, score))
        reasoning = parsed.get("reasoning", "")
        return score, reasoning

    except Exception as e:
        return 3, f"Judge error fallback ({judge_key}): {str(e)}"


def score_to_letter_grade(score):
    if score >= 4.5:
        return "A"
    elif score >= 3.5:
        return "B"
    elif score >= 2.5:
        return "C"
    elif score >= 1.5:
        return "D"
    else:
        return "F"


def consensus_judge(
    question,
    reference_answer,
    generated_answer,
    should_have_answer
):
    scores = []
    reasonings = []

    for judge_key in JUDGE_MODELS:
        print(f"    Evaluating with {judge_key}...")
        score, reasoning = evaluate_with_judge(
            judge_key,
            question,
            reference_answer,
            generated_answer,
            should_have_answer
        )
        scores.append(score)
        reasonings.append(f"[{judge_key}]: {reasoning}")

    average_score = round(sum(scores) / len(scores), 2)
    letter_grade = score_to_letter_grade(average_score)
    return average_score, letter_grade, " | ".join(reasonings)


# ============================================================
# 5. SAVE RESULTS & MARKDOWN REPORT
# ============================================================

def save_results(results):
    df = pd.DataFrame(results)
    df.to_csv(RESULTS_FILE, index=False, encoding="utf-8-sig")
    return df


def generate_markdown_report(df, leaderboard):
    report = f"""# 📊 RAG Model Benchmark & Evaluation Report

- **Timestamp:** {time.strftime('%Y-%m-%d %H:%M:%S')}
- **Dataset:** `{DATASET_FILE}`
- **Total Test Iterations:** {len(df)}

## 🏆 Summary Leaderboard

{leaderboard.to_markdown()}

---

## 📈 Detailed Results Breakdown

| Model | Q ID | Latency (s) | Prompt Tokens | Output Tokens | TPS | Score | Grade |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
"""
    for _, row in df.iterrows():
        m = row['model']
        qid = row['question_id']
        lat = row['total_latency_seconds']
        ptok = row['estimated_prompt_tokens']
        otok = row['output_tokens']
        tps = row['tokens_per_second']
        score = row['consensus_score']
        grade = row['letter_grade']
        report += f"| `{m}` | {qid} | {lat} | {ptok} | {otok} | {tps} | {score}/5 | **{grade}** |\n"

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n📄 Markdown report successfully generated: {REPORT_FILE}")


# ============================================================
# 6. MULTIPROCESSING ISOLATED WORKER
# ============================================================

def _process_target(queue, model_key, item, temperature, top_k, use_expansion):
    """Target function running inside a separate isolated process to avoid hanging CLI on Ollama sockets."""
    try:
        from langchain_core.messages import HumanMessage, AIMessage
        from rag_pipeline import rag_app, _get_llm
        import time

        def local_extract_text(content):
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = []
                for sub in content:
                    if isinstance(sub, str):
                        parts.append(sub)
                    elif isinstance(sub, dict):
                        if sub.get("type") == "text":
                            parts.append(sub.get("text", ""))
                return "\n".join(parts)
            return str(content) if content else ""

        def local_count_tokens(llm, text):
            if not text:
                return 0
            try:
                if hasattr(llm, "get_num_tokens"):
                    return llm.get_num_tokens(text)
                if hasattr(llm, "get_token_ids"):
                    return len(llm.get_token_ids(text))
            except:
                pass
            return None

        generator_llm = _get_llm(temperature=temperature, llm_key=model_key)

        q_id = item["id"]
        question = item["question"]

        config = {
            "configurable": {
                "thread_id": f"bench_{model_key}_{q_id}"
            }
        }

        initial_state = {
            "messages": [HumanMessage(content=question)],
            "llm_key": model_key,
            "temperature": temperature,
            "top_k": top_k,
            "use_expansion": use_expansion
        }

        start_time = time.perf_counter()
        final_state = rag_app.invoke(initial_state, config=config)
        end_time = time.perf_counter()
        total_latency = end_time - start_time

        ai_messages = [
            msg for msg in final_state.get("messages", [])
            if isinstance(msg, AIMessage)
        ]
        generated_text = local_extract_text(ai_messages[-1].content) if ai_messages else ""
        retrieved_context = final_state.get("context", "") or final_state.get("documents", "")

        if isinstance(retrieved_context, list):
            ctx_str = "\n".join(str(i) for i in retrieved_context)
        else:
            ctx_str = str(retrieved_context)

        prompt_text = question + "\n" + ctx_str
        prompt_chars = len(prompt_text)
        estimated_prompt_tokens = round(prompt_chars / 4)

        question_tokens = local_count_tokens(generator_llm, question)
        context_tokens = local_count_tokens(generator_llm, local_extract_text(retrieved_context))
        output_tokens = local_count_tokens(generator_llm, generated_text)

        tokens_per_second = None
        if output_tokens is not None and total_latency > 0:
            tokens_per_second = round(output_tokens / total_latency, 2)

        queue.put({
            "success": True,
            "total_latency": total_latency,
            "prompt_chars": prompt_chars,
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "question_tokens": question_tokens,
            "context_tokens": context_tokens,
            "output_tokens": output_tokens,
            "tokens_per_second": tokens_per_second,
            "generated_text": generated_text
        })
    except Exception as e:
        queue.put({"success": False, "error": str(e)})


def run_single_question(model_key, item, generator_llm):
    q_id = item["id"]
    print(f"\nTesting Q{q_id}: {item['question']}")

    queue = multiprocessing.Queue()
    p = multiprocessing.Process(
        target=_process_target,
        args=(queue, model_key, item, TEMPERATURE, TOP_K, USE_EXPANSION)
    )

    p.start()
    p.join(timeout=QUESTION_TIMEOUT_SECONDS)

    if p.is_alive():
        p.terminate()
        p.join()
        print(f"❌ TIMEOUT / HANG: Model '{model_key}' exceeded {QUESTION_TIMEOUT_SECONDS}s limit on Q{q_id}. Process hard-killed.")
        raise RuntimeError(f"Question timed out after {QUESTION_TIMEOUT_SECONDS} seconds.")

    if queue.empty():
        raise RuntimeError("Process finished but returned no data queue.")

    res = queue.get()
    if not res["success"]:
        raise RuntimeError(res["error"])

    avg_score, letter_grade, reasoning_log = consensus_judge(
        item["question"],
        item.get("expected_answer", ""),
        res["generated_text"],
        item.get("should_have_answer", True)
    )

    print("\nPERFORMANCE")
    print(f"Total latency: {res['total_latency']:.3f} seconds")
    print(f"Prompt characters: {res['prompt_chars']}")
    print(f"Estimated prompt tokens: {res['estimated_prompt_tokens']}")
    print(f"Question tokens: {res['question_tokens']}")
    print(f"Context tokens: {res['context_tokens']}")
    print(f"Output tokens: {res['output_tokens']}")
    print(f"Tokens/second: {res['tokens_per_second']}")
    print(f"Judge consensus: {avg_score}/5 (Grade: {letter_grade})")

    return {
        "model": model_key,
        "question_id": q_id,
        "question": item["question"],
        "should_have_answer": item.get("should_have_answer", True),
        "total_latency_seconds": round(res['total_latency'], 3),
        "ttft_seconds": None,
        "prompt_chars": res['prompt_chars'],
        "estimated_prompt_tokens": res['estimated_prompt_tokens'],
        "question_tokens": res['question_tokens'],
        "retrieved_context_tokens": res['context_tokens'],
        "full_prompt_tokens": None,
        "output_tokens": res['output_tokens'],
        "tokens_per_second": res['tokens_per_second'],
        "consensus_score": avg_score,
        "letter_grade": letter_grade,
        "judge_reasoning": reasoning_log,
        "generated_answer": res['generated_text']
    }


# ============================================================
# 7. MAIN BENCHMARK LOOP
# ============================================================

def run_benchmark():
    results = []
    total_tests = len(GENERATOR_MODELS) * len(TEST_QUESTIONS)

    print("\n" + "=" * 65)
    print("            ENGLISH RAG BENCHMARK")
    print("=" * 65)
    print(f"Generator models: {len(GENERATOR_MODELS)}")
    print(f"Judge models: {len(JUDGE_MODELS)}")
    print(f"Questions: {len(TEST_QUESTIONS)}")
    print(f"Total generator tests: {total_tests}")
    print(f"Timeout per question: {QUESTION_TIMEOUT_SECONDS}s")
    print(f"Cooldown between models: {MODEL_COOLDOWN_SECONDS}s")

    for idx, model_key in enumerate(GENERATOR_MODELS):
        print("\n" + "=" * 65)
        print(f"BENCHMARKING ({idx+1}/{len(GENERATOR_MODELS)}): {model_key}")
        print("=" * 65)
        try:
            generator_llm = _get_llm(
                temperature=TEMPERATURE,
                llm_key=model_key
            )
        except Exception as e:
            print(f"Cannot initialize {model_key}: {e}")
            continue

        for item in TEST_QUESTIONS:
            q_id = item["id"]
            try:
                result = run_single_question(model_key, item, generator_llm)
                results.append(result)
            except Exception as e:
                print(f"ERROR: {model_key}, Q{q_id}: {e}")
                results.append({
                    "model": model_key,
                    "question_id": q_id,
                    "question": item["question"],
                    "should_have_answer": item.get("should_have_answer", True),
                    "total_latency_seconds": None,
                    "ttft_seconds": None,
                    "prompt_chars": None,
                    "estimated_prompt_tokens": None,
                    "question_tokens": None,
                    "retrieved_context_tokens": None,
                    "full_prompt_tokens": None,
                    "output_tokens": None,
                    "tokens_per_second": None,
                    "consensus_score": 1.0,
                    "letter_grade": "F",
                    "judge_reasoning": f"Execution error / Timeout: {str(e)}",
                    "generated_answer": "ERROR"
                })
            save_results(results)

        if idx < len(GENERATOR_MODELS) - 1:
            print(f"\n💤 Cooling down GPU for {MODEL_COOLDOWN_SECONDS} seconds before next model...")
            time.sleep(MODEL_COOLDOWN_SECONDS)

    df = save_results(results)
    if df.empty:
        print("\nNo results were generated.")
        return

    successful = df[df["generated_answer"] != "ERROR"].copy()
    if successful.empty:
        print("\nAll benchmark tests failed.")
        return

    leaderboard = successful.groupby("model").agg(
        avg_consensus_score=("consensus_score", "mean"),
        avg_latency_sec=("total_latency_seconds", "mean"),
        avg_prompt_tokens=("estimated_prompt_tokens", "mean"),
        avg_output_tokens=("output_tokens", "mean"),
        avg_tokens_per_second=("tokens_per_second", "mean"),
        successful_questions=("question_id", "count")
    ).sort_values(by=["avg_consensus_score", "avg_latency_sec"], ascending=[False, True])

    leaderboard = leaderboard.round(3)
    leaderboard.to_csv(LEADERBOARD_FILE, encoding="utf-8-sig")

    generate_markdown_report(df, leaderboard)

    print("\n" + "=" * 75)
    print("            FINAL RAG MODEL LEADERBOARD")
    print("=" * 75)
    print(leaderboard.to_string())
    print("\n" + "=" * 75)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 75)
    print(f"\nDetailed CSV: {RESULTS_FILE}")
    print(f"Summary CSV: {LEADERBOARD_FILE}")
    print(f"Markdown Report: {REPORT_FILE}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_benchmark()