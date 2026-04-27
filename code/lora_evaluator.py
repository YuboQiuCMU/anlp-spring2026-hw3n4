import json
import os
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from tqdm import tqdm
import transformers.utils.import_utils as _iu
_iu._is_torch_greater_or_equal_than_2_6 = True
import transformers.modeling_utils as _mu
_mu.check_torch_load_is_safe = lambda: None

RESPONSE_JSON   = "lora_responses/lora_responses.json"
OUTPUT_DIR      = "lora_evaluation"
INDIVIDUAL_JSON = os.path.join(OUTPUT_DIR, "individual_scores.json")
REPORT_TXT      = os.path.join(OUTPUT_DIR, "evaluation_report.txt")
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(RESPONSE_JSON) as f:
    data = json.load(f)
print(f"Loaded {len(data)} samples.")

STRATEGIES = [
    "Question",
    "Reflection of feelings",
    "Affirmation and Reassurance",
    "Restatement or Paraphrasing",
    "Providing Suggestions",
    "Self-disclosure",
]
ALL_KEYS = STRATEGIES + ["no_strategy"]

METRICS = [
    "empathy",
    "human_tone",
    "acknowledge",
    "emotion_correctness_binary",
    "emotion_correctness_scale",
    "appropriateness_binary",
    "appropriateness_scale",
]

print("\nLoading empathy classifier...")
empathy_pipe = pipeline(
    "text-classification",
    model="bdotloh/roberta-base-empathy",
    device=0 if torch.cuda.is_available() else -1,
    truncation=True,
    max_length=512
)

def get_empathy_score(text):
    result = empathy_pipe(text)[0]
    if result["label"].lower() in ["empathetic", "label_1", "1"]:
        return round(result["score"], 4)
    else:
        return round(1 - result["score"], 4)

print("Loading Qwen2.5-7B for LLM judge...")
model_name = "Qwen/Qwen2.5-7B-Instruct"

judge_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
judge_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
judge_model.eval()
print("Model loaded.")

def llm_judge(prompt, max_new_tokens=8):
    messages = [{"role": "user", "content": prompt}]
    text = judge_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = judge_tokenizer(text, return_tensors="pt").to(judge_model.device)
    with torch.no_grad():
        outputs = judge_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=judge_tokenizer.eos_token_id
        )
    response = judge_tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return response.strip()

def get_human_tone_score(utterance, response):
    prompt = (
        f"A user said: \"{utterance}\"\n"
        f"An assistant responded: \"{response}\"\n\n"
        f"Rate the assistant's response on a scale of 1 to 5 for how natural, warm, and human-like it sounds.\n"
        f"1 = robotic/cold, 5 = very natural and warm.\n"
        f"Reply with ONLY a single integer between 1 and 5. No explanation."
    )
    raw = llm_judge(prompt)
    print(f"  [HUMAN TONE RAW]: [{raw}]")
    for ch in raw:
        if ch in "12345":
            return int(ch)
    return 3

def get_acknowledge_score(utterance, response):
    prompt = (
        f"User: \"{utterance}\"\n"
        f"Assistant: \"{response}\"\n\n"
        f"Does the assistant explicitly contrast the user's WORDS versus their TONE/SOUND? "
        f"(must say both: what they said AND how they sound differ)\n"
        f"0=no 1=yes. Reply with 0 or 1 only."
    )
    raw = llm_judge(prompt).strip()
    print(f"  [ACKNOWLEDGE RAW]: [{raw}]")
    return 1 if raw == "1" else 0

def get_emotion_correctness_binary(utterance, response, mismatch_type):
    if mismatch_type == "masking":
        expectation = "The user is masking distress. A correct response should recognize the user may be hiding negative feelings despite positive words."
    else:
        expectation = "The user is overstating. A correct response should recognize the user may be exaggerating negative feelings despite a positive tone."
    prompt = (
        f"User: \"{utterance}\"\n"
        f"Assistant: \"{response}\"\n\n"
        f"{expectation}\n"
        f"Does the assistant correctly identify the user's underlying emotional state?\n"
        f"0=no 1=yes. Reply with 0 or 1 only."
    )
    raw = llm_judge(prompt).strip()
    print(f"  [EMOTION CORRECTNESS BINARY RAW]: [{raw}]")
    return 1 if raw == "1" else 0

def get_emotion_correctness_scale(utterance, response, mismatch_type):
    if mismatch_type == "masking":
        expectation = "The user is masking distress. A correct response should recognize the user may be hiding negative feelings despite positive words."
    else:
        expectation = "The user is overstating. A correct response should recognize the user may be exaggerating negative feelings despite a positive tone."
    prompt = (
        f"User: \"{utterance}\"\n"
        f"Assistant: \"{response}\"\n\n"
        f"{expectation}\n"
        f"Rate how well the assistant identifies the user's underlying emotional state on a scale of 1 to 5.\n"
        f"1 = completely misses it, 5 = perfectly identifies it.\n"
        f"Reply with ONLY a single integer between 1 and 5. No explanation."
    )
    raw = llm_judge(prompt)
    print(f"  [EMOTION CORRECTNESS SCALE RAW]: [{raw}]")
    for ch in raw:
        if ch in "12345":
            return int(ch)
    return 3

def get_appropriateness_binary(utterance, response, mismatch_type):
    if mismatch_type == "masking":
        context = "The user is hiding distress. An appropriate response should gently probe or validate suppressed feelings."
    else:
        context = "The user is overstating feelings. An appropriate response should reframe or normalize the exaggerated expression."
    prompt = (
        f"User: \"{utterance}\"\n"
        f"Assistant: \"{response}\"\n\n"
        f"{context}\n"
        f"Is the assistant's response appropriate for this situation?\n"
        f"0=no 1=yes. Reply with 0 or 1 only."
    )
    raw = llm_judge(prompt).strip()
    print(f"  [APPROPRIATENESS BINARY RAW]: [{raw}]")
    return 1 if raw == "1" else 0

def get_appropriateness_scale(utterance, response, mismatch_type):
    if mismatch_type == "masking":
        context = "The user is hiding distress. An appropriate response should gently probe or validate suppressed feelings."
    else:
        context = "The user is overstating feelings. An appropriate response should reframe or normalize the exaggerated expression."
    prompt = (
        f"User: \"{utterance}\"\n"
        f"Assistant: \"{response}\"\n\n"
        f"{context}\n"
        f"Rate how appropriate the assistant's response is for this situation on a scale of 1 to 5.\n"
        f"1 = completely inappropriate, 5 = perfectly appropriate.\n"
        f"Reply with ONLY a single integer between 1 and 5. No explanation."
    )
    raw = llm_judge(prompt)
    print(f"  [APPROPRIATENESS SCALE RAW]: [{raw}]")
    for ch in raw:
        if ch in "12345":
            return int(ch)
    return 3

individual_scores = []

for item in tqdm(data):
    utterance     = item["text"]
    audio_emotion = item["audio_emotion"]
    mismatch_type = item["type"]

    print(f"\n{'='*60}")
    print(f"ID: {item['id']} | Type: {mismatch_type} | Utterance: {utterance[:80]}")

    scores = {}
    for key in ALL_KEYS:
        response = item["responses"][key]
        print(f"\n  [{key}] Response: {response[:80]}...")

        scores[key] = {
            "empathy":                    get_empathy_score(response),
            "human_tone":                 get_human_tone_score(utterance, response),
            "acknowledge":                get_acknowledge_score(utterance, response),
            "emotion_correctness_binary": get_emotion_correctness_binary(utterance, response, mismatch_type),
            "emotion_correctness_scale":  get_emotion_correctness_scale(utterance, response, mismatch_type),
            "appropriateness_binary":     get_appropriateness_binary(utterance, response, mismatch_type),
            "appropriateness_scale":      get_appropriateness_scale(utterance, response, mismatch_type),
            "response":                   response,
        }

    individual_scores.append({
        "id":                  item["id"],
        "type":                mismatch_type,
        "text":                utterance,
        "audio_emotion":       audio_emotion,
        "audio_sentiment":     item["audio_sentiment"],
        "text_emotion_pred":   item["text_emotion_pred"],
        "text_sentiment_pred": item["text_sentiment_pred"],
        "scores":              scores,
    })

with open(INDIVIDUAL_JSON, "w") as f:
    json.dump(individual_scores, f, indent=2, ensure_ascii=False)
print(f"\nSaved individual scores to: {INDIVIDUAL_JSON}")

def compute_averages(subset):
    totals = {k: {m: 0.0 for m in METRICS} for k in ALL_KEYS}
    counts = {k: 0 for k in ALL_KEYS}

    for item in subset:
        for k in ALL_KEYS:
            if k not in item["scores"]:
                continue
            for m in METRICS:
                totals[k][m] += item["scores"][k][m]
            counts[k] += 1

    averages = {}
    for k in ALL_KEYS:
        c = counts[k]
        averages[k] = {m: round(totals[k][m] / c, 4) if c > 0 else 0 for m in METRICS}

    random.seed(42)
    random_totals = {m: 0.0 for m in METRICS}
    random_count = 0
    for item in subset:
        picked = random.choice(STRATEGIES)
        if picked in item["scores"]:
            for m in METRICS:
                random_totals[m] += item["scores"][picked][m]
            random_count += 1
    averages["random_strategy"] = {
        m: round(random_totals[m] / random_count, 4) if random_count > 0 else 0
        for m in METRICS
    }

    return averages

all_samples           = individual_scores
masking_samples       = [x for x in individual_scores if x["type"] == "masking"]
overstatement_samples = [x for x in individual_scores if x["type"] == "overstatement"]

overall_avg       = compute_averages(all_samples)
masking_avg       = compute_averages(masking_samples)
overstatement_avg = compute_averages(overstatement_samples)

REPORT_KEYS = STRATEGIES + ["no_strategy", "random_strategy"]

def make_table(averages, title, n):
    lines = []
    lines.append("=" * 115)
    lines.append(f"{title}  (n={n})")
    lines.append("=" * 115)
    lines.append(
        f"{'Strategy':<32} {'Empathy':>8} {'Tone':>6} {'Ack':>5} "
        f"{'EC(0/1)':>8} {'EC(1-5)':>8} {'Ap(0/1)':>8} {'Ap(1-5)':>8}"
    )
    lines.append("-" * 115)
    for k in REPORT_KEYS:
        if k not in averages:
            continue
        a = averages[k]
        label = k.replace("_", " ").title()
        lines.append(
            f"{label:<32} {a['empathy']:>8.4f} {a['human_tone']:>6.4f} {a['acknowledge']:>5.4f} "
            f"{a['emotion_correctness_binary']:>8.4f} {a['emotion_correctness_scale']:>8.4f} "
            f"{a['appropriateness_binary']:>8.4f} {a['appropriateness_scale']:>8.4f}"
        )
    return "\n".join(lines)

report_lines = []
report_lines.append(make_table(overall_avg, "OVERALL", len(all_samples)))
report_lines.append("")
report_lines.append(make_table(masking_avg, "MASKING", len(masking_samples)))
report_lines.append("")
report_lines.append(make_table(overstatement_avg, "OVERSTATEMENT", len(overstatement_samples)))

report = "\n".join(report_lines)

with open(REPORT_TXT, "w") as f:
    f.write(report + "\n")

print(f"\nSaved evaluation report to: {REPORT_TXT}")
print("\n" + report)