import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from tqdm import tqdm

# ===== 路径 =====
response_json = "/ocean/projects/cis250187p/yqiu11/A3.2/tools/responses/generated_responses.json"
output_dir = "/ocean/projects/cis250187p/yqiu11/A3.2/tools/evaluation"
output_txt = os.path.join(output_dir, "evaluation_results4.txt")
output_json = os.path.join(output_dir, "evaluation_scores4.json")
os.makedirs(output_dir, exist_ok=True)

# ===== 加载 response 数据 =====
with open(response_json) as f:
    data = json.load(f)
print(f"Loaded {len(data)} samples.")

# ===== DEBUG: 只跑前3个 =====
#data = data[:3]
#print(f"DEBUG MODE: only running {len(data)} samples.")

# ===== 加载 Empathy Classifier =====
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

# ===== 加载 Qwen2.5-7B 作为 LLM judge =====
print("Loading Qwen2.5-7B for LLM judge...")
model_name = "Qwen/Qwen2.5-7B-Instruct"
cache_dir = "/ocean/projects/cis250187p/yqiu11/model_cache"

judge_tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
judge_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    cache_dir=cache_dir,
    torch_dtype=torch.float16,
    device_map="auto"
)
judge_model.eval()
print("Model loaded.")

def llm_judge(prompt, max_new_tokens=8):
    messages = [{"role": "user", "content": prompt}]
    text = judge_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = judge_tokenizer(text, return_tensors="pt").to(judge_model.device)
    with torch.no_grad():
        outputs = judge_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=judge_tokenizer.eos_token_id
        )
    response = judge_tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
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
    if raw == "1":
        return 1
    return 0

# ===== 主评估循环 =====
strategies = ["text_only", "audio_only", "naive_fusion"]
scored_data = []
totals = {s: {"empathy": 0, "human_tone": 0, "acknowledge": 0, "count": 0} for s in strategies}

for item in tqdm(data):
    utterance = item["text"]
    audio_emotion = item["audio_emotion"]
    audio_sentiment = item["audio_sentiment"]
    text_emotion = item["text_emotion_pred"]
    text_sentiment = item["text_sentiment_pred"]
    mismatch_type = item["type"]

    print(f"\n{'='*60}")
    print(f"Utterance: {utterance}")
    print(f"Type: {mismatch_type} | Audio: {audio_emotion} | Text pred: {text_emotion}")

    scores = {}
    for strategy in strategies:
        response = item["responses"][strategy]
        print(f"\n  Strategy: {strategy}")
        print(f"  Response: {response[:100]}...")

        empathy = get_empathy_score(response)
        human_tone = get_human_tone_score(utterance, response)
        acknowledge = get_acknowledge_score(utterance, response)

        print(f"  Empathy: {empathy} | Human Tone: {human_tone} | Acknowledge: {acknowledge}")

        scores[strategy] = {
            "empathy": empathy,
            "human_tone": human_tone,
            "acknowledge": acknowledge,
            "response": response
        }

        totals[strategy]["empathy"] += empathy
        totals[strategy]["human_tone"] += human_tone
        totals[strategy]["acknowledge"] += acknowledge
        totals[strategy]["count"] += 1

    scored_data.append({
        "id": item["id"],
        "type": mismatch_type,
        "text": utterance,
        "audio_emotion": audio_emotion,
        "audio_sentiment": audio_sentiment,
        "text_emotion_pred": text_emotion,
        "text_sentiment_pred": text_sentiment,
        "scores": scores
    })

# ===== 保存 JSON =====
with open(output_json, "w") as f:
    json.dump(scored_data, f, indent=2, ensure_ascii=False)
print(f"\nSaved scores JSON to: {output_json}")

# ===== 计算平均分 =====
averages = {}
for s in strategies:
    c = totals[s]["count"]
    averages[s] = {
        "empathy":     round(totals[s]["empathy"] / c, 4) if c > 0 else 0,
        "human_tone":  round(totals[s]["human_tone"] / c, 4) if c > 0 else 0,
        "acknowledge": round(totals[s]["acknowledge"] / c, 4) if c > 0 else 0,
    }

# ===== 写 TXT 报告 =====
lines = []
for item in scored_data:
    lines.append("=" * 80)
    lines.append(f"ID:               {item['id']}")
    lines.append(f"Mismatch Type:    {item['type']}")
    lines.append(f"Utterance:        {item['text']}")
    lines.append(f"Audio Emotion:    {item['audio_emotion']}  ->  Sentiment: {item['audio_sentiment']}")
    lines.append(f"Text Emotion:     {item['text_emotion_pred']}  ->  Sentiment: {item['text_sentiment_pred']}")
    lines.append("")
    for strategy in strategies:
        s = item["scores"][strategy]
        label = strategy.replace("_", " ").upper()
        lines.append(f"  [{label}]")
        lines.append(f"    Response:    {s['response']}")
        lines.append(f"    Empathy:     {s['empathy']}")
        lines.append(f"    Human Tone:  {s['human_tone']} / 5")
        lines.append(f"    Acknowledge: {s['acknowledge']} (0=no, 1=yes)")
        lines.append("")

lines.append("=" * 80)
lines.append("AVERAGE SCORES BY STRATEGY")
lines.append("=" * 80)
lines.append(f"{'Strategy':<20} {'Empathy':>10} {'Human Tone':>12} {'Acknowledge':>13}")
lines.append("-" * 60)
for s in strategies:
    a = averages[s]
    label = s.replace("_", " ").title()
    lines.append(f"{label:<20} {a['empathy']:>10.4f} {a['human_tone']:>12.4f} {a['acknowledge']:>13.4f}")

txt_output = "\n".join(lines)
with open(output_txt, "w") as f:
    f.write(txt_output + "\n")

print(f"Saved evaluation report to: {output_txt}")
print("\n" + "=" * 60)
print("AVERAGE SCORES BY STRATEGY")
print("=" * 60)
print(f"{'Strategy':<20} {'Empathy':>10} {'Human Tone':>12} {'Acknowledge':>13}")
print("-" * 60)
for s in strategies:
    a = averages[s]
    label = s.replace("_", " ").title()
    print(f"{label:<20} {a['empathy']:>10.4f} {a['human_tone']:>12.4f} {a['acknowledge']:>13.4f}")