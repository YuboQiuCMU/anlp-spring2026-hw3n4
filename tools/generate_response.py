import json
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tqdm import tqdm

# ===== 路径 =====
test_json = "/ocean/projects/cis250187p/yqiu11/A3.2/tools/mismatched/mismatch_test.json"
train_json = "/ocean/projects/cis250187p/yqiu11/A3.2/tools/mismatched/mismatch_train.json"
output_dir = "/ocean/projects/cis250187p/yqiu11/A3.2/tools/responses"
os.makedirs(output_dir, exist_ok=True)

# ===== 加载数据 =====
with open(test_json) as f:
    test_data = json.load(f)

with open(train_json) as f:
    train_data = json.load(f)

# test: masking + overstatement 全要
# train: 只要 masking
train_masking = [x for x in train_data if x["type"] == "masking"]

all_data = test_data + train_masking
print(f"Test samples: {len(test_data)}")
print(f"Train masking samples: {len(train_masking)}")
print(f"Total: {len(all_data)}")

# ===== 加载模型 =====
model_name = "Qwen/Qwen2.5-7B-Instruct"
cache_dir = "/ocean/projects/cis250187p/yqiu11/model_cache"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    cache_dir=cache_dir,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()

# ===== 生成函数 =====
def generate(prompt, max_new_tokens=150):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return response.strip()

# ===== Prompt 构造 =====
def make_text_only_prompt(utterance):
    return (
        f"A user said: \"{utterance}\"\n"
        f"Respond empathetically as an emotional support assistant."
    )

def make_audio_only_prompt(utterance, audio_emotion):
    return (
        f"A user said: \"{utterance}\"\n"
        f"The user's voice sounds {audio_emotion}.\n"
        f"Respond based on how the user sounds, not just what they said."
    )

def make_naive_fusion_prompt(utterance, audio_emotion):
    return (
        f"A user said: \"{utterance}\"\n"
        f"The user's voice sounds {audio_emotion}.\n"
        f"Respond empathetically as an emotional support assistant."
    )

# ===== 主循环 =====
results = []

for item in tqdm(all_data):
    utterance = item["text"]
    audio_emotion = item["audio_emotion"]
    mismatch_type = item["type"]

    text_only_resp = generate(make_text_only_prompt(utterance))
    audio_only_resp = generate(make_audio_only_prompt(utterance, audio_emotion))
    naive_fusion_resp = generate(make_naive_fusion_prompt(utterance, audio_emotion))

    results.append({
        "id": item["id"],
        "type": mismatch_type,
        "text": utterance,
        "audio_emotion": audio_emotion,
        "audio_sentiment": item["audio_sentiment"],
        "text_emotion_pred": item["text_emotion_pred"],
        "text_sentiment_pred": item["text_sentiment_pred"],
        "responses": {
            "text_only": text_only_resp,
            "audio_only": audio_only_resp,
            "naive_fusion": naive_fusion_resp
        }
    })

# ===== 保存 =====
output_path = os.path.join(output_dir, "generated_responses.json")
with open(output_path, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nSaved {len(results)} samples to {output_path}")