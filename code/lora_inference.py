import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

BASE_MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
LORA_PATH       = "/ocean/projects/cis250187p/yqiu11/A3.2/lora_output2"
TEST_JSON       = "mismatched/mismatch_test.json"
TRAIN_JSON      = "mismatched/mismatch_train.json"
OUTPUT_DIR      = "lora_responses"
OUTPUT_FILE     = os.path.join(OUTPUT_DIR, "lora_responses.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)

STRATEGIES = [
    "Question",
    "Reflection of feelings",
    "Affirmation and Reassurance",
    "Restatement or Paraphrasing",
    "Providing Suggestions",
    "Self-disclosure",
]

with open(TEST_JSON) as f:
    test_data = json.load(f)

with open(TRAIN_JSON) as f:
    train_data = json.load(f)

train_masking = [x for x in train_data if x["type"] == "masking"]
all_data = test_data + train_masking

print(f"Test samples: {len(test_data)}")
print(f"Train masking samples: {len(train_masking)}")
print(f"Total: {len(all_data)}")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()
print("Model loaded.")

def make_strategy_prompt(utterance, audio_emotion, mismatch_type, strategy):
    if mismatch_type == "masking":
        mismatch_desc = (
            f"There is an emotional mismatch: the user's words seem neutral or positive, "
            f"but their voice sounds {audio_emotion}, suggesting they may be hiding or downplaying their true feelings."
        )
    else:
        mismatch_desc = (
            f"There is an emotional mismatch: the user's words seem more intense or negative, "
            f"but their voice sounds {audio_emotion}, suggesting they may be exaggerating or overstating their feelings."
        )

    return (
        f"A user said: \"{utterance}\"\n"
        f"The user's voice sounds {audio_emotion}.\n"
        f"{mismatch_desc}\n"
        f"Please respond to the user using the following strategy: {strategy}\n"
        f"Acknowledge this mismatch gently and respond empathetically as an emotional support assistant."
    )

def make_no_strategy_prompt(utterance, audio_emotion, mismatch_type):
    if mismatch_type == "masking":
        mismatch_desc = (
            f"There is an emotional mismatch: the user's words seem neutral or positive, "
            f"but their voice sounds {audio_emotion}, suggesting they may be hiding or downplaying their true feelings."
        )
    else:
        mismatch_desc = (
            f"There is an emotional mismatch: the user's words seem more intense or negative, "
            f"but their voice sounds {audio_emotion}, suggesting they may be exaggerating or overstating their feelings."
        )

    return (
        f"A user said: \"{utterance}\"\n"
        f"The user's voice sounds {audio_emotion}.\n"
        f"{mismatch_desc}\n"
        f"Acknowledge this mismatch gently and respond empathetically as an emotional support assistant."
    )

def generate(prompt, max_new_tokens=150):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )
    return response.strip()

results = []

for item in tqdm(all_data, desc="Generating responses"):
    utterance     = item["text"]
    audio_emotion = item["audio_emotion"]
    mismatch_type = item["type"]

    strategy_responses = {}
    for strategy in STRATEGIES:
        prompt = make_strategy_prompt(utterance, audio_emotion, mismatch_type, strategy)
        strategy_responses[strategy] = generate(prompt)

    no_strategy_prompt = make_no_strategy_prompt(utterance, audio_emotion, mismatch_type)
    no_strategy_response = generate(no_strategy_prompt)

    results.append({
        "id":                 item["id"],
        "type":               mismatch_type,
        "text":               utterance,
        "audio_emotion":      audio_emotion,
        "audio_sentiment":    item["audio_sentiment"],
        "text_emotion_pred":  item["text_emotion_pred"],
        "text_sentiment_pred": item["text_sentiment_pred"],
        "responses": {
            **strategy_responses,
            "no_strategy": no_strategy_response,
        }
    })

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nSaved {len(results)} samples to {OUTPUT_FILE}")
print(f"Each sample has {len(STRATEGIES) + 1} responses: {STRATEGIES + ['no_strategy']}")