import json
import random

ESCONV_PATH = "/ocean/projects/cis250187p/yqiu11/A3.2/Dataset/esconv/ESConv.json"
OUTPUT_PATH = "/ocean/projects/cis250187p/yqiu11/A3.2/Dataset/esconv/esconv_train.json"

with open(ESCONV_PATH) as f:
    data = json.load(f)

samples = []

for conv in data:
    dialog = conv["dialog"]

    for i, turn in enumerate(dialog):
        if turn["speaker"] != "supporter":
            continue
        if "strategy" not in turn.get("annotation", {}):
            continue

        strategy = turn["annotation"]["strategy"]
        response = turn["content"].strip()

        if not response:
            continue

        history_turns = dialog[max(0, i - 6):i]
        history_lines = []
        for h in history_turns:
            speaker = "User" if h["speaker"] == "seeker" else "Supporter"
            content = h["content"].strip()
            if content:
                history_lines.append(f"{speaker}: {content}")

        history_str = "\n".join(history_lines)

        if history_str:
            user_content = (
                f"Conversation history:\n{history_str}\n\n"
                f"Please respond to the user using the following strategy: {strategy}\n"
                f"Respond naturally and empathetically."
            )
        else:
            user_content = (
                f"Please respond to the user using the following strategy: {strategy}\n"
                f"Respond naturally and empathetically."
            )

        text = (
            f"<|im_start|>system\n"
            f"You are an empathetic emotional support assistant.<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n{response}<|im_end|>"
        )

        samples.append({"text": text, "strategy": strategy})

random.seed(42)
random.shuffle(samples)

with open(OUTPUT_PATH, "w") as f:
    json.dump(samples, f, indent=2, ensure_ascii=False)

print(f"总共生成 {len(samples)} 条训练样本")

strategy_counts = {}
for s in samples:
    strategy = s["strategy"]
    if strategy not in strategy_counts:
        strategy_counts[strategy] = 0
    strategy_counts[strategy] += 1

print("\n各 strategy 样本数：")
for strategy, count in sorted(strategy_counts.items()):
    print(f"  {strategy}: {count}")