import pandas as pd
import json
import os
from transformers import pipeline
from tqdm import tqdm
import torch

input_path = "Dataset/MELD/data/MELD/train_sent_emo.csv"
output_dir = "mismatched"
output_json_path = os.path.join(output_dir, "mismatch_train.json")
output_txt_path = os.path.join(output_dir, "mismatch_train_summary.txt")

os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(input_path)
df = df.reset_index(drop=True)

if torch.cuda.is_available():
    device = 0
    print("Using GPU")
else:
    device = -1
    print("Using CPU")

classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=1,
    device=device,
    truncation=True,
    max_length=512
)

def map_emotion_to_sentiment(emotion):
    if emotion in ["sadness", "anger", "fear", "disgust"]:
        return "negative"
    elif emotion in ["joy"]:
        return "positive"
    else:
        return None  

def get_mismatch_type(text_sentiment, audio_sentiment):
    if text_sentiment == "positive" and audio_sentiment == "negative":
        return "masking"
    elif text_sentiment == "negative" and audio_sentiment == "positive":
        return "overstatement"
    else:
        return None

texts = df["Utterance"].tolist()

print("Running text classifier...")
results = classifier(texts, batch_size=64)

mismatch_data = []
type_count = {
    "masking": 0,
    "overstatement": 0
}

for i in tqdm(range(len(df))):
    row = df.iloc[i]

    audio_emotion = str(row["Emotion"]).lower().strip()
    audio_sentiment = map_emotion_to_sentiment(audio_emotion)
    if audio_sentiment is None:
        continue  

    text_emotion = results[i][0]["label"].lower()
    text_sentiment = map_emotion_to_sentiment(text_emotion)
    if text_sentiment is None:
        continue 

    if text_sentiment == audio_sentiment:
        continue 

    mismatch_type = get_mismatch_type(text_sentiment, audio_sentiment)
    if mismatch_type is None:
        continue

    type_count[mismatch_type] += 1
    mismatch_data.append({
        "id": i,
        "sr_no": int(row["Sr No."]) if "Sr No." in df.columns else i,
        "dialogue_id": int(row["Dialogue_ID"]),
        "utterance_id": int(row["Utterance_ID"]),
        "text": row["Utterance"],
        "speaker": row["Speaker"],
        "audio_emotion": audio_emotion,
        "audio_sentiment": audio_sentiment,
        "text_emotion_pred": text_emotion,
        "text_sentiment_pred": text_sentiment,
        "type": mismatch_type
    })

with open(output_json_path, "w") as f:
    json.dump(mismatch_data, f, indent=2, ensure_ascii=False)

print(f"Saved JSON to: {output_json_path}")

total = len(df)
n_mismatch = len(mismatch_data)
mismatch_rate = n_mismatch / total * 100 if total > 0 else 0

lines = [
    "===== Mismatch Analysis Summary =====",
    f"Total samples:     {total}",
    f"Mismatch samples:  {n_mismatch}  ({mismatch_rate:.1f}% of total)",
    "",
    "----- Mismatch Type Breakdown -----",
    f"  masking      : {type_count['masking']}  (text=positive, audio=negative)",
    f"  overstatement: {type_count['overstatement']}  (text=negative, audio=positive)",
    "",
    "----- Definitions -----",
    "  masking      : speaker uses positive words but audio conveys negative emotion",
    "  overstatement: speaker uses negative words but audio conveys positive emotion",
    "",
    f"JSON output:     {output_json_path}",
    f"Summary output:  {output_txt_path}",
]

summary_text = "\n".join(lines)
print("\n" + summary_text)

with open(output_txt_path, "w") as f:
    f.write(summary_text + "\n")

print(f"Saved summary to: {output_txt_path}")