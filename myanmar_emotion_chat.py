#!pip install pyidaungsu openpyxl

import os
import re
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from collections import Counter
import random
import pyidaungsu as pds

# --- 1. GLOBAL SCRIPT DATA ---
SCRIPTS = {
    "en": {
        "initials": ["How do you do. Please tell me your problem.", "Is something troubling you?"],
        "finals": ["Goodbye. It was nice talking to you.", "Your terminal will self-destruct in 5s."],
        "quits": ["bye", "quit", "exit"],
        "pres": {"don't": "dont", "i'm": "i am", "recollect": "remember", "machine": "computer"},
        "posts": {"am": "are", "i": "you", "my": "your", "me": "you", "your": "my"},
        "keywords": [
            [r'(.*) die (.*)', ["Please don't talk like that. Tell me more about your feelings."], 10],
            [r'i need (.*)', ["Why do you need {0}?", "Would it help you to get {0}?"], 5],
            [r'i am (.*)', ["Is it because you are {0} that you came to me?", "How long have you been {0}?"], 5],
            [r'(.*) problem (.*)', ["Tell me more about this problem.", "How does it make you feel?"], 8],
            [r'(.*)', ["Please tell me more.", "I see.", "Can you elaborate?"], 0]
        ]
    },
    "mm": {
        "initials": ["မင်္ဂလာပါ။ ဘာပြဿနာရှိလဲ ပြောပြပါ။", "ဘာများ စိတ်ပူနေပါသလဲ?"],
        "finals": ["ကောင်းပါပြီ။ စကားပြောရတာ ဝမ်းသာပါတယ်။", "နောက်တစ်ခါ ပြန်တွေ့မယ်နော်။"],
        "quits": ["သွားမယ်", "ပြီးပြီ", "exit"],
        "pres": {"မမေ့ဘူး": "မေ့", "ငါ": "ကျွန်တော်"},
        "posts": {"ကျွန်တော်": "မင်း", "ငါ": "မင်း", "ငါ့": "မင်းရဲ့", "မင်း": "ငါ့"},
        "keywords": [
            [r'(.*) သေ (.*)', ["အဲ့လို မပြောပါနဲ့။ သင့်စိတ်ခံစားချက်ကို နောက်ထပ် ပြောပြပါ။"], 10],
            [r'ငါ (.*) လိုတယ်', ["ဘာကြောင့် {0} လိုတာလဲ?", "{0} ရရင် သင့်ကို အကူအညီ ဖြစ်မလား?"], 5],
            [r'ငါ (.*) ဖြစ်နေတယ်', ["ဘာကြောင့် {0} ဖြစ်နေတယ်လို့ ထင်လဲ?", "{0} ဖြစ်နေတဲ့အချိန် ဘယ်လောက်ကြာပြီလဲ?"], 5],
            [r'(.*) ပြဿနာ (.*)', ["ဒီပြဿနာကို နည်းနည်း ပိုပြောပြပါ။", "ဒီကိစ္စကြောင့် သင့်စိတ်ဘယ်လိုဖြစ်လဲ?"], 8],
            [r'(.*)', ["နည်းနည်း ပိုရှင်းပြပါ။", "ဟုတ်ကဲ့ နားလည်ပါတယ်။", "ဆက်ပြောပါ။"], 0]
        ]
    }
}

# --- 2. NEURAL ENGINE COMPONENTS ---
class EmotionDataset(Dataset):
    def __init__(self, texts, labels, word2id, tokenize_fn, max_len=50):
        self.texts = texts
        self.labels = labels
        self.word2id = word2id
        self.max_len = max_len
        self.tokenize_fn = tokenize_fn

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        text = self.tokenize_fn(str(self.texts[idx]))
        seq = [self.word2id.get(w, 1) for w in text][:self.max_len]
        padding = [0] * (self.max_len - len(seq))
        return torch.tensor(seq + padding), torch.tensor(self.labels[idx])

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        return torch.sum(x * weights, dim=1), weights

class EmotionalBiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.attention = Attention(hidden_dim)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        x = self.embedding(x)
        lstm_out, _ = self.lstm(x)
        context, _ = self.attention(lstm_out)
        return self.fc(context)

# --- 3. THE HYBRID CONTROLLER ---
class HybridEliza:
    def __init__(self, lang="en", model_path="eliza_eq.pth"):
        self.lang = lang
        self.script = SCRIPTS[lang]
        self.script["keywords"].sort(key=lambda x: x[2], reverse=True)
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.word2id = {"<PAD>": 0, "<UNK>": 1}
        self.id2label = {0: "Sadness", 1: "Joy", 2: "Love", 3: "Anger", 4: "Fear", 5: "Surprise"}
        self.model = None

    def tokenize(self, text):
        """Language-aware tokenization."""
        text = text.lower().strip()
        if self.lang == "mm":
            return pds.tokenize(text)
        return re.findall(r'\b\w+\b', text)

    def build_vocab(self, texts):
        all_words = []
        for t in texts:
            all_words.extend(self.tokenize(str(t)))
        words = Counter(all_words)
        for i, (w, _) in enumerate(words.most_common(5000), 2):
            self.word2id[w] = i

    def train(self, data_path, epochs=10, lr=0.001, batch_size=32, val_split=0.2):
        df = pd.read_excel(data_path, engine='openpyxl')
        self.build_vocab(df['text'])
        label_col = 'label' if 'label' in df.columns else 'emotions'

        full_dataset = EmotionDataset(df['text'].tolist(), df[label_col].tolist(), self.word2id, self.tokenize)
        val_size = int(len(full_dataset) * val_split)
        train_size = len(full_dataset) - val_size
        train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        self.model = EmotionalBiLSTM(len(self.word2id), 128, 64, 6).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            acc = self.evaluate(val_loader)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {acc:.2%}")

        torch.save({'state': self.model.state_dict(), 'vocab': self.word2id}, self.model_path)

    def evaluate(self, loader):
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                outputs = self.model(x)
                _, predicted = torch.max(outputs.data, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        return correct / total if total > 0 else 0

    def load_model(self):
        if os.path.exists(self.model_path):
            checkpoint = torch.load(self.model_path, map_location=self.device)
            self.word2id = checkpoint['vocab']
            self.model = EmotionalBiLSTM(len(self.word2id), 128, 64, 6).to(self.device)
            self.model.load_state_dict(checkpoint['state'])
            self.model.eval()

    def get_eq(self, text):
        if not self.model: return "Neutral", 0.0
        tokens = [self.word2id.get(w, 1) for w in self.tokenize(text)][:50]
        tokens += [0] * (50 - len(tokens))
        with torch.no_grad():
            output = self.model(torch.tensor([tokens]).to(self.device))
            probs = torch.softmax(output, dim=1)
            idx = torch.argmax(probs).item()
            return self.id2label[idx], probs[0][idx].item()

    def rule_respond(self, text):
        clean_text = text.lower()
        for k, v in self.script["pres"].items():
            clean_text = clean_text.replace(k, v)
        
        for pattern, resps, rank in self.script["keywords"]:
            match = re.search(pattern, clean_text)
            if match:
                resp = random.choice(resps)
                frags = [self.reflect(g) for g in match.groups() if g]
                return resp.format(*frags) if frags else resp
        return "Please continue."

    def reflect(self, fragment):
        tokens = self.tokenize(fragment)
        return " ".join([self.script["posts"].get(w, w) for w in tokens])

if __name__ == "__main__":
    # CONFIGURATION
    LANGUAGE = "mm" 
    MODE = "train" # Change to "train" if you need to retrain
    DATA_PATH = "emotion_myanmar_dataset.xlsx"

    eliza = HybridEliza(lang=LANGUAGE)

    if MODE == "train":
        print(f"[*] Starting training on {DATA_PATH}...")
        eliza.train(DATA_PATH, epochs=10, val_split=0.2)
        print("[+] Training complete.")
    
    eliza.load_model()
    print(f"ELIZA: {random.choice(SCRIPTS[LANGUAGE]['initials'])}")
    
    while True:
        try:
            user_in = input("You: ")
            if user_in.lower() in SCRIPTS[LANGUAGE]["quits"]:
                print(f"ELIZA: {random.choice(SCRIPTS[LANGUAGE]['finals'])}")
                break
            
            # 1. Get Rule-based Response
            resp = eliza.rule_respond(user_in)
            
            # 2. Get Emotional Analysis
            emotion, score = eliza.get_eq(user_in)
            
            # 3. Print combined output
            print(f"ELIZA: {resp}")
            if score > 0.4: # Only show EQ if confidence is decent
                print(f"[EQ Analysis]: I sense you are feeling {emotion} ({score:.2%})")
                
        except KeyboardInterrupt:
            break
			