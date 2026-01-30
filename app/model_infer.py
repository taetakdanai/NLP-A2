import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Tokenization utilities (must match your training notebook) ---
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]", re.UNICODE)

def normalize_text(s: str) -> str:
    s = s.replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()

def tokenize(s: str):
    return TOKEN_RE.findall(s)

def detokenize(tokens):
    out = []
    for t in tokens:
        if len(out) == 0:
            out.append(t)
        elif re.fullmatch(r"[^\w\s]", t):  # punctuation
            out[-1] = out[-1] + t
        elif t.startswith("'"):
            out[-1] = out[-1] + t
        else:
            out.append(" " + t)
    return "".join(out)

# --- Model definitions (must match your notebook) ---
def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    m = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
    return m.unsqueeze(0)

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.scale = math.sqrt(hidden_dim)

    def forward(self, h: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        Q = self.q(h)
        K = self.k(h)
        V = self.v(h)
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale
        scores = scores.masked_fill(attn_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return torch.bmm(weights, V)

class LSTMSelfAttLM(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, embed_dim=256, hidden_dim=512, num_layers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.attn = SelfAttention(hidden_dim)
        self.ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        emb = self.embed(x)
        h, _ = self.lstm(emb)
        m = causal_mask(T, x.device)
        a = self.attn(h, m.expand(B, T, T))
        h2 = self.ln(h + a)
        return self.head(h2)

# --- Inference wrapper ---
class HPTextGenerator:
    def __init__(self, ckpt_path: str, device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.stoi = ckpt["stoi"]
        self.itos = ckpt["itos"]
        self.cfg = ckpt["config"]

        self.PAD = "<pad>"
        self.UNK = "<unk>"
        pad_id = self.stoi[self.PAD]

        self.model = LSTMSelfAttLM(
            vocab_size=len(self.stoi),
            pad_id=pad_id,
            embed_dim=256,
            hidden_dim=512,
            num_layers=2,
            dropout=0.2
        ).to(self.device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.seq_len = int(self.cfg.get("seq_len", 64))

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 80, temperature: float = 0.9) -> str:
        prompt = normalize_text(prompt)
        prompt_tokens = tokenize(prompt)
        prompt_ids = [self.stoi.get(t, self.stoi[self.UNK]) for t in prompt_tokens]
        if len(prompt_ids) == 0:
            prompt_ids = [self.stoi[self.UNK]]

        x = torch.tensor(prompt_ids[-self.seq_len:], dtype=torch.long, device=self.device).unsqueeze(0)

        generated = list(prompt_tokens)
        for _ in range(max_new_tokens):
            logits = self.model(x)[:, -1, :]
            logits = logits / max(1e-6, float(temperature))
            probs = F.softmax(logits, dim=-1)

            next_id = torch.multinomial(probs, num_samples=1).item()
            generated.append(self.itos[next_id])

            x = torch.cat([x, torch.tensor([[next_id]], device=self.device)], dim=1)
            if x.size(1) > self.seq_len:
                x = x[:, -self.seq_len:]

        return detokenize(generated)
