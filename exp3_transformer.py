# -*- coding: utf-8 -*-
"""实验3：小 Transformer 上的位置/相位编码 vs 长度外推
任务：in-context 周期序列续写。每例随机取 8 个不同符号组成一个随机环，重复排列；
模型只能靠上下文推断环并向下一符号外推。训练序列长 64，测试长 64/128/256/512。
变体：无位置编码 / 可学习绝对位置 / 正弦绝对位置 / RoPE(复数旋转)。
"""
import os, json, math, random, time, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.dirname(os.path.abspath(__file__))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
VOCAB = 32
PERIOD = 8

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if DEV == 'cuda': torch.cuda.manual_seed_all(s)

def make_batch(B, L, g):
    # 每例随机生成长度 8 的周期模式（符号 0..3，允许重复），重复排列；
    # 重复符号让“只靠内容找上一个同符号”失效，必须真正跟踪位置相位。
    pat = torch.randint(0, 4, (B, PERIOD), generator=g)
    off = torch.randint(0, PERIOD, (B, 1), generator=g)
    idx = (torch.arange(L).unsqueeze(0) + off) % PERIOD
    seq = torch.gather(pat, 1, idx)
    return seq

def rope(x, pos, base=10000.0):
    # x: (B,H,T,D); pos: (T,)
    B,H,T,D = x.shape
    half = D//2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device).float() / half))
    ang = pos.float()[:, None] * freqs[None, :]  # (T, half)
    cos = ang.cos()[None, None]; sin = ang.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)

def sinusoidal_pe(L, d, device):
    pe = torch.zeros(L, d, device=device)
    pos = torch.arange(L, device=device).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0)/d))
    pe[:, 0::2] = torch.sin(pos*div); pe[:, 1::2] = torch.cos(pos*div)
    return pe

class Block(nn.Module):
    def __init__(self, d, H, ffn):
        super().__init__()
        self.H = H; self.d = d
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d); self.proj = nn.Linear(d, d)
        self.fc1 = nn.Linear(d, ffn); self.fc2 = nn.Linear(ffn, d)
    def forward(self, x, pe_mode, pos):
        B,T,D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B,T,3,self.H,D//self.H).permute(2,0,3,1,4)  # 3,B,H,T,dh
        q,k,v = qkv[0], qkv[1], qkv[2]
        if pe_mode == 'rope':
            q = rope(q, pos); k = rope(k, pos)
        att = (q @ k.transpose(-2,-1)) / math.sqrt(D//self.H)
        mask = torch.triu(torch.ones(T,T,device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float('-inf'))
        att = att.softmax(dim=-1)
        y = (att @ v).transpose(1,2).reshape(B,T,D)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

class TinyGPT(nn.Module):
    def __init__(self, pe_mode='learned', d=128, layers=2, H=4, ffn=256, max_len=1024):
        super().__init__()
        self.pe_mode = pe_mode; self.d = d
        self.emb = nn.Embedding(VOCAB, d)
        if pe_mode == 'learned':
            self.pos_emb = nn.Embedding(128, d)  # trained only up to L=64
        self.blocks = nn.ModuleList([Block(d,H,ffn) for _ in range(layers)])
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, VOCAB)
    def forward(self, x):
        B,T = x.shape
        h = self.emb(x)
        if self.pe_mode == 'learned':
            pos = torch.arange(T, device=x.device).clamp(max=127)
            h = h + self.pos_emb(pos)[None]
        elif self.pe_mode == 'sin':
            h = h + sinusoidal_pe(T, self.d, x.device)[None]
        h = h * math.sqrt(self.d)
        pos = torch.arange(T, device=x.device)
        for blk in self.blocks:
            h = blk(h, self.pe_mode, pos)
        return self.head(self.ln(h))

def run(seed, pe_mode, steps=1500, batch=64, L=64, lr=1e-3):
    set_seed(seed)
    g = torch.Generator().manual_seed(1000+seed)
    model = TinyGPT(pe_mode).to(DEV)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        seq = make_batch(batch, L+1, g).to(DEV)
        x, y = seq[:, :-1], seq[:, 1:]
        opt.zero_grad(); logits = model(x); loss = F.cross_entropy(logits.reshape(-1,VOCAB), y.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    model.eval()
    res = dict(params=nparam)
    for testL in [64, 128, 256, 512]:
        gtest = torch.Generator().manual_seed(9999)
        correct = 0; total = 0; c_late = 0; t_late = 0
        with torch.no_grad():
            for _ in range(30):
                seq = make_batch(64, testL+1, gtest).to(DEV)
                x, y = seq[:, :-1], seq[:, 1:]
                pred = model(x).argmax(-1)
                ok = (pred == y)
                correct += ok[:, :].sum().item(); total += ok.numel()
                c_late += ok[:, 8:].sum().item(); t_late += ok[:, 8:].numel()
        res[f'acc_L{testL}'] = correct / total
        res[f'acc_late_L{testL}'] = c_late / t_late
    return res

if __name__ == '__main__':
    t0 = time.time()
    modes = ['none', 'learned', 'sin', 'rope']
    seeds = [0,1,2]
    out = {}
    for mode in modes:
        out[mode] = {}
        for sd in seeds:
            r = run(sd, mode)
            out[mode][str(sd)] = r
            print(f'[Exp3] {mode} seed{sd}: L64={r["acc_L64"]:.3f} L128={r["acc_L128"]:.3f} L256={r["acc_L256"]:.3f} L512={r["acc_L512"]:.3f} params={r["params"]}', flush=True)
    rp = os.path.join(OUT, 'results.json')
    res = json.load(open(rp, encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp3'] = out
    json.dump(res, open(rp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('DONE', round(time.time()-t0,1), 's')
