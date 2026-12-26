# -*- coding: utf-8 -*-
"""实验4：相位累加任务（模 8 累加）——复数状态空间 vs 实数网络 的长度外推
输入：每步一个增量 token k∈{0..7}；目标：到该步为止的累计和 mod 8。
训练长度 64，测试 64/128/256/512/1024。
"""
import os, json, math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.dirname(os.path.abspath(__file__))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
K = 8

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if DEV=='cuda': torch.cuda.manual_seed_all(s)

def make_batch(B, L, g):
    x = torch.randint(0, K, (B, L), generator=g)
    y = torch.cumsum(x, dim=1) % K
    return x.to(DEV), y.to(DEV)

class RealGRU(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.emb = nn.Embedding(K, 16)
        self.gru = nn.GRU(16, hid, batch_first=True)
        self.head = nn.Linear(hid, K)
        self.mode = 'rec'
    def forward(self, x):
        h, _ = self.gru(self.emb(x)); return self.head(h)

class RealDiag(nn.Module):
    """实数对角线性 RNN：h_t = a*h_{t-1} + x_t W"""
    def __init__(self, d=64):
        super().__init__()
        self.W = nn.Parameter(torch.randn(K, d)*0.1)
        self.a = nn.Parameter(torch.zeros(d))  # sigmoid -> retain
        self.head = nn.Linear(d, K)
    def forward(self, x):
        B,T = x.shape; h = torch.zeros(B, self.W.shape[1], device=x.device)
        a = torch.sigmoid(self.a)
        outs = []
        for t in range(T):
            h = a*h + F.one_hot(x[:,t], K).float() @ self.W
            outs.append(h)
        return self.head(torch.stack(outs, 1))

class ComplexDiagAdd(nn.Module):
    """标准复数对角线性 SSM（加法型）：h_t = λ h_{t-1} + x_t B，λ 单位模复数"""
    def __init__(self, d=32):
        super().__init__()
        self.d = d
        self.theta = nn.Parameter(torch.randn(d)*0.3 + torch.linspace(0, 2*math.pi, d))
        self.Br = nn.Parameter(torch.randn(K, d)*0.1); self.Bi = nn.Parameter(torch.randn(K, d)*0.1)
        self.br = nn.Parameter(torch.zeros(d)); self.bi = nn.Parameter(torch.zeros(d))
        self.head = nn.Linear(2*d, K)
    def forward(self, x):
        B,T = x.shape; d = self.d
        lr_ = torch.cos(self.theta); li_ = torch.sin(self.theta)
        hr = torch.zeros(B, d, device=x.device); hi = torch.zeros(B, d, device=x.device)
        outs = []
        for t in range(T):
            oh = F.one_hot(x[:,t], K).float()
            nhr = lr_*hr - li_*hi + oh @ self.Br + self.br
            nhi = lr_*hi + li_*hr + oh @ self.Bi + self.bi
            hr, hi = nhr, nhi
            outs.append(torch.cat([hr, hi], dim=1))
        return self.head(torch.stack(outs, 1))

class ComplexPhaseMul(nn.Module):
    """复数相位累加器：h_t = h_{t-1} * exp(i θ_token)，|h|=1 精确旋转"""
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(K)*0.5)
        self.head = nn.Linear(2, K)
    def forward(self, x):
        B,T = x.shape
        ctab = torch.cos(self.theta); stab = torch.sin(self.theta)
        hr = torch.ones(B, device=x.device); hi = torch.zeros(B, device=x.device)
        outs = []
        for t in range(T):
            c = ctab[x[:,t]]; s_ = stab[x[:,t]]
            hr, hi = hr*c - hi*s_, hr*s_ + hi*c
            outs.append(torch.stack([hr, hi], 1))
        return self.head(torch.stack(outs, 1))

class RealRot2D(nn.Module):
    """实数 2D 旋转 RNN（与复数相位累加器数学等价，只是写成 2x2 旋转矩阵）"""
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(K)*0.5)
        self.head = nn.Linear(2, K)
    def forward(self, x):
        B,T = x.shape
        v = torch.zeros(B, 2, device=x.device); v[:,0] = 1.0
        outs = []
        for t in range(T):
            ang = self.theta[x[:,t]]  # (B,)
            c = torch.cos(ang); s = torch.sin(ang)
            vx = v[:,0]*c - v[:,1]*s; vy = v[:,0]*s + v[:,1]*c
            v = torch.stack([vx, vy], 1)
            outs.append(v)
        return self.head(torch.stack(outs, 1))

class TinyTF(nn.Module):
    """2层因果 Transformer，d=64，可学习绝对位置（最长64）"""
    def __init__(self, d=64, H=4, ffn=128):
        super().__init__()
        self.d=d; self.H=H
        self.emb = nn.Embedding(K, d); self.pos = nn.Embedding(64, d)
        self.ln1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3*d); self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d); self.fc1 = nn.Linear(d, ffn); self.fc2 = nn.Linear(ffn, d)
        self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, K)
    def forward(self, x):
        B,T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device).clamp(max=63))[None]
        for _ in range(2):
            a = self.ln1(h)
            qkv = self.qkv(a).view(B,T,3,self.H,self.d//self.H).permute(2,0,3,1,4)
            q,k,v = qkv
            att = (q @ k.transpose(-2,-1)) / math.sqrt(self.d//self.H)
            att = att.masked_fill(torch.triu(torch.ones(T,T,device=x.device),1).bool(), float('-inf')).softmax(-1)
            y = (att @ v).transpose(1,2).reshape(B,T,self.d)
            h = h + self.proj(y)
            h = h + self.fc2(F.gelu(self.fc1(self.ln2(h))))
        return self.head(self.ln(h))

def run(seed, name, steps=1500, batch=128, L=64, lr=2e-3):
    set_seed(seed); g = torch.Generator().manual_seed(500+seed)
    model = {'GRU':RealGRU, 'RealDiag':RealDiag, 'ComplexDiagAdd':ComplexDiagAdd,
             'ComplexPhaseMul':ComplexPhaseMul, 'RealRot2D':RealRot2D, 'TinyTF':TinyTF}[name]().to(DEV)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        x,y = make_batch(batch, L, g)
        opt.zero_grad(); logits = model(x); loss = F.cross_entropy(logits.reshape(-1,K), y.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    model.eval(); res = dict(params=nparam)
    for testL in [64,128,256,512,1024]:
        gt = torch.Generator().manual_seed(777)
        c = t = 0
        with torch.no_grad():
            for _ in range(10):
                x,y = make_batch(64, testL, gt)
                ok = model(x).argmax(-1) == y
                c += ok.sum().item(); t += ok.numel()
        res[f'acc_L{testL}'] = c/t
    return res

if __name__ == '__main__':
    t0=time.time()
    names = ['GRU','RealDiag','ComplexDiagAdd','ComplexPhaseMul','RealRot2D','TinyTF']
    out = {}
    for name in names:
        out[name] = {}
        for sd in [0,1,2]:
            r = run(sd, name)
            out[name][str(sd)] = r
            print(f'[Exp4] {name} s{sd}: ' + ' '.join(f'L{L}={r[f"acc_L{L}"]:.3f}' for L in [64,128,256,512,1024]) + f' params={r["params"]}', flush=True)
    rp = os.path.join(OUT,'results.json')
    res = json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
    res['exp4'] = out
    json.dump(res, open(rp,'w',encoding='utf-8'), ensure_ascii=False, indent=1)
    print('DONE', round(time.time()-t0,1),'s')
