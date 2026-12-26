# -*- coding: utf-8 -*-
"""实验7：真实小 LLM（Qwen2.5-0.5B-Instruct + LoRA）上的相位网格嵌入消融
任务同实验3：周期8随机模式（A/B/C/D 可重复），训练长度64，测试64/128/256/512。
对照：base (RoPE) vs base + PhaseGrid64 加法嵌入（32维傅里叶相位基，周期64，含1/8谐波）。
"""
import os, sys, json, math, time, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL = os.environ.get('MODEL_PATH', 'Qwen/Qwen2.5-0.5B-Instruct')
OUT = os.path.dirname(os.path.abspath(__file__))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TOKENS = [32, 33, 34, 35]  # A B C D 各为单 token
PERIOD = 8

class PhaseGrid(nn.Module):
    def __init__(self, d, n_freq=16, period=64):
        super().__init__()
        self.register_buffer('omega', (2*math.pi/period)*torch.arange(n_freq).float())
        self.proj = nn.Linear(2*n_freq, d)
        nn.init.normal_(self.proj.weight, std=0.02); nn.init.zeros_(self.proj.bias)
    def forward(self, T, device, dtype):
        t = torch.arange(T, device=device).float()[:, None]
        ang = t * self.omega[None, :]
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)
        return self.proj(feat).to(dtype)

def make_seq(B, L, g):
    pat = torch.randint(0, 4, (B, PERIOD), generator=g)
    pat = torch.tensor(TOKENS)[pat]  # (B,8) token ids
    off = torch.randint(0, PERIOD, (B, 1), generator=g)
    idx = (torch.arange(L).unsqueeze(0) + off) % PERIOD
    return torch.gather(pat, 1, idx).long()  # (B,L)

def build_model(phase=False, lora_r=8):
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=DEV, attn_implementation='sdpa')
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2*lora_r, lora_dropout=0.05, bias='none',
                                             target_modules=['q_proj','k_proj','v_proj','o_proj'], task_type='CAUSAL_LM'))
    pg = PhaseGrid(model.config.hidden_size, 16, 64).to(DEV) if phase else None
    params = [p for p in model.parameters() if p.requires_grad]
    if pg is not None: params += list(pg.parameters())
    return model, pg, params

def forward_loss(model, pg, ids):
    labels = ids.clone()
    if pg is None:
        out = model(input_ids=ids, labels=labels)
    else:
        emb = model.get_input_embeddings()(ids)
        emb = emb + pg(ids.shape[1], ids.device, emb.dtype)[None]
        out = model(inputs_embeds=emb, labels=labels)
    return out.loss

@torch.no_grad()
def evaluate(model, pg, lengths=(64,128,256,512), n_eval=32, batch=4):
    model.eval(); res = {}
    for L in lengths:
        gt = torch.Generator().manual_seed(9999)
        c = t = 0
        for i in range(0, n_eval, batch):
            seq = make_seq(batch, L+1, gt).to(DEV)
            x, y = seq[:, :-1], seq[:, 1:]
            if pg is None:
                logits = model(input_ids=x).logits
            else:
                emb = model.get_input_embeddings()(x) + pg(L, x.device, torch.bfloat16)[None]
                logits = model(inputs_embeds=emb).logits
            pred = logits.argmax(-1)
            ok = (pred == y)
            c += ok[:, 8:].sum().item(); t += ok[:, 8:].numel()
        res[f'acc_late_L{L}'] = c / t
    model.train(); return res

def run(arm, seed=0, steps=150, batch=8, lr=5e-4, pg_lr=1e-3, log_every=25):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    g = torch.Generator().manual_seed(1000+seed)
    phase = (arm == 'phase_grid64')
    model, pg, params = build_model(phase=phase)
    if pg is not None:
        opt = torch.optim.AdamW([
            {'params':[p for p in model.parameters() if p.requires_grad], 'lr':lr},
            {'params':list(pg.parameters()), 'lr':pg_lr}])
    else:
        opt = torch.optim.AdamW(params, lr=lr)
    t0=time.time(); model.train()
    for step in range(1, steps+1):
        ids = make_seq(batch, 65, g).to(DEV)
        opt.zero_grad(set_to_none=True)
        loss = forward_loss(model, pg, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % log_every == 0:
            print(f'[{arm}] step {step}/{steps} loss {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
    ev = evaluate(model, pg)
    out = {'arm':arm, 'seed':seed, 'steps':steps, 'params_trainable':sum(p.numel() for p in params),
           'final_loss':float(loss.item()), **ev}
    print(f'[RESULT] {arm} s{seed}: ' + ' '.join(f'L{L}={ev[f"acc_late_L{L}"]:.3f}' for L in (64,128,256,512)), flush=True)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--arms', default='base,phase_grid64')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--save', action='store_true')
    a = ap.parse_args()
    arms=a.arms.split(','); seeds=[int(x) for x in a.seeds.split(',')]
    out={}
    for arm in arms:
        for sd in seeds:
            r=run(arm, sd, steps=a.steps)
            out[f'{arm}_s{sd}']=r
            if a.save:
                rp=os.path.join(OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
                res.setdefault('exp7',{}).update(out); json.dump(res,open(rp,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
