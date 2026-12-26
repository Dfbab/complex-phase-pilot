# -*- coding: utf-8 -*-
"""实验9：Qwen2.5-0.5B + LoRA 上的混合周期（含7）消融：base RoPE vs PhaseGrid120/840"""
import os, sys, json, math, time, random, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp8_unknown_period as e8
import exp7_llm_phase as e7
from exp7_llm_phase import PhaseGrid, build_model, MODEL, OUT, DEV, TOKENS

PERIODS = [5,6,7,8,10,12]
MAXP = max(PERIODS)

def make_seq_mixed(B, L, g):
    pi = torch.randint(0, len(PERIODS), (B,), generator=g)
    P = torch.tensor(PERIODS)[pi]
    pat = torch.randint(0, 4, (B, MAXP), generator=g)
    pat = torch.tensor(TOKENS)[pat]
    off = torch.randint(0, MAXP, (B,), generator=g) % P
    t = torch.arange(L).unsqueeze(0)
    idx = (t + off.unsqueeze(1)) % P.unsqueeze(1)
    return torch.gather(pat, 1, idx).long(), P

def build(arm, lora_r=8):
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=DEV, attn_implementation='sdpa')
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2*lora_r, lora_dropout=0.05, bias='none',
                                             target_modules=['q_proj','k_proj','v_proj','o_proj'], task_type='CAUSAL_LM'))
    pg = None
    if arm == 'phase_grid120': pg = PhaseGrid(model.config.hidden_size, 32, 120).to(DEV)
    elif arm == 'phase_grid840': pg = PhaseGrid(model.config.hidden_size, 169, 840).to(DEV)
    params = [p for p in model.parameters() if p.requires_grad] + (list(pg.parameters()) if pg is not None else [])
    return model, pg, params

def forward_loss(model, pg, ids):
    if pg is None: return model(input_ids=ids, labels=ids).loss
    emb = model.get_input_embeddings()(ids) + pg(ids.shape[1], ids.device, torch.bfloat16)[None]
    return model(inputs_embeds=emb, labels=ids).loss

@torch.no_grad()
def evaluate(model, pg, lengths=(64,128,256,512), n_eval=24, batch=4):
    model.eval(); res={}
    for L in lengths:
        gt=torch.Generator().manual_seed(9999); c=t=0; per={p:[0,0] for p in PERIODS}
        for i in range(0,n_eval,batch):
            seq,P=make_seq_mixed(batch,L+1,gt); seq=seq.to(DEV); P=P.to(DEV); x,y=seq[:,:-1],seq[:,1:]
            if pg is None: logits=model(input_ids=x).logits
            else:
                emb=model.get_input_embeddings()(x)+pg(L,x.device,torch.bfloat16)[None]
                logits=model(inputs_embeds=emb).logits
            ok=(logits.argmax(-1)==y)
            # late positions >= MAXP
            ob=ok[:,MAXP:]; c+=ob.sum().item(); t+=ob.numel()
            for p in PERIODS:
                m=(P==p)[:,None].expand_as(ok); per[p][0]+=ok[m].sum().item(); per[p][1]+=m.sum().item()
            c2=0
        res[f'acc_late_L{L}']=c/t
        res[f'per_L{L}']={str(p): per[p][0]/per[p][1] for p in PERIODS}
    model.train(); return res

def run(arm, seed=0, steps=150, batch=8, lr=5e-4, pg_lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    g=torch.Generator().manual_seed(3000+seed)
    model,pg,params=build(arm)
    if pg is None: opt=torch.optim.AdamW(params,lr=lr)
    else: opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':lr},{'params':list(pg.parameters()),'lr':pg_lr}])
    t0=time.time(); model.train()
    for step in range(1,steps+1):
        ids,_=make_seq_mixed(batch,65,g); ids=ids.to(DEV)
        opt.zero_grad(set_to_none=True); loss=forward_loss(model,pg,ids); loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
        if step%50==0: print(f'[{arm}] step{step} loss {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
    ev=evaluate(model,pg)
    out={'arm':arm,'seed':seed,'steps':steps,'final_loss':float(loss.item()),**ev}
    print(f'[RESULT] {arm} s{seed}: '+' '.join(f'L{L}={ev[f"acc_late_L{L}"]:.3f}' for L in (64,128,256,512)), flush=True)
    print('   per L512:',{k:round(v,3) for k,v in ev['per_L512'].items()}, flush=True)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=150); ap.add_argument('--arms',default='base,phase_grid120,phase_grid840'); ap.add_argument('--seeds',default='0'); ap.add_argument('--save',action='store_true'); a=ap.parse_args()
    out={}
    for arm in a.arms.split(','):
        for sd in [int(x) for x in a.seeds.split(',')]:
            r=run(arm,sd,steps=a.steps); out[f'{arm}_s{sd}']=r
            if a.save:
                rp=os.path.join(OUT,'results.json'); res=json.load(open(rp,encoding='utf-8')) if os.path.exists(rp) else {}
                res.setdefault('exp9',{}).update(out); json.dump(res,open(rp,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
