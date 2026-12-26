# -*- coding: utf-8 -*-
import json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False
d=json.load(open('results.json',encoding='utf-8'))
fig,ax=plt.subplots(1,2,figsize=(13,5))
# exp8 per-period L1024 mean over 2 seeds
e8=d['exp8']; Ps=[5,6,7,8,10,12]; x=np.arange(len(Ps)); w=0.2
for i,(arm,label,c) in enumerate([('phase_grid120','相位网格120 (缺1/7)','#1f77b4'),('phase_grid840','相位网格840 (含全部)','#2ca02c'),('rope','RoPE','#d62728'),('sin_abs','正弦绝对','#ff7f0e')]):
    vals=[np.mean([e8[arm][s]['per_L1024'][str(p)] for s in e8[arm]]) for p in Ps]
    ax[0].bar(x+(i-1.5)*w,vals,width=w,label=label,color=c,alpha=.85)
ax[0].set_xticks(x); ax[0].set_xticklabels([str(p) for p in Ps]); ax[0].set_ylim(0,1)
ax[0].set_xlabel('任务周期 P'); ax[0].set_ylabel('L=1024 准确率'); ax[0].set_title('实验8：未知/混合周期（含7）逐周期外推')
ax[0].legend(fontsize=8); ax[0].grid(axis='y',alpha=.25)
# exp9 bars L512
e9=d['exp9']; names=list(e9.keys())
labels={'base_s0':'base RoPE\n150步','phase_grid120_s0':'相位网格120\n400步','phase_grid840_s0':'相位网格840\n150步'}
vals=[e9[k]['acc_late_L512'] for k in names]
ax[1].bar(range(len(names)),vals,color=['#2ca02c','#1f77b4','#7f7f7f'][:len(names)],alpha=.85)
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels([labels.get(k,k) for k in names],fontsize=9)
ax[1].set_ylim(0,1.05); ax[1].set_ylabel('L=512 late-position 准确率')
ax[1].set_title('实验9：Qwen2.5-0.5B 混合周期消融')
for i,v in enumerate(vals): ax[1].text(i,v+0.02,f'{v:.3f}',ha='center')
ax[1].grid(axis='y',alpha=.25)
plt.tight_layout(); plt.savefig('result4.png',dpi=160); print('saved')
