# -*- coding: utf-8 -*-
import json, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False
d=json.load(open('results.json',encoding='utf-8'))
Ls=[64,128,256,512,1024]; x=np.arange(len(Ls))
fig,ax=plt.subplots(1,2,figsize=(13,5))
def mean_curve(grp, name):
    return [np.mean([grp[name][s][f'acc_L{L}'] for s in grp[name]]) for L in Ls]
# left: exp5 curves
e5=d['exp5']; e5x=d['exp5_ext']
ax[0].plot(x, mean_curve(e5x,'phase_grid16'),'D-',color='#1f77b4',label='相位网格 PE (网格周期16)')
ax[0].plot(x, mean_curve(e5x,'phase_grid64'),'s-',color='#2ca02c',label='相位网格 PE (网格周期64)')
ax[0].plot(x, mean_curve(e5,'rope_b10000'),'o-',color='#d62728',label='RoPE base=10000 (基线)')
ax[0].plot(x, mean_curve(e5,'rope_b1000'),'^-',color='#ff7f0e',label='RoPE base=1000')
ax[0].plot(x, mean_curve(e5,'rope_learn'),'v-',color='#9467bd',label='RoPE 可学习频率')
ax[0].plot(x, mean_curve(e5,'phase_learn'),'P-',color='#8c564b',label='相位嵌入 (频率可学习)')
ax[0].set_xticks(x); ax[0].set_xticklabels([str(l) for l in Ls]); ax[0].set_ylim(0.35,1.02)
ax[0].set_xlabel('测试序列长度（训练固定 64）'); ax[0].set_ylabel('下一符号准确率')
ax[0].set_title('实验5：相位网格 PE 的长度外推（周期8任务）'); ax[0].legend(fontsize=8,loc='lower left'); ax[0].grid(alpha=.25)
# right: final L1024 compare task period 8 vs 7
labels=['相位网格16\n(周期8任务)','相位网格64\n(周期8任务)','RoPE\n(周期8任务)','相位网格64\n(周期7任务)','RoPE\n(周期7任务)']
vals=[np.mean([e5x['phase_grid16'][s]['acc_L1024'] for s in e5x['phase_grid16']]),
      np.mean([e5x['phase_grid64'][s]['acc_L1024'] for s in e5x['phase_grid64']]),
      e5['rope_b10000']['0']['acc_L1024'],
      e5x['taskP7_phase_grid']['0']['acc_L1024'],
      e5x['taskP7_rope']['0']['acc_L1024']]
colors=['#1f77b4','#2ca02c','#d62728','#17becf','#e377c2']
bars=ax[1].bar(range(len(labels)),vals,color=colors,alpha=.85)
ax[1].set_xticks(range(len(labels))); ax[1].set_xticklabels(labels,fontsize=8.5); ax[1].set_ylim(0,1.05)
ax[1].set_ylabel('L=1024 (16倍长度) 准确率'); ax[1].set_title('实验5b：相位网格是否含任务基频决定成败')
for i,v in enumerate(vals): ax[1].text(i,v+0.02,f'{v:.3f}',ha='center',fontsize=9)
ax[1].grid(axis='y',alpha=.25)
plt.tight_layout(); plt.savefig('result3.png',dpi=160); print('saved result3.png')
