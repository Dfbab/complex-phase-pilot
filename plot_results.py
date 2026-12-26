# -*- coding: utf-8 -*-
import json, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']
plt.rcParams['axes.unicode_minus']=False
d=json.load(open('results.json',encoding='utf-8'))
names=list(d['exp1']['0'].keys())
labels=['实数MLP\n(原始 t)','实数MLP\n(相位 cos/sin)','复数MLP\n(相位 z=e^{i2πt})','复数MLP\n(实数 z=t+0i)']
fig,ax=plt.subplots(1,2,figsize=(13,5))
# panel 1 OOD2 log mse
means=[]; stds=[]
for n in names:
    v=[d['exp1'][s][n]['ood2_mse'] for s in d['exp1']]
    means.append(st.mean(v)); stds.append(st.stdev(v))
x=np.arange(len(names))
colors=['#888','#2ca02c','#1f77b4','#d62728']
ax[0].bar(x,means,yerr=stds,capsize=4,color=colors,alpha=.85)
ax[0].set_yscale('log'); ax[0].set_xticks(x); ax[0].set_xticklabels(labels,fontsize=10)
ax[0].set_ylabel('OOD(2个周期后) MSE，对数轴')
ax[0].set_title('实验1：周期外推（越低越好）')
for i,m in enumerate(means):
    ax[0].text(i,m*1.4,f'{m:.4g}',ha='center',fontsize=9)
ax[0].grid(axis='y',alpha=.25)
# panel 2 accuracy vs K
Ks=sorted([int(k) for k in d['exp2']])
a_real=[d['exp2'][str(k)]['real_acc'] for k in Ks]
a_cplx=[d['exp2'][str(k)]['complex_acc'] for k in Ks]
a_small=[d['exp2'][str(k)]['complex_small_acc'] for k in Ks]
ax[1].plot(Ks,a_real,'o-',label='实数 HRR (d=256, 256个实数)',color='#888')
ax[1].plot(Ks,a_small,'s--',label='复数相位 (d=128, 256个实数)',color='#ff7f0e')
ax[1].plot(Ks,a_cplx,'^-',label='复数相位 (d=256, 512个实数)',color='#1f77b4')
ax[1].set_xscale('log',base=2); ax[1].set_ylim(0,1.05)
ax[1].set_xlabel('叠加的记忆对数 K'); ax[1].set_ylabel('检索准确率')
ax[1].set_title('实验2：全息叠加记忆容量')
ax[1].legend(fontsize=9); ax[1].grid(alpha=.25)
plt.tight_layout(); plt.savefig('result.png',dpi=160)
print('saved result.png')
