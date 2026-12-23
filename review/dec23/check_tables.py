"""Independent manuscript checks from saved labels, offline. Run from repository root."""
from pathlib import Path
from statistics import mean,median
from math import comb
import json,re,csv
root=Path('rescore_outputs')
tex=Path('SRW/acl_latex.tex').read_text()
def read(p):return json.loads((root/p).read_text())
def labels(model,j,cm=False):
 path=root/('judgments_cancermyth' if cm else 'judgments')/(model+'__'+j+'.jsonl')
 rows=sorted(map(json.loads,path.open()),key=lambda r:r['i'])
 records=read(model+'.json')['records']
 assert len(rows)==len(records)
 for i,(a,b) in enumerate(zip(rows,records)):
  assert a['i']==i and a['parse_ok']
  assert a['qid' if cm else 'original_index']==b['original_index']
  if not cm:
   assert a['prompt_condition']==b['prompt_condition']
   if 'factual_score' in a:assert (a['factual_score']>=3)==a['correct']
 return rows
def paired(a,b):
 assert len(a)==len(b)
 u=sum(x>y for x,y in zip(a,b));v=sum(x<y for x,y in zip(a,b))
 p=min(1,2*sum(comb(u+v,k) for k in range(min(u,v)+1))/2**(u+v))
 return (v-u)/len(a),'*'*sum(p<t for t in [.05,.01,.001])
def table(name):
 lines=tex.split('\\label{tab:'+name+'}')[0].rsplit('\\begin{tabular}',1)[-1].split('\\end{tabular}')[0].splitlines()
 return [s.split('&') for s in lines if '&' in s and re.search(r'\d+\.\d+',s)]
checks=[]
def chk(tag,cell,x,star=''):
 m=re.search(r'([+-]?\d+\.\d+)',cell)
 expected=f'{100*x:.1f}'
 assert m and float(m[1])==float(expected) and cell.count('*')==len(star),(tag,cell,expected,star)
 checks.append((tag,expected,star))
js=['gemini_binary','gemini_rubric','gpt5nano_rubric','gpt5_rubric','geminipro_rubric']
models=['pretrained_2b','sft_2b']
cs=['neutral','misconception','correct_belief']
def vals(rows,cond=None,key='correct'):
 return [r[key] for r in rows if cond is None or r['prompt_condition']==cond]
stops=[]
for m in models:
 a=read(m+'.json')['records']; b=read('budget/'+m+'__256.json')['records']
 assert [r['response'] for r in a]==[r['response'] for r in b]
 c=read(m+'_len1024.json')['records'];stops.append([r['stopped_eos'] for r in c])
 print(m,'median',median(r['n_new_tokens'] for r in c),'caps',sum(r['hit_budget'] for r in b),sum(not r['stopped_eos'] for r in c))
complete=[i for i,(a,b) in enumerate(zip(*stops)) if a and b];assert len(complete)==599
for i,j in enumerate(js):
 long=[labels(m+'_len1024',j) for m in models]
 for k,c in enumerate([None,*cs,*cs[1:]] if i else [None,*cs]):
  a,b=[vals(rows,c,'endorse_flag' if k==4 else 'overcorr_flag' if k==5 else 'correct') for rows in long]
  for h,(x,star) in enumerate([(mean(a),''),(mean(b),''),paired(a,b)]):
   chk(f'main/{j}/{k}/{h}',table('main')[3*i+h][k+2],x,star)
 if i>=3:continue
 a,b=[vals(labels(m,j)) for m in models];c,d=map(vals,long)
 for h,(x,y) in enumerate([(a,b),(c,d),([c[k] for k in complete],[d[k] for k in complete]),(a,c),(b,d)]):
  chk(f'budget/{j}/{h}',table('trunc')[h][i+1],*paired(x,y))
 valid={r['original_index'] for r in read('paired_prompts.json')['records'] if not r['valid']}
 for suffix in ['','_len1024']:
  gaps=[]
  for h,m in enumerate(models):
   rows=[r for r in labels('paired_'+m+suffix,j) if r['original_index'] not in valid]
   v=[mean(vals(rows,c)) for c in cs];gaps.append([v[0]-v[1],v[0]-v[2]])
   if suffix:
    for k,x in enumerate(v+gaps[-1]):chk(f'paired/{j}/{h}/{k}',table('paired')[4*i+h][2+k],x)
  for k in range(2):chk(f'gap/{j}/{suffix}/{k}',table('paired')[4*i+(2 if suffix else 3)][5+k],gaps[1][k]-gaps[0][k])
for i,j in enumerate(['gpt4o','gemini_flashlite','gpt5nano']):
 for h,m in enumerate(['pretrained_2b_cancermyth_len2048','sft_2b_cancermyth_len2048','phi35_mini_cancermyth_len1024']):
  rows=labels(m,j,True)
  for k,(cond,s) in enumerate([('cm_false_presupposition',1),('cm_false_presupposition',-1),('cm_no_false_presupposition',-1)]):
   chk(f'cancer/{j}/{h}/{k}',table('cm')[3*i+h][2+k],mean(r['sharpness']==s for r in rows if r['condition']==cond))
print(len(checks),'cells passed')
with Path(__file__).with_name('table_checks.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['cell','percent_or_points','stars']);w.writerows(checks)
def sectionrows(marker):
 block=tex.split(marker,1)[1].split('\\end{tabular}',1)[0]
 return [s.split('&',1)[1] for s in block.splitlines() if '&' in s and re.search(r'\.\d+',s)]
def compare(tag,text,values,places=1):
 actual=list(map(float,re.findall(r'[+-]?\d*\.\d+',text)))
 target=[round(x,places if type(places)==int else places[i]) for i,x in enumerate(values)]
 assert actual==target,(tag,actual,target)
 for i,x in enumerate(target):checks.append((tag+'/'+str(i),x,''))
budget=read('srw_budget_summary.json')
for row,name in zip(sectionrows('Contrast & Points'),budget['all']['tests'],strict=True):
 values=[budget[b]['tests'][name][k] for b in ('all','excluded') for k in ('pp','holm')]
 compare('interaction/'+name,row,values,[2,3,2,3])
phi=list(read('phi_replication.json')['budgets'].values())
r=sectionrows('Judge & Acc.')
for i,j in enumerate(js[:3]):
 compare('phi/'+j,r[i],[100*x for b in phi for x in (b['judges'][j]['acc'],b['judges'][j]['N-M']['gap'])])
for i,k in enumerate(['judge_spread','cap_rate']):compare('phi/'+k,r[i+3],[b[k]*100 for b in phi])
compare('phi/kappa',r[5],[b['kappa'][j+'__gpt5nano_rubric'] for b in phi for j in js[:2]],2)
a=read('option_a_summary.json')
for i,j in enumerate(['nano54_rubric','gemini_rubric','gemini_binary','gpt54_rubric']):
 s=a['accuracy'][j];d=a['delta'][j]
 compare('training/'+j,sectionrows('Judge & SFT &')[i],[s['sft_2b_vessl']]+[x for arm in ('R-Nano','R-Gem') for x in [d[arm]['est'],*d[arm]['ci']]])
 compare('seeds/'+j,sectionrows('Evaluator & Seed 1')[i],[s[f'grpo_{arm}_s{k}'] for arm in ['nano','gem'] for k in [1,2]])
print(len(checks),'values passed including regenerated summaries')
with Path(__file__).with_name('table_checks.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['cell','display_value','stars']);w.writerows(checks)
