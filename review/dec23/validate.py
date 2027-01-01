import sys
from pathlib import Path
import re,tempfile,subprocess as sp,zipfile
from concurrent.futures import ThreadPoolExecutor
def call(*args):return sp.check_output(args,text=True)
def raw(p):return call('pdftotext','-layout',p,'-')
def body(t):
 if r'\usepackage[submission]{colm2026_conference}' in t:
  t,tail=t.split(r'\section{Survey of medical sycophancy studies}')
  survey,end=tail.split(r'\end{table}')
  marker=r'\paragraph{What varies across comparisons?}'
  t=t.replace(marker,survey.replace('[htbp]','[t]',1)+r'\end{table}'+marker)+end
  t=t.replace(r'\bibliographystyle{colm2026_conference}','')
  t=t.replace(r'width=0.65\columnwidth',r'width=\columnwidth').replace(r'0.83\columnwidth',r'\columnwidth')
  t=t.replace(r'font=\small, node',r'font=\footnotesize, node').replace(r'{\small[',r'{\scriptsize[')
  t=t.replace(r'\setlength{\tabcolsep}{2pt}',r'\setlength{\tabcolsep}{4pt}',1)
 x=t.split(r'\section{Introduction}')[1]
 x="".join(l for l in x.splitlines(True) if not l.lstrip().startswith("%"))
 return re.sub(r'\\Description\{.*?\}|\\bibliographystyle\{ACM-Reference-Format\}|(?m:^\s*%[^\n]*)|\s+','',x)
def abstract(t):return t.split(r'\begin{abstract}')[1].split(r'\end{abstract}')[0].strip().replace(r'\%','%').replace('{,}',',')
src=Path('SRW/acl_latex.tex').read_text()
assert abstract(src) in Path('SRW/submission_texts.md').read_text()
keys={k for m in re.findall(r'\\cite[pt](?:\[.*?\])?\{([^}]+)\}',src) for k in m.split(',')}
assert len(keys)==23
def verify(z):
 with tempfile.TemporaryDirectory() as td:
  d=Path(td)
  with zipfile.ZipFile(z) as pack:
   assert not pack.testzip()
   pack.extractall(d)
  tex,=d.glob('*.tex')
  t=tex.read_text()
  assert body(t)==body(src) and abstract(t)==abstract(src)
  if (d/'custom.bib').exists():assert set(re.findall(r'@\w+\{(.*?),',(d/'custom.bib').read_text()))==keys
  if (d/'main.bbl').exists():
   for _ in range(4):sp.run(['pdflatex','-halt-on-error','-interaction=batchmode',tex.name],cwd=d,stdout=sp.DEVNULL,check=True)
  else:sp.run(['latexmk','-pdf','-halt-on-error','-interaction=nonstopmode',tex.name],cwd=d,stdout=sp.DEVNULL,check=True)
  logs=tex.with_suffix('.log').read_text(errors='replace')
  assert not re.search(r'Overfull|undefined references|multiply defined|Citation .*undefined|LaTeX Warning:',logs),z
  assert tex.with_suffix('.bbl').read_text().count(r'\bibitem')==23
  pdf=tex.with_suffix('.pdf')
  txt=raw(pdf)
  original=Path('SRW/acl_latex.pdf') if z.parent.name=='SRW' else next(z.parent.glob('*.pdf'))
  assert txt==raw(original) and '??' not in txt
  limit=9 if z.parent.name=='COLM' else 8
  main_pages=''.join(txt.split('\f')[:limit])
  assert 'Ethics Statement' in main_pages and 'clinical use' in main_pages
  assert 'Which verdicts changed?' in txt and '78/76' in txt
  fonts=call('pdffonts',pdf).splitlines()[2:]
  assert all('Type 3' not in x and x.split()[-5]=='yes' for x in fonts)
  if z.parent.name!='arxiv':
   scan=txt+t+call('pdfinfo',pdf)+(d/'custom.bib').read_text()
   assert not re.search('Juli Huang|Jillian Chang|Michael Li|julih|Stanford University|technojules|TheClassicTechno|cs224n|/Users/',scan,re.I)
  else:
   authors = ['Juli Huang', 'Michael Li', 'Jillian Chang']
   assert re.search(r'\s+'.join(authors),txt.split('Abstract',1)[0])
   assert r'\author{' + r' \quad '.join(authors) + ' ' in t
  print(z,'OK',txt.count('\f'),'pages',len(fonts),'embedded fonts')
if __name__=='__main__':
 with ThreadPoolExecutor(4) as e:list(e.map(verify,[z for folder in (['SRW','KDD','COLM'] if '--conferences' in sys.argv else ['SRW','arxiv','KDD','COLM']) for z in Path(folder).glob('Who-Grades*.zip')]))
