"""Build the manuscript editions from SRW/acl_latex.tex. Run at the repository root."""
import sys
from pathlib import Path
import shutil, subprocess, re, zipfile, tempfile
from concurrent.futures import ThreadPoolExecutor
s=Path('SRW')
t=(s/'acl_latex.tex').read_text()
clean='\n'.join(x for x in t.splitlines() if not x.lstrip().startswith('%'))+'\n'
pre=clean.replace('[review]{acl}','[preprint]{acl}').replace('Anonymous submission',r'Juli Huang \quad Michael Li \quad Jillian Chang \\ Stanford University')
acm=r"""\documentclass[sigconf,anonymous,review]{acmart}
\setcopyright{none}

\acmConference[KDD 2027]{KDD 2027}{August 1--5, 2027}{San Jose, CA, USA}
\acmYear{2027}
\acmDOI{}
\acmISBN{}
\usepackage{multirow}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,calc}
\begin{document}
\title[Who Grades the Answer?]{"""+clean.split(r'\title{')[1].split('}')[0].replace(r'\\in',' in')+'}\n'+clean[clean.index(r'\begin{abstract}'):]
acm=acm.replace(r'\end{abstract}',r'''\end{abstract}
\ccsdesc[500]{Computing methodologies~Natural language processing}
\ccsdesc[300]{Computing methodologies~Machine learning}
\keywords{medical question answering, sycophancy, language model evaluation}
\maketitle''').replace(r'\bibliography{custom}',r'''\bibliographystyle{ACM-Reference-Format}
\bibliography{custom}''')
for key,desc in [('judges','The two Flash-Lite configurations accept more answers than the other graders for both Qwen checkpoints.'),('pipeline','MedQuAD training and evaluation splits lead to three paired prompt conditions. Cancer-Myth is evaluated separately. Human review is planned for both datasets.'),('cm','Each of the three graders credits fewer corrections after fine-tuning. Phi is shown for comparison.')]:
 acm=acm.replace(r'\label{fig:'+key+'}',r'\Description{'+desc+'}\n'+r'\label{fig:'+key+'}')
# Avoid a final-column overflow in the ACM review layout.
acm=acm.replace(r'\begin{document}',r'\AtEndDocument{\nobalance}'+'\n'+r'\begin{document}')
colm=r'''\documentclass{article}
\usepackage[submission]{colm2026_conference}
\usepackage{microtype,hyperref,url,booktabs,lineno}
\usepackage{graphicx,amsmath,amssymb,multirow,xcolor,tikz}
\usetikzlibrary{positioning,arrows.meta,calc}
\definecolor{darkblue}{rgb}{0,0,0.5}
\hypersetup{colorlinks=true,citecolor=darkblue,linkcolor=darkblue,urlcolor=darkblue}
''' + clean[clean.index(r'\newcommand{\acc}'):]
colm=colm.replace(r'\maketitle',r'\ifcolmsubmission\linenumbers\fi'+'\n'+r'\maketitle')
colm=colm.replace(r'\bibliography{custom}',r'\bibliography{custom}'+'\n'+r'\bibliographystyle{colm2026_conference}')
colm=colm.replace(r'width=\columnwidth',r'width=0.65\columnwidth').replace(r'\resizebox{\columnwidth}',r'\resizebox{0.83\columnwidth}')
colm=colm.replace(r'\scriptsize',r'\small').replace(r'\footnotesize',r'\small')
colm=colm.replace(r'\setlength{\tabcolsep}{4pt}',r'\setlength{\tabcolsep}{2pt}')
# The one-column layout places the background survey in its own appendix.
start=colm.index(r'\begin{table}[t]')
end=colm.index(r'\end{table}',start)+len(r'\end{table}')
survey=colm[start:end].replace('[t]','[htbp]',1)
colm=colm[:start]+colm[end:]
colm=colm.replace(r'\end{document}',r'\section{Survey of medical sycophancy studies}'+'\n'+survey+'\n'+r'\end{document}')
def build(kind):
 d=Path(tempfile.mkdtemp(prefix='paper23-'+kind))
 f='acl_latex' if kind=='acl' else 'main'
 content={'acl':clean,'arxiv':pre,'kdd':acm,'colm':colm}[kind]
 (d/(f+'.tex')).write_text(content)
 files=['custom.bib','fig_cancermyth.pdf','fig_judges.pdf']
 if kind in ('acl','arxiv'):files+=['acl.sty','acl_natbib.bst']
 for n in files:shutil.copy(s/n,d/n)
 if kind=='colm':
  for n in ['colm2026_conference.sty','colm2026_conference.bst','natbib.sty','fancyhdr.sty']:
   shutil.copy(Path('COLM/overleaf')/n,d/n)
   files.append(n)
 if kind=='kdd':
  # ACM's proceedings style expects page ranges and publisher addresses.
  # Use named conference citations for records with no documented pagination here.
  bib=(d/'custom.bib').read_text()
  def conference(m):
   entry=m[0]
   if 'pages ' in entry: return entry
   return entry.replace('@inproceedings','@misc').replace('booktitle','howpublished')
  (d/'custom.bib').write_text(re.sub(r'@inproceedings\{.*?\n\}',conference,bib,flags=re.S))
 print(kind,d,flush=True)
 with (d/'build.txt').open('w') as log:
  subprocess.run(['latexmk','-pdf','-halt-on-error','-interaction=nonstopmode',f+'.tex'],cwd=d,stdout=log,stderr=subprocess.STDOUT,check=True)
 pdf=d/(f+'.pdf')
 txt=subprocess.check_output(['pdftotext','-layout',pdf,'-'],text=True).split('\f')
 print(kind,len(txt)-1,[(i+1,k) for i,p in enumerate(txt) for k in ['Ethics Statement','References','REFERENCES','clinical use'] if k in p],flush=True)
 dest={'acl':s,'arxiv':Path('arxiv'),'kdd':Path('KDD'),'colm':Path('COLM')}[kind]
 dest.mkdir(exist_ok=True)
 name={'acl':'acl_latex','arxiv':'Who-Grades-the-Answer','kdd':'Who-Grades-KDD-review','colm':'Who-Grades-COLM-draft'}[kind]
 shutil.copy(pdf,dest/(name+'.pdf'))
 if kind!='acl':
  (dest/'overleaf').mkdir(exist_ok=True)
  for n in files+[f+'.tex']+(['main.bbl'] if kind=='arxiv' else []):shutil.copy(d/n,dest/'overleaf'/n)
 if kind=='acl':
  shutil.copy(d/'acl_latex.bbl',s/'acl_latex.bbl')
 def pack(zipname,ns):
  with zipfile.ZipFile(dest/zipname,'w',zipfile.ZIP_DEFLATED) as z:
   for n in ns:z.write(d/n,n)
 pack({'acl':'Who-Grades-NAACL-SRW-EMNLP.zip','arxiv':'Who-Grades-Overleaf.zip','kdd':'Who-Grades-KDD-Overleaf.zip','colm':'Who-Grades-COLM-Overleaf.zip'}[kind],files+[f+'.tex'])
 if kind=='arxiv':pack('Who-Grades-arXiv.zip',[n for n in files if n!='custom.bib']+['main.tex','main.bbl'])
editions=['acl','kdd','colm']
if '--conferences' not in sys.argv:editions.append('arxiv')
if '--colm' in sys.argv:editions=['colm']
with ThreadPoolExecutor(3) as pool:list(pool.map(build,editions))
