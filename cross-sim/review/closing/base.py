from pathlib import Path as P
import csv, os, json, sys, hashlib, time, collections as co, numpy as np, shutil, subprocess, tempfile
C=P('review/closing')
D=P('delivery')
F=P('frozen')
B=P('results/blind')
def read(p):return P(p).read_text(encoding='utf-8-sig')
def js(p):return json.loads(read(p))
def put(p,v):P(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str)+'\n')
def sha(p):
 with P(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def csvr(p):
 with P(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,r):
 r=list(r)
 with P(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,dict.fromkeys(k for a in r for k in a));w.writeheader();w.writerows(r)
def plans():return [r for p in sorted(B.glob('planned*.csv')) for r in csvr(p)]
def groups(rows,key):
 g=co.defaultdict(list)
 for r in rows:g[key(r)].append(r)
 return g
def unique():return [r for r in plans() if r['reuse']=='False']
def pack(r):return F/r['author']/r['version']
def field(s):return dict(A='cedar',B='opal')[s]
