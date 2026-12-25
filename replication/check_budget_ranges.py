import ast,sys,time,inspect
from pathlib import Path
import numpy as np
from collections import defaultdict
path=Path(__file__).with_name('verify_budget.py')
src=path.read_text().split("if __name__=='__main__':")[0]
class Check(ast.NodeTransformer):
 def visit_BinOp(self,node):
  self.generic_visit(node)
  if type(node.op) in [ast.Mult,ast.Add,ast.Sub,ast.MatMult,ast.Pow]:
   return ast.copy_location(ast.Call(func=ast.Name(id='bnd',ctx=ast.Load()),args=[node.left,node.right,ast.Constant(type(node.op).__name__),ast.Constant(node.lineno)],keywords=[]),node)
  return node
 def visit_Call(self,node):
  self.generic_visit(node)
  if isinstance(node.func,ast.Attribute) and node.func.attr in ('sum','cumsum'):
   return ast.copy_location(ast.Call(func=ast.Name(id='bnd_sum',ctx=ast.Load()),args=[node.func.value,ast.Constant(node.func.attr),ast.Constant(node.lineno)]+node.args,keywords=node.keywords),node)
  if isinstance(node.func,ast.Attribute) and node.func.attr=='convolve' and len(node.args)==2:
   return ast.copy_location(ast.Call(func=ast.Name(id='bnd_conv',ctx=ast.Load()),args=[ast.Constant(node.lineno)]+node.args,keywords=node.keywords),node)
  return node
checker=Check().visit(ast.parse(src))
execobj=compile(ast.fix_missing_locations(checker),'<audit>','exec')
memo=defaultdict(int)
def check(k,y):
 assert y<2**63,(k,y)
 memo[k]=max(y,memo[k])
def absval(x):
 if type(x)==int:return abs(x)
 if type(x)==float or x.dtype.kind=='f':return 0
 ret=max(abs(int(x.min())),abs(int(x.max())))
 assert ret<2**63
 return ret
def bnd(a,b,op,ln):
 l=absval(a);r=absval(b)
 if op=='Mult':check(ln,l*r);return a*b
 if op=='Add':check(ln,l+r);return a+b
 if op=='Sub':check(ln,l+r);return a-b
 if op=='Pow':check(ln,l**r);return a**b
 if op=='MatMult':check(ln,l*r*a.shape[-1]);return a@b
def bnd_sum(a,attr,ln,axis=None,**kwargs):
 if a is np:return getattr(np,attr)(axis,**kwargs)
 n=a.size if axis is None else int(np.prod([a.shape[i] for i in ((axis,) if type(axis)==int else axis)]))
 check(ln,n*absval(a))
 return getattr(a,attr)(axis,**kwargs)
def bnd_conv(ln,a,b):
 check(ln,absval(a)*absval(b)*max(len(a),len(b)))
 return np.convolve(a,b)
exec(execobj)

if __name__=='__main__':
 for m in sys.argv[1:]:
  for case in CASES:
   j=int(m=='second')
   if case[-1][j] is None:continue
   t=time.time(); result=run_case((case,m,j))
   print(m,case[0:2],result['upper']/S,time.time()-t,max(memo.values()),flush=True)
 for ln in sorted(memo,key=memo.get,reverse=True)[:5]:
  print(ln,memo[ln],src.splitlines()[ln-1])
