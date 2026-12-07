import math,random
import numpy as np
from task1_value_iteration import GRID,X0,L,H,ALPHA,GAMMA,ACTIONS,P,evaluate,plot
from task2_policy_iteration import run as benchmark
CHECKPOINTS=(100,1000,5000,20000,50000)
def train(kind,epsilon,seed,optimum):
 rng=random.Random(seed); q=np.zeros((len(GRID),2)); counts=np.zeros_like(q,dtype=int); greedy=np.zeros(len(GRID),dtype=int); gaps=[]; choices=[]
 for episode in range(1,CHECKPOINTS[-1]+1):
  x=int(rng.choice(list(GRID))) if kind=='ES' else X0; first=rng.randrange(2) if kind=='ES' else None; trajectory=[]
  while True:
   a=first if first is not None else (rng.randrange(2) if rng.random()<epsilon else int(greedy[x-L])); first=None
   y=x+ACTIONS[a]*(.5 if rng.random()<P[0] else -.5); trajectory.append((x-L,a,1-math.exp(-ALPHA*y)))
   if y<L or y>=H: break
   x=math.floor(y)
  returns=[]; g=0.
  for _,_,reward in reversed(trajectory): g=reward+GAMMA*g; returns.append(g)
  returns.reverse(); seen=set(); states=set()
  for (s,a,_),ret in zip(trajectory,returns):
   if (s,a) not in seen: seen.add((s,a)); counts[s,a]+=1; q[s,a]+=(ret-q[s,a])/counts[s,a]; states.add(s)
  for s in states: greedy[s]=int(np.argmax(q[s]))
  if episode in CHECKPOINTS:
   policy=np.eye(2)[greedy]*(1-epsilon)+epsilon/2; gap=optimum[X0-L]-evaluate(policy)[X0-L]; gaps.append((episode,gap)); choices.append(ACTIONS[greedy[X0-L]])
 print(kind,epsilon,'gaps',gaps,'choices',choices,'policy',[ACTIONS[a] for a in greedy]); return greedy,gaps,choices

def exits(greedy,epsilon,seed,n=10000):
 rng=random.Random(seed); low=high=total=0
 for _ in range(n):
  x=X0; t=0
  while True:
   a=rng.randrange(2) if rng.random()<epsilon else int(greedy[x-L]); y=x+ACTIONS[a]*(.5 if rng.random()<P[0] else -.5); t+=1
   if y<L: low+=1; break
   if y>=H: high+=1; break
   x=math.floor(y)
  total+=t
 print('Exit',epsilon,low/n,high/n,total/n)
if __name__=='__main__':
 optimum,_=benchmark(); runs=[]
 for kind,eps,seed in [('ES',0.,101),('eps',.1,202),('eps',.3,303)]: runs.append(train(kind,eps,seed,optimum))
 plot('exploration_sensitivity.pdf',[(name,run[1]) for name,run in zip(['Exploring starts','epsilon = 0.1','epsilon = 0.3'],runs)],'Training episodes','Optimality gap')
 exits(runs[0][0],0.,404); exits(runs[1][0],.1,505)
