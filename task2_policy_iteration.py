import numpy as np
from task1_value_iteration import GRID,X0,L,ACTIONS,GAMMA,R,T,evaluate,plot
TIE_TOL=1e-12
def run():
 policy=np.zeros(len(GRID),dtype=int); history=[]; policies=[]
 while True:
  v=evaluate(np.eye(2)[policy]); policies.append(policy.copy()); history.append((len(history),v[X0-L])); q=R+GAMMA*np.einsum('iaj,j->ia',T,v); updated=policy.copy()
  for i in range(len(GRID)):
   best=int(np.argmax(q[i]))
   if q[i,best]>q[i,policy[i]]+TIE_TOL: updated[i]=best
  if np.array_equal(updated,policy): break
  policy=updated
 plot('policy_iteration.pdf',[('policy iteration',history)],'Policy round j','Value at x0')
 print('Task 2: values',history,'policies',[[ACTIONS[a] for a in p] for p in policies]); print('Final values:',v)
 return v,policies
if __name__=='__main__': run()
