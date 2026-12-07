import math
import numpy as np
from reportlab.pdfgen import canvas
L,H,X0,GAMMA,ALPHA=10,16,13,.9,.05
GRID=np.arange(L,H); ACTIONS=(2,4); P=(.55,.51,.52,.53,.54,.56,.57,.58,.59,.60); ETA=1e-10
R=np.zeros((6,2)); T=np.zeros((6,2,6))
for i,x in enumerate(GRID):
 for a,d in enumerate(ACTIONS):
  for z,p in ((.5,P[0]),(-.5,1-P[0])):
   y=x+d*z; R[i,a]+=p*(1-math.exp(-ALPHA*y))
   if L<=y<H: T[i,a,int(math.floor(y))-L]+=p

def evaluate(policy):
 return np.linalg.solve(np.eye(6)-GAMMA*np.einsum('ia,iaj->ij',policy,T),np.einsum('ia,ia->i',policy,R))

def plot(path,series,xlabel,ylabel):
 c=canvas.Canvas(path,pagesize=(480,180)); l,b,w,h=55,38,390,115
 xs=[x for _,pts in series for x,y in pts]; ys=[y for _,pts in series for x,y in pts]
 xmin,xmax=min(xs),max(xs); ymin,ymax=min(0,min(ys)),max(ys); ymax+=.08*(ymax-ymin or 1)
 c.setFont('Helvetica',9); c.line(l,b,l+w,b); c.line(l,b,l,b+h)
 for j in range(4):
  yy=ymin+(ymax-ymin)*j/3; yp=b+h*j/3; c.drawRightString(l-5,yp-3,f'{yy:.3f}'); c.setStrokeColorRGB(.85,.85,.85); c.line(l,yp,l+w,yp)
 c.setStrokeColorRGB(0,0,0)
 for j in range(2 if xmax-xmin == 1 else 4):
  n=1 if xmax-xmin == 1 else 3; c.drawCentredString(l+w*j/n,b-13,f'{xmin+(xmax-xmin)*j/n:.0f}')
 for k,(label,pts) in enumerate(series):
  color=[(.1,.32,.65),(.8,.25,.15),(.16,.55,.3)][k]; c.setStrokeColorRGB(*color); c.setFillColorRGB(*color); c.setLineWidth(1.4)
  coords=[(l+w*(x-xmin)/(xmax-xmin or 1),b+h*(y-ymin)/(ymax-ymin)) for x,y in pts]
  for (x1,y1),(x2,y2) in zip(coords,coords[1:]): c.line(x1,y1,x2,y2)
  for x,y in coords: c.circle(x,y,1.6,fill=1,stroke=0)
  c.setFont('Helvetica',8); c.drawString(l+8+k*115,b+h-10,label)
 c.setFillColorRGB(0,0,0); c.setFont('Helvetica',9); c.drawCentredString(l+w/2,5,xlabel); c.saveState(); c.translate(10,b+h/2); c.rotate(90); c.drawCentredString(0,0,ylabel); c.restoreState(); c.save()

def run():
 v=np.zeros(6); values=[(0,0.)]
 while True:
  new=(R+GAMMA*np.einsum('iaj,j->ia',T,v)).max(axis=1); diff=np.max(np.abs(new-v)); values.append((len(values),new[X0-L])); v=new
  if diff<=ETA: break
 choice=np.argmax(R+GAMMA*np.einsum('iaj,j->ia',T,v),axis=1)
 plot('value_iteration.pdf',[('value iteration',values)],'Sweep k','Value at x0')
 print('Task 1:',len(values)-1,'sweeps; value',v[X0-L],'portfolio',ACTIONS[choice[X0-L]],'residual',diff)
 return v,choice
if __name__=='__main__': run()
