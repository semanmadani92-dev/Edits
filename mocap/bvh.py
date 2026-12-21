import numpy as np
from scipy.spatial.transform import Rotation as R
class BVH:
    def __init__(s,path):
        s.names=[];s.par=[];s.off=[];s.ch=[];st=[];it=iter(open(path));end=False
        for l in it:
            w=l.split()
            if not w: continue
            if w[0] in("ROOT","JOINT"): s.names.append(w[1]);s.par.append(st[-1] if st else -1);cur=len(s.names)-1
            elif w[0]=="End": s.names.append(s.names[st[-1]]+"_end");s.par.append(st[-1]);cur=len(s.names)-1;s.ch.append(0)
            elif w[0]=="{": st.append(cur)
            elif w[0]=="}": st.pop()
            elif w[0]=="OFFSET": s.off.append([float(x) for x in w[1:4]])
            elif w[0]=="CHANNELS": s.ch.append(int(w[1]))
            elif w[0]=="Frames:": n=int(w[1])
            elif w[0]=="Frame": s.dt=float(w[2]);break
        s.off=np.array(s.off);d=np.array([[float(x) for x in l.split()] for l in it if l.strip()])
        s.n=len(d);J=len(s.names);s.pos=np.zeros((s.n,J,3));s.rot=np.zeros((s.n,J,3,3));k=0
        for j in range(J):
            if s.ch[j]==6: P=d[:,k:k+3];k+=3
            if s.ch[j]: L=R.from_euler("ZYX",d[:,k:k+3],degrees=True).as_matrix();k+=3
            else: L=np.broadcast_to(np.eye(3),(s.n,3,3))
            p=s.par[j]
            if p<0: s.pos[:,j]=P;s.rot[:,j]=L
            else:
                s.rot[:,j]=s.rot[:,p]@L;s.pos[:,j]=s.pos[:,p]+(s.rot[:,p]@s.off[j])
        s.ix={n:i for i,n in enumerate(s.names)}
