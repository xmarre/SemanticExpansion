"""Pattern with the period of one latent cell (8 px) in x or y, per window of 128 px (step 64).
ratio = power at period 8 px / geometric mean power of periods 6.1 to 11.6 px in the same direction (excess lines), luma."""
import sys,numpy as np
from PIL import Image
n=128;w=np.hanning(n)[:,None]*np.hanning(n)[None]
def run(p):
    a=np.asarray(Image.open(p).convert('L') if isinstance(p,str) else p.convert('L'),np.float32)
    P=np.zeros((2,64));R=[]
    for y in range(0,a.shape[0]-n+1,64):
        for x in range(0,a.shape[1]-n+1,64):
            t=a[y:y+n,x:x+n]; f=np.abs(np.fft.fft2((t-t.mean())*w))**2/n**3
            for d in(0,1):
                g=f if d==0 else f.T
                s=g[[0,1,2,-1,-2]].mean(0)[:64]          # d=0: vertical stripes
                P[d]+=np.log(s+1e-6)
                nb=np.r_[s[11:15],s[18:22]]
                R.append((d,y,x,s[15:18].max()/np.exp(np.log(nb+1e-6).mean()),s[15:18].sum()))
    return np.exp(P*2/len(R)),np.array(R)
if __name__=='__main__':
    for p in sys.argv[1:]:
        P,R=run(p); T=R[R[:,4]>.02]
        ex=[P[d][k]/np.sqrt(P[d][k-2]*P[d][k+2]) for d in(0,1) for k in(8,16,24,32)]
        print(p.split('/')[-1],'line excess x(16,8,5.3,4px) %s y %s'%(np.round(ex[:4],2),np.round(ex[4:],2)),'windows',len(T),'ratio median %.2f p90 %.2f >8 %.3f >15 %.3f'%(np.median(T[:,3]),np.percentile(T[:,3],90),(T[:,3]>8).mean(),(T[:,3]>15).mean()))
