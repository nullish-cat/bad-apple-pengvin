import numpy as np,struct
S='/tmp/claude-1000/s/456378945249/scratchpad'
b=bytearray(open(S+'/film.raw','rb').read()); n=struct.unpack('<I',b[8:12])[0]; o=12+8*n; at={}
for i in range(n):
    t=b[12+8*i:16+8*i].decode(); c=struct.unpack('<I',b[16+8*i:20+8*i])[0]; at[t]=(o,c); o+=4*c
P=np.frombuffer(b,np.float32,at['POST'][1],at['POST'][0]).reshape(-1,40); st=np.frombuffer(b,np.int32,at['STRP'][1],at['STRP'][0]).reshape(-1,8); z=np.load(S+'/zrange.npy')
k=np.exp(-.5*(np.arange(-24,25)/9.)**2); k/=k.sum()
for s in st:
    r=z[s[6]:s[6]+s[1]]
    for c in (0,1): P[s[6]:s[6]+s[1],34+c]=np.convolve(np.pad(r[:,c],24,mode='edge'),k,'valid')
open(S+'/film.raw','wb').write(b)
