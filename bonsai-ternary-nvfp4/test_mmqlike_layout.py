"""Independent CPU check of direct SWAR-to-final FP4 shared packing."""
import itertools,random
MASK=0x00ff00ff
def seed(v):return (v&MASK,(v>>8)&MASK)
def step(x):
 lo,hi=x;lo*=3;hi*=3
 return ((lo>>8)&0x00030003)|(hi&0x03000300),(lo&MASK,hi&MASK)
def conv(q):
 nonzero=(~q)&0x01010101;neg=nonzero&~(q>>1)
 c=(nonzero<<1)|(neg<<3);c=(c|(c>>4))&MASK
 return (c|(c>>8))&0xffff
def ref(b,k):
 if k<80:j,t=k%16,k//16
 elif k<120:j,t=16+(k-80)%8,(k-80)//8
 else:j,t=24+(k-120)%2,(k-120)//2
 return (10,0,2)[(((b[j]*3**t)&255)*3)>>8]
def pack(b):
 out=[None]*16
 for grp in range(3):
  a=seed(sum(b[grp*8+i]<<(8*i) for i in range(4)));c=seed(sum(b[grp*8+4+i]<<(8*i) for i in range(4)))
  for j in range(5):
   qa,a=step(a);qb,c=step(c)
   out[2*j+grp if grp<2 else 10+j]=conv(qa)|(conv(qb)<<16)
 q=seed(b[24]|(b[25]<<8));d=0
 for j in range(4):
  a,q=step(q);d|=(conv(a)&255)<<(8*j)
 out[15]=d
 return out
def main():
 for xs in itertools.product(range(3),repeat=4):
  b=sum(v<<(8*i) for i,v in enumerate(xs));assert conv(b)==sum((10,0,2)[v]<<(4*i) for i,v in enumerate(xs))
 rng=random.Random(123)
 for _ in range(10000):
  b=[rng.randrange(256) for _ in range(26)]
  got=pack(b);assert got==[sum(ref(b,8*j+i)<<(4*i) for i in range(8)) for j in range(16)]
 for warp in range(8):
  for h in range(2):
   for dr in (0,8):
    for dk in (0,4):
     banks=[((h*8+lane%4+dk)*136+warp*16+lane//4+dr)%32 for lane in range(32)]
     assert len(set(banks))==32
 for nb in (1,2,3,40,41):
  for s in (1,2):
   if s>nb:continue
   work=[k for p in range(s) for k in range(nb*p//s,nb*(p+1)//s)]
   assert work==list(range(nb))
 print("PASS 81 digit patterns, 160000 SWAR fragments, swizzle banks and odd/even split coverage")
if __name__=="__main__":main()
