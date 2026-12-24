"""CPU check of PTQ shared-layout/fragment coverage; no GPU required."""
import random
def digit(b,t):
    return (((b*3**t)&255)*3)>>8
def nv(x):
    return (10,0,2)[x]
def decode(b):
    out=0
    for t in range(5):
        b*=3;out|=nv(b>>8)<<(4*t);b&=255
    return out
def pack8(d,k):
    if k<80:j,t=k%16,k//16
    elif k<120:j,t=16,(k-80)//8
    else:return sum(((d[24+(i&1)]>>(4*(i//2)))&15)<<(4*i) for i in range(8))
    return sum(((d[j+i]>>(4*t))&15)<<(4*i) for i in range(8))
def ref(b,k):
    if k<80:j,t=k%16,k//16
    elif k<120:j,t=16+(k-80)%8,(k-80)//8
    else:j,t=24+(k-120)%2,(k-120)//2
    return nv(digit(b[j],t))
def main():
    for b in range(256):
        assert decode(b)==sum(nv(digit(b,t))<<(4*t) for t in range(5))
    r=random.Random(7731)
    for _ in range(1000):
        b=[r.randrange(256) for _ in range(26)]
        d=list(map(decode,b))
        for k in range(0,128,8):
            assert pack8(d,k)==sum(ref(b,k+i)<<(4*i) for i in range(8))
    for nw in (2,4,8):
        for count in (112,416,256):
            work=[i for t in range(nw*32) for i in range(t,count,nw*32)]
            assert sorted(work)==list(range(count))
    cells=[]
    for h in range(2):
        for reg in range(4):
            for lane in range(32):
                r=lane//4+(reg&1)*8;k=h*64+(lane&3)*8+(reg//2)*32
                cells.extend((r,k+i) for i in range(8))
    assert sorted(cells)==[(r,k) for r in range(16) for k in range(128)]
    print("PASS decoder 256 bytes, 16,000 fragments, 3 staging widths, 2048 weight positions")
if __name__=="__main__":main()
