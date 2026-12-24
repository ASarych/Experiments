"""Exhaustive byte decoder parity and layout checks, no GPU required."""
def scalar(v,n):
    out=[]
    for _ in range(n):
        v*=3
        out.append(v>>8)
        v&=255
    return out
def swar(v):
    lo=(v&0x00ff00ff)*3
    hi=((v>>8)&0x00ff00ff)*3
    return ((lo>>8)&0x00030003)|(hi&0x03000300),(lo&0x00ff00ff)|((hi&0x00ff00ff)<<8)
def main():
    for b in range(256):
        expected=scalar(b,5)
        lut=sum(q<<(2*t) for t,q in enumerate(expected))
        assert [(lut>>(2*t))&3 for t in range(5)]==expected
        for lane in range(4):
            vals=[(b+73*i)%256 for i in range(4)]
            vals[lane]=b
            v=sum(q<<(8*i) for i,q in enumerate(vals))
            for t in range(5):
                d,v=swar(v)
                assert [(d>>(8*i))&3 for i in range(4)]==[scalar(q,5)[t] for q in vals]
    indices=[16*t+j for j in range(16) for t in range(5)]+[80+8*t+j for j in range(8) for t in range(5)]+[120+2*t+j for j in range(2) for t in range(4)]
    assert sorted(indices)==list(range(128))
    a=[(l//4+8*(v//8%2),8*(l%4)+v%8+32*(v//16)) for l in range(32) for v in range(32)]
    b=[(l//4,8*(l%4)+v%8+32*(v//8)) for l in range(32) for v in range(16)]
    assert len(set(a))==16*64 and len(set(b))==8*64
    print("PASS: 256 byte values, SWAR lanes, PTQ and MMA fragment coverage")
if __name__=="__main__": main()
