from itertools import product
def expand(x):
    x &= 0xffff
    x = (x | (x << 8)) & 0x00ff00ff
    x = (x | (x << 4)) & 0x0f0f0f0f
    x = (x | (x << 2)) & 0x33333333
    return ((x & 0x11111111) << 1) | ((x & 0x22222222) << 2)
for t in product((-1,0,1), repeat=8):
    a = sum({-1:3,0:0,1:1}[v] << (2*i) for i,v in enumerate(t))
    expected = sum({-1:10,0:0,1:2}[v] << (4*i) for i,v in enumerate(t))
    assert expand(a)==expected
addresses=set()
for r in range(16):
    for i in range(128):
        h=i//64;v=i%64//8;lane=(r%8)*4+v%4
        addr=(h*64+(32 if v>=4 else 0)+lane, (16 if r>=8 else 0)+2*(i%8))
        assert addr not in addresses
        addresses.add(addr)
assert len(addresses)==2048
print('PASS all 6561 ternary words, all 2048 fragment slots')
