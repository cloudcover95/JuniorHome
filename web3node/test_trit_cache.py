import numpy as np
from web3node.trit_cache import pack_trits, unpack_trits, translate_packed, pack_hex
V=[0,1,-1,0]
def test_rails():
    assert pack_hex(V,'gaia')=='24'   # gaia_bus selftest vector
    assert pack_hex(V,'ms')=='49'  # 1|(2<<2)|(0<<4)|(1<<6)=0x49
    assert pack_hex([0,0,0,0],'gaia')=='00' and pack_hex([0,0,0,0],'ms')=='55'
    for m in ('gaia','ms'):
        assert list(unpack_trits(pack_trits(V,mode=m),m))==V
    assert pack_hex(V)==pack_hex(V,'ms')  # default unchanged
    g=pack_trits(V,mode='gaia'); ms=translate_packed(g,'gaia','ms')
    assert list(unpack_trits(ms,'ms'))==V and translate_packed(ms,'ms','gaia')==g
    rng=np.random.default_rng(7); x=rng.integers(-1,2,101)
    for m in ('gaia','ms'): assert list(unpack_trits(pack_trits(x,mode=m),m))==list(x)
if __name__=='__main__': test_rails(); print('trit_cache rails ok')
