"""Exact finite operator example. This is a check of the bound, not a benchmark."""
import argparse
from pathlib import Path
import numpy as np
from analyze import HERE, write


def transition(d,alpha,beta):
    """Walsh columns of a random local update followed by independent refresh."""
    indices = range(2**d)
    s = np.array([i.bit_count() for i in indices])
    T = np.zeros((len(s),len(s)))
    for j in indices:
        T[j,j] += (1-alpha)*beta**s[j]
        for i in range(d):
            k = j ^ (1<<((i+1)%d)) if j&(1<<i) else j
            T[k,j] += alpha/d * beta**s[j]
    return T,s


def check():
    # Marginalizing the refresh noise multiplies the updated character by beta^s.
    a,b,m,d = .5,.8,4.,6
    T,order = transition(d,a,b)
    w = m**order
    assert max(abs(T).T@w/w) <= 1+1e-13
    assert max(abs(T).sum(0)) <= 1+1e-13
    # Independent implementation in table values for every spin configuration.
    grid = np.arange(1<<d)
    basis = (-1.)**order[grid[None,:]&grid[:,None]]
    target = (1-a)*basis
    for i in range(d):
        updated = grid ^ (((grid>>((i+1)%d))&1)<<i)
        target += (a/d)*basis[updated]
    np.testing.assert_allclose(basis@T,target*b**order,atol=1e-13)
    for r in range(1,d):
        x = np.eye(len(T))[1]
        y = x.copy()
        for h in range(1,65):
            x = T@x
            y = (T@y)*(order<=r)
            error = abs(x-y).sum()
            bound = (m-w@abs(y))/(m**(r+1))
            assert error<=bound+1e-12
            yield dict(d=d,alpha=a,beta=b,tilt=m,r=r,H=h,retained=sum(order<=r),
                       error=error,bound=bound,sup_error=max(abs(basis@(x-y))))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    write(parser.parse_args().out/"certificate.csv",list(check()))
