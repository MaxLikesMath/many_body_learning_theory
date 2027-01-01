"""Small, deterministic CPU checks independent of the benchmark downloads."""
import itertools
import math
import unittest
import numpy as np
import torch
from study import (configure, fork, draw, step, forward, get_optimizer, fields,
                   observe, readers, DTYPE, residual)
from algebra import probe, exact_orders
from predict import moments, advance, slope, readout_grad
from correct import batch_moments,update
from blocks import parts,decompose
from robust import design
from reduction import coarse,fit_affine,apply_affine
from analyze import risk,intrinsic
from windows import probes

configure()


class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9173)
        dims = (4,5,5,5,3)
        self.w = [(torch.randn(2,b,a+1,dtype=DTYPE)*.25).requires_grad_()
                  for a,b in zip(dims,dims[1:])]
        self.x = torch.randn(1,65,4,dtype=DTYPE).expand(2,-1,-1)
        self.y = torch.randn(1,65,3,dtype=DTYPE).softmax(-1).expand(2,-1,-1)

    def test_fork_every_optimizer(self):
        for name in ("sgd","momentum","adam"):
            w = [p.detach().clone().requires_grad_() for p in self.w]
            opt = get_optimizer(name,w)
            for _ in range(3):
                step(w,opt,"residual",draw((self.x,self.y),2,batch=24))
            wb,ob = fork(w,opt,3)
            saved = [p.detach().clone() for p in w]
            batch = draw((self.x,self.y),2,batch=18)
            step(wb,ob,"residual",tuple(a.repeat(3,1,1) for a in batch))
            for p,q in zip(w,saved):
                torch.testing.assert_close(p,q)
            step(w,opt,"residual",batch)
            for a,b in zip(w,wb):
                torch.testing.assert_close(b,a.repeat(3,1,1))
                for key,val in opt.state.get(a,{}).items():
                    torch.testing.assert_close(ob.state[b][key],val.repeat(3,1,1) if val.ndim else val)

    @torch.no_grad()
    def test_readers_and_transport(self):
        h,g = forward(self.w,self.x,"tanh")
        d = [torch.randn_like(p)*.1 for p in self.w]
        from algebra import first_order
        v,s = probes(h,self.y,first_order(self.w,h,g,d,"tanh"))
        order = [f"{i}_{j}" for j in (1,2) for i in (1,2,3)]
        torch.testing.assert_close(readers(h,self.y),torch.stack([v[i] for i in order],1))
        cotan = readout_grad(h,self.y)
        a = slope(self.w,"tanh",h,g,cotan,d,d)
        torch.testing.assert_close(a[:,:6],torch.stack([s[i] for i in order],1))
        current,anchor = observe(self.w,"tanh",(self.x,self.y),(self.x,self.y))
        self.assertEqual(current.shape,(2,13))
        repeated = [w.repeat(3,1,1) for w in self.w]
        end,_ = observe(repeated,"tanh",(self.x,self.y),(self.x,self.y),anchor)
        torch.testing.assert_close(end,current.repeat(3,1))
        for k in [1,2]:
            from algebra import features
            raw = design(h[1],k)
            torch.testing.assert_close(raw-raw.mean(1,keepdim=True),features(h[1],None,k)[0])

    @torch.no_grad()
    def test_minibatch_moments(self):
        for act in ("tanh","relu","residual"):
            x,y = self.x[:,:6],self.y[:,:6]
            f,q = batch_moments(self.w,act,(x,y),batch=3)
            all_f = []
            for subset in itertools.combinations(range(6),3):
                h,g = forward(self.w,x[:,subset],act)
                all_f.append(fields(self.w,h,g,residual(h[-1],y[:,subset]),act))
            for j,a in enumerate(zip(*all_f)):
                torch.testing.assert_close(f[j],torch.stack(a).mean(0))
                torch.testing.assert_close(q[j],torch.stack(a).square().mean(0))

    def test_deterministic_refresh(self):
        # One-hot training targets for the objective in run.py.
        y = torch.nn.functional.one_hot(self.y.argmax(2),3).double()
        for name in ("sgd","momentum","adam"):
            w = [p.detach().clone().requires_grad_() for p in self.w]
            opt = get_optimizer(name,w)
            for _ in range(3):
                step(w,opt,"tanh",draw((self.x,y),2,batch=24))
            with torch.no_grad():
                pair = batch_moments(w,"tanh",(self.x,y),batch=65,second=name=="adam")
                mem = moments(w,opt)
                d, _ = advance(pair[0],mem,opt.param_groups[0])
                u, _ = update(pair,mem,opt.param_groups[0])
                guess = [p+di for p,di in zip(w,d)]
                for a,b in zip(u,d):
                    torch.testing.assert_close(a,b)
            step(w,opt,"tanh",(self.x,y))
            for p,q in zip(w,guess):
                torch.testing.assert_close(p,q)

    @torch.no_grad()
    def test_anchored(self):
        d = [torch.randn_like(p)*.2 for p in self.w]
        f0 = forward(self.w,self.x,"relu")[0][-1]
        original = exact_orders(self.w,d,self.x,"relu",f0)
        for mode in ("layer","rows"):
            y,o = decompose(self.w,self.x,"relu",parts(d,mode))
            torch.testing.assert_close(sum(o),y)
            if mode=="layer":
                for a,b in zip(original,o):
                    torch.testing.assert_close(a,b)

    def test_nonstationary_koopman_and_memory(self):
        rng = np.random.default_rng(72)
        K = rng.uniform(size=(7,7))
        K /= K.sum(1,keepdims=True)
        P = np.diag([1.,1.,1.,0.,0.,0.,0.])
        Q = np.eye(7)-P
        power = np.linalg.matrix_power
        A,B,C,D = P@K@P,P@K@Q,Q@K@P,Q@K@Q
        v = rng.normal(size=7)
        retained = [P@v]
        for n in range(12):
            y = A@retained[-1]+B@power(D,n)@Q@v
            for j in range(n):
                y += B@power(D,j)@C@retained[n-1-j]
            np.testing.assert_allclose(y,P@power(K,n+1)@v,atol=1e-13)
            retained.append(y)
            delta = K-np.eye(7)
            for q in range(4):
                jet = sum(math.comb(n,i)*power(delta,i) for i in range(q+1))
                tail = sum(math.comb(n-1-s,q)*power(K,s)@power(delta,q+1) for s in range(n))
                np.testing.assert_allclose(jet+tail,power(K,n),atol=1e-10)
        fit = {"series":rng.normal(size=(33,5,13)), "times":np.arange(33)*16}
        coarse(fit,{"now":rng.normal(size=(6,12))})  # verifies all 16 projected powers

    def test_scores(self):
        x = np.arange(12.).reshape(6,2)
        u = np.column_stack([x,np.ones(6)])
        y = x@np.array([[2.],[-1.]])
        b = fit_affine(u,y)
        self.assertTrue(np.isfinite(apply_affine(u,b)).all())
        z = np.array([[[0.],[2.]],[[4.],[6.]]])
        m,noise,var,signal = risk(z)
        self.assertEqual(noise,2.)
        self.assertEqual(var,4.)
        self.assertEqual(signal,12.)
        vote,upper,collision = intrinsic(np.array([[1,1,1]]),np.array([[1,1,1]]),3)
        np.testing.assert_allclose([vote,upper,collision],[1.,1.,1.])


if __name__=="__main__":
    unittest.main()
