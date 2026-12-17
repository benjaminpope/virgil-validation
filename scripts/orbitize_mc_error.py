"""Monte Carlo error of the 0.15-sd bound of design/orbitize_posterior.yml on its 18 quantiles (V08e).

Two independent iid Gaussian samples of sizes (n1, n2) stand for the two codes at equal truth; the statistic is the
worst of the 18 |dq|/sd over 6 quantities x 3 quantiles. Prints the analytic se and the simulated worst-of-18 (the table
in the YAML). Laptop: run it with pyslot (about 3 min); it needs numpy and scipy only.
"""
import numpy as np
from scipy.stats import norm
rng=np.random.default_rng(0)
qs=np.array([16,50,84])/100
z=norm.ppf(qs); phi=norm.pdf(z)
print("analytic se of one quantile, units of sd, per sqrt(1/n_eff):", np.sqrt(qs*(1-qs))/phi)
for n1,n2 in [(1000,1000),(2000,10000),(5000,50000),(20000,200000)]:
    se=np.sqrt(qs*(1-qs)*(1/n1+1/n2))/phi
    # simulate: 6 independent quantities, same-sample quantiles; truth: distributions identical (gaussian)
    R={1000:1000,2000:1000,5000:500,20000:150}[n1]
    worst=np.empty(R); per=np.empty((R,3))
    for r in range(R):
        m=0
        for k in range(6):
            a=rng.standard_normal(n1); b=rng.standard_normal(n2)
            dq=np.abs(np.quantile(a,qs)-np.quantile(b,qs))/b.std()
            m=max(m,dq.max()); 
        worst[r]=m
    print(n1,n2,"se of difference (sd units) 16/50/84:",np.round(se,4),
      "| sim worst-of-18 median %.4f  95th %.4f  P(>0.15)=%.4f"%(np.median(worst),np.percentile(worst,95),(worst>0.15).mean()))
