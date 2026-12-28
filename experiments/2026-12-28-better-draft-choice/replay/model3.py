"""The engine's rule unchanged, but its price is (row + lost share x reads of a row) / fixed part, from a fit of step time on rows and missing experts."""
from price4 import *
class Cost3:
    def __init__(s, phi=.3, decay=.99, prior=(.060, .0075, .0010), weight=(2., 8., 800.), lo=.02, hi=.75):
        s.phi, s.g, s.p, s.lo, s.hi = phi, decay, np.array(prior), lo, hi; s.D = np.diag(weight); s.XX = np.zeros((3, 3)); s.Xy = np.zeros(3); s.mr = np.array([18.*2, 2.]); s._last_t = None
    def add(s, dt, rows, miss): x = np.array([1., rows, miss]); s.XX = s.g*s.XX+np.outer(x, x); s.Xy = s.g*s.Xy+x*dt; s.mr = s.g*s.mr+np.array([miss, rows])
    def row_cost(s, n): a, b, c = np.linalg.solve(s.XX+s.D, s.Xy+s.D@s.p); b, c = max(b, 0.), max(c, 0.); return min(s.hi, max(s.lo, (b+s.phi*c*s.mr[0]/s.mr[1])/max(a, .01)))
    def observe(s, **k): pass
class New(Engine):
    def __init__(s, noise=0., spikes=0., **k): super().__init__(); s.cost = Cost3(**k); s.noise, s.spikes, s.g = noise, spikes, np.random.default_rng(3)
    def result(s, k, good, miss, ms): super().result(k, good, miss, ms); s.cost.add(ms/1e3*(1+s.noise*s.g.normal())+(.1 if s.g.random() < s.spikes else 0.), k+1, miss)
if __name__ == "__main__":
    J = [("now", Engine, dict(stay=False)), ("stay", Engine, {})]
    J += [(f"stay, new price, lost {phi}", New, dict(phi=phi)) for phi in (.1, .2, .3, .4, .5)]+[("new price .3, rollback", New, dict(phi=.3, stay=False)), ("new price .6, rollback", New, dict(phi=.6, stay=False))]
    J += [(f"stay, new price .3, decay {g}", New, dict(decay=g)) for g in (.95, .98, .995)]
    J += [("stay, new price .3, 5% noise", New, dict(noise=.05)), ("stay, new price .3, 5% noise + 100 ms in 1%", New, dict(noise=.05, spikes=.01)), ("stay, .3, wrong prior x2", New, dict(prior=(.03, .015, .002))), ("stay, .3, light prior", New, dict(weight=(.2, .8, 80.)))]
    tab(J, "now")
