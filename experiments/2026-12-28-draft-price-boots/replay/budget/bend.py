import sys; sys.path.insert(0,'/tmp/draft-price-replay/two/budget')
from budgetmodel import *
class Bend(Base):
    """One price; past ``knee`` rows a step's rows share experts and cost ``share`` of it. ``first``: the step a first token waits for."""
    def __init__(s,p,knee=32,share=.7,first=None): s.p,s.knee,s.share,s.f=p,knee,share,first
    def price(s,n,now,copying=False,first=False): return s.f if first and s.f else s.p
    def cost(s,rows,price): return 1+price*rows-price*(1-s.share)*np.maximum(rows-s.knee,0)
    def last(s,rows,price): return price*(s.share if rows>s.knee else 1.)
if __name__=="__main__":
    import budgetmodel as BM
    for prot in (24,64):
        BM.PROT=prot; print("== steps of more than",prot,"rows count as prompts")
        M={"now":Now,"0.17":lambda:Bend(.17,999),"0.17, bend":lambda:Bend(.17),"0.17, bend, first 0.38":lambda:Bend(.17,first=.38),"0.2, bend, first 0.38":lambda:Bend(.2,first=.38)}
        for kind,n,s in (('text',4,6),('text',8,6),('pure',4,6),('pure',2,6),('mix',4,6)): print(kind,n,'at once'); compare(M,'now',n,kind,seeds=range(s))
