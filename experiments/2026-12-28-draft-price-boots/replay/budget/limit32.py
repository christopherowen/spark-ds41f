import sys; sys.path.insert(0,'/tmp/draft-price-replay/two/budget')
import budgetmodel as BM
BM.PROT=32
from budgetmodel import *
from bend import Bend
class Out(Bend): keep_first_out=True
class Full(Out):
    """In the step a first token waits for every row costs the full price: no lower one past the knee."""
    def price(s,n,now,copying=False,first=False): s.now=first; return super().price(n,now,copying,first)
    def cost(s,rows,price): return 1+price*rows if s.now else super().cost(rows,price)
    def last(s,rows,price): return price if s.now else super().last(rows,price)
if __name__=="__main__":
    roll,part=sys.argv[1]=='roll',sys.argv[2]
    BM.ROLL=roll; print("== limit 32 rows, heat of rejected drafts",("taken back" if roll else "kept"),"| in use:",BM.PROT,flush=True)
    M={"now":Now}; M.update({f"{x}, lower past {k}, first 0.45":(lambda x=x,k=k:Full(x,k,first=.45)) for x,k in ((.17,32),(.2,32),(.25,32),(.2,24),(.38,32))})
    work={'text':(('text',1,10),('text',2,10),('text',4,12)),'rest':(('pure',4,6),('mix',4,8),('text',8,10))}[part]
    for kind,n,s in work: print(kind,n,'at once',flush=True); compare(M,'now',n,kind,seeds=range(s))
