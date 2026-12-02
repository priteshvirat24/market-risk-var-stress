import argparse,csv,math,random
from pathlib import Path
ASSETS=["Equity","Rates","FX"]
def quantile(values,p):
 s=sorted(values); pos=(len(s)-1)*p; lo=int(pos); hi=min(lo+1,len(s)-1); return s[lo]+(s[hi]-s[lo])*(pos-lo)
def run(out,seed=23):
 out.mkdir(parents=True,exist_ok=True); rng=random.Random(seed); returns=[]
 # Correlated daily factors: common normals create mild equity/FX and rates/equity dependence.
 for _ in range(500):
  z1,z2,z3=[rng.gauss(0,1) for _ in range(3)]
  returns.append((.00035+.015*z1,.00008+.004*(-.15*z1+math.sqrt(1-.15**2)*z2),.00012+.007*(.25*z1+.08*z2+math.sqrt(1-.25**2-.08**2)*z3)))
 weights=(.5,.3,.2); value=10_000_000.; port=[sum(a*b for a,b in zip(row,weights)) for row in returns]; losses=[-x*value for x in port]; q=quantile(losses,.99); es=sum(x for x in losses if x>=q)/sum(x>=q for x in losses)
 mean=sum(port)/len(port); sd=(sum((x-mean)**2 for x in port)/(len(port)-1))**.5; z=2.326347874; phi=math.exp(-z*z/2)/math.sqrt(2*math.pi); pvar=(-mean+z*sd)*value; pes=(-mean+sd*phi/.01)*value
 measures=[{"method":"Historical Simulation","VaR_99_1d":q,"ES_99_1d":es},{"method":"Parametric Normal","VaR_99_1d":pvar,"ES_99_1d":pes}]
 def save(name,rows):
  with (out/name).open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 save("var_es.csv",measures); bt=[]
 for i in range(250,500):
  threshold=quantile([-v for v in port[i-250:i]],.99); realized=-port[i]; bt.append({"observation":i+1,"var_99_return":threshold,"realized_loss_return":realized,"exception":int(realized>threshold)})
 save("backtest.csv",bt); shocks={"Equity selloff":(-.15,0,0),"Rates +100bp":(0,-.06,0),"FX adverse move":(0,0,-.08),"Combined severe":(-.15,-.06,-.08)}; stress=[]
 for name,s in shocks.items():
  c=[weights[i]*s[i]*value for i in range(3)]; total=sum(c); driver=ASSETS[c.index(min(c))]; stress.append({"scenario":name,"equity_pnl":c[0],"rates_pnl":c[1],"fx_pnl":c[2],"total_pnl":total,"commentary":f"Estimated loss ${-total:,.0f}; {driver} is the largest single-factor driver."})
 save("stress_scenarios.csv",stress); ex=sum(x["exception"] for x in bt); (out/"risk_commentary.md").write_text(f"# Risk commentary\n\nHistorical 99% one-day VaR is ${q:,.0f} with ES ${es:,.0f}. Parametric VaR is ${pvar:,.0f} with ES ${pes:,.0f}. Across {len(bt)} rolling backtest observations, {ex} exceptions occurred ({ex/len(bt):.1%}). The combined severe scenario estimates P&L of ${stress[-1]['total_pnl']:,.0f}; review factor contributions in `stress_scenarios.csv`. Synthetic data and linear sensitivities limit interpretation.\n"); print(f"Historical VaR ${q:,.0f}; parametric ${pvar:,.0f}; exceptions {ex}/{len(bt)}")
def main():
 p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=Path("outputs")); p.add_argument("--seed",type=int,default=23); a=p.parse_args(); run(a.output,a.seed)
if __name__=="__main__": main()
