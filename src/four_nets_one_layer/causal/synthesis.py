"""Matched fixed-tier synthesis for the original C3, EV, P33 and H23 models."""
from time import perf_counter

import numpy as np

from .bank import N
from .products import E, H, LEVELS, thermal_ceiling
from .flex import (Allocation as EVAllocation, CohortPhysics, FlexPlan, Plan, DC_BUSES,
                  EV_BUSES, Q_DC,Q_EV,ROUTES,STEP_H,MAX_ROUNDS,SOLVE_CAP,HARD_TOL,
                  SERVICE_TOL,REPORTING_GAP_MW,DistFlowCuts,DUAL_PAD_MW)
from .r5_affine_v61 import DC_FACTOR, IT_HEAT, RadialGrid


class Domain(CohortPhysics):
    def served(self, plan):
        x=Plan(**plan.dc).evaluate(self.x)
        d=x[...,:3]
        mu=self.b-d+np.concatenate((np.zeros((self.ns,1,3)),d[:,:-1]),axis=1)
        for r,(i,j) in enumerate(ROUTES):
            mu[...,i]-=x[...,3+r]
            mu[...,j]+=x[...,3+r]
        return mu

    def facts(self, plan, product, q=None):
        inj,ac,z,ev=super().evaluate(plan)
        if product==H:
            heat=IT_HEAT*(.04+.16*self.served(plan)/self.scale).sum(axis=-1)
            r=self.h_ref-heat
            i,j=np.unravel_index(heat[:,4:16].argmin(),(self.ns,12))
            k,t=np.unravel_index(r[:,16:28].argmax(),(self.ns,12))
            z["min_response_MW"]=float(heat[i,j+4])
            z["max_rebound_MW"]=float(r[k,t+16])
            z["response_witness"]=[self.worlds[i].index+1,self.worlds[i].kind,int(j)+4]
            z["rebound_witness"]=[self.worlds[k].index+1,self.worlds[k].kind,int(t)+16]
        z.pop("common_margin_at_30kw")
        z.pop("valid_30kw")
        z["qualified_hard"] = z["physical_pass"] and z["reference_pass"]
        if q is not None:
            z["margin"]=min(z["min_response_MW"]-q,q-z["max_rebound_MW"])
            z["qualified_fixed"]=z["qualified_hard"] and z["margin"]>=-SERVICE_TOL
        return inj,z,ev

    def immediate(self):
        keys=[tuple(map(int,k)) for k in np.argwhere(self.arr.max(axis=0)>0)]
        return FlexPlan({"nominal":np.zeros((N,9)).tolist(),"gains":np.zeros((N,9,2)).tolist()},
                        keys,[[1.]+[0.]*(d-a-1) for s,a,d in keys],[])

    def response_upper(self, product):
        if product==H:
            mats=thermal_ceiling(self.b,self.f,self.scale)
        else:
            # Any original served job or released EV that is above this
            # necessary lower floor increases the same valid AC cut.
            forced=np.stack([self.arr[:,:,t,t+1] for t in range(N)],axis=1)/STEP_H
            floor=self.grid.injection(self.b-self.f,self.scale,self.u+forced,self.wind)
            cut=DistFlowCuts(self.grid).support(floor)
            dc=(cut.p[...,DC_BUSES]*DC_FACTOR+cut.q[...,DC_BUSES]*Q_DC)
            ev=(cut.p[...,EV_BUSES]+cut.q[...,EV_BUSES]*Q_EV)
            assert np.min(dc)>0 and np.min(ev)>0
            mats=(self.ref["upper"]-cut.at(floor))[:,4:16]
        i,j=np.unravel_index(mats.argmin(),mats.shape)
        w=self.worlds[i]
        return {"value":float(mats[i,j])+DUAL_PAD_MW,"source":w.index+1,"behavior":w.kind,"slot":int(j+4),
                "units":"MW" if product==E else "MWth"}


class Model(EVAllocation):
    def __init__(self, domain, product, mode, feedback, q):
        super().__init__(domain,mode,feedback)
        self.product=product
        self.q=q
        self.capacity_guard=0.
        self.service_rows=[]
        if mode=="recover":
            self.bounds[self.objective]=(-q,0.)
        if product==H:
            for w in range(domain.ns):
                for t in range(4,N):
                    row=[z for term in self.terms[w*N+t] for z in self.mul(term,-IT_HEAT)]
                    self.service(row,w,t,domain.h_ref[w,t] if t<16 else 0.)

    def service(self,row,w,t,rhs):
        if self.mode=="capacity":
            rhs-=self.capacity_guard
            row.append((self.objective,1. if t<16 else -1.))
        elif self.mode=="fixed":
            rhs+=-self.q if t<16 else self.q
            row.append((self.objective,1.))
        else:
            if t<16:
                rhs-=self.q
            else:
                row.append((self.objective,1.))
        self.service_rows.append(len(self.b))
        self.le(row,rhs)

    def inset(self,margin):
        self.capacity_guard=margin
        for i in self.service_rows:
            self.b[i]-=margin

    def cut(self,injection):
        if self.product==H:
            return
        p=self.p
        plane=DistFlowCuts(p.grid).support(injection)
        dg=(DC_FACTOR*plane.p[...,DC_BUSES]+Q_DC*plane.q[...,DC_BUSES])/p.grid.base
        eg=(plane.p[...,EV_BUSES]+Q_EV*plane.q[...,EV_BUSES])/p.grid.base
        base=plane.at(p.in_ref)
        for w in range(p.ns):
            for t in range(4,N):
                row=[z for i,a in enumerate(self.terms[w*N+t]) for z in self.mul(a,dg[w,t,i])]
                row.extend((self.charge[w,t,s],eg[w,t,s]) for s in range(4))
                rhs=float(p.ref["upper"][w,t]-base[w,t]+np.dot(eg[w,t],p.ev[w,t]))
                self.service(row,w,t,rhs)


def solve(p,product,mode,feedback,q=None,end=None,initial=None,upper=None):
    if not p.reference_physical:
        return None,{"status":"INVALID_MATCHED_REFERENCE","lower":None,"upper":None,"rounds":[]}
    start=perf_counter()
    end=start+SOLVE_CAP if end is None else end
    model=Model(p,product,mode,feedback,q)
    model.cut(p.in_ref)
    best,best_info,lo=None,None,None
    hi=upper
    history=[]

    def witness(candidate):
        nonlocal best,best_info,lo
        inj,z,_=p.facts(candidate,product,q)
        obj=None
        if z["qualified_hard"]:
            if mode=="capacity" and z["min_response_MW"]>=max(0,z["max_rebound_MW"]):
                obj=z["min_response_MW"]
            elif mode=="fixed":
                obj=z["margin"]
            elif mode=="recover" and z["qualified_fixed"]:
                obj=-max(0,z["max_rebound_MW"])
        if obj is not None and (lo is None or obj>lo):
            best,best_info,lo=candidate,z,obj
        return inj,z

    if initial is not None:
        model.cut(witness(initial)[0])
    if mode=="capacity":
        witness(p.immediate())
        if product==E and lo is None:
            lo=0.  # PCC differs from its own matched NO_CALL by exactly zero.
    for i in range(MAX_ROUNDS):
        if mode=="fixed" and best_info is not None and best_info["qualified_fixed"]:
            break
        seconds=end-perf_counter()
        if seconds<=0:
            break
        if product==E and mode=="capacity" and i==4 and hi is not None and hi-(lo or 0)>REPORTING_GAP_MW:
            # Search for a strict interior witness within the original budget.
            # This inset is never used as a proof or as the acceptance tolerance.
            model.inset(min(.0002,max(0.,.10*hi)))
        prop,rec=model.solve_once(seconds)
        history.append(rec)
        rec["capacity_witness_only_inset_MW"]=model.capacity_guard
        if prop is None:
            break
        if model.capacity_guard==0:
            hi=rec["outer_upper"] if hi is None else min(hi,rec["outer_upper"])
        inj,z=witness(prop)
        rec["physics"]=z
        if mode=="fixed" and hi is not None and hi < -SERVICE_TOL:
            break
        if mode!="fixed" and None not in (lo,hi) and hi-lo<=REPORTING_GAP_MW:
            break
        if product==H:
            break  # The original heat rows are exact. A failed AC witness is left unresolved.
        model.cut(inj)
    if mode=="capacity":
        status="INTERVAL" if hi is not None else "PARTIAL"
    elif mode=="fixed":
        status=("PASS" if best_info is not None and best_info["qualified_fixed"] else
                "EXCLUDED" if hi is not None and hi< -SERVICE_TOL else "UNKNOWN")
    else:
        status="BOUNDED" if None not in (lo,hi) and hi-lo<=REPORTING_GAP_MW else "UNKNOWN_RECOVERY_OPTIMUM"
    return best,{"status":status,"lower":lo,"upper":hi,"rounds":history,"witness":best_info,
                 "elapsed_seconds":perf_counter()-start}


def continuous_and_tiers(p,product,feedback):
    proof=p.response_upper(product)
    capacity,ci=solve(p,product,"capacity",feedback,upper=proof["value"])
    levels={}
    for q in LEVELS[product]:
        delivery_bound=proof["value"]-q
        if p.reference_physical and delivery_bound < -SERVICE_TOL:
            levels[q]=(None,{"status":"EXCLUDED","upper":delivery_bound,"lower":None,
                             "proof":"single-slot necessary response ceiling","rounds":[]},None)
            continue
        deadline=perf_counter()+SOLVE_CAP
        first,primary=solve(p,product,"fixed",feedback,q,deadline,initial=capacity,upper=delivery_bound)
        recovery=None
        if primary["status"]=="PASS":
            chosen,recovery=solve(p,product,"recover",feedback,q,deadline,initial=first,upper=0.)
            if chosen is not None:
                first=chosen
            _,z,_=p.facts(first,product,q)
            v=z["min_response_MW"]
            if z["qualified_hard"] and v>=max(0.,z["max_rebound_MW"]) and v>(ci["lower"] or 0):
                capacity=first
                ci["lower"]=v
                ci["fixed_tier_witness_lower_MW"]=v
        levels[q]=(first,primary,recovery)
    return capacity,ci,levels,proof
