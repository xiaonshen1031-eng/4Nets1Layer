"""Bounded P123 policy search with true OpenDSS evaluation of every witness.

The original workload and EV rows define the policy domain. This module uses
linearizations only to propose candidates. P33 electrical cuts or the local
optimizer objective never become P123 capacity bounds.
"""
from time import perf_counter

import numpy as np

from .bank import N
from .benchmark_synthesis import (E, H, LEVELS, SOLVE_CAP, SERVICE_TOL, STEP_H,
                                 DC_FACTOR, IT_HEAT, MAX_ROUNDS, thermal_ceiling,
                                 admissible_masks, max_certified_objective)
from .flex import Allocation, Plan, ROUTES, HARD_TOL
from .p123_feeder import Feeder, RENEWABLE_FIELDS


def served_and_ev(domain,plan):
    dc=Plan(**plan.dc).evaluate(domain.x)
    carry=dc[:,:,:3]
    routes=np.zeros((*domain.b.shape[:-1],3,3))
    for k,(a,b) in enumerate(ROUTES):
        routes[:,:,a,b]=dc[:,:,3+k]
    inflow,outflow=routes.sum(axis=-2),routes.sum(axis=-1)
    served=domain.b-carry+np.concatenate((np.zeros((domain.ns,1,3)),carry[:,:-1]),axis=1)+inflow-outflow
    allocated=[]
    good=(carry.min()>=-HARD_TOL and routes.min()>=-HARD_TOL and
          np.all(carry+outflow<=domain.f+HARD_TOL) and
          served.min()>=-HARD_TOL and np.all(served<=domain.scale+HARD_TOL) and
          np.max(abs(carry[:,-1]))<=HARD_TOL)
    for ledger,features in zip(domain.arr,domain.x,strict=True):
        out=plan.allocations(ledger,features)
        allocated.append(out[0])
        good=good and out[3]
    allocation=np.array(allocated)
    charge=domain.u+allocation.sum(axis=-1).transpose(0,2,1)
    debt=(domain.arr-STEP_H*allocation).cumsum(axis=2)
    completion=np.array([debt[:,:,k-1,k] for k in range(1,N+1)])
    good=bool(good and allocation.min()>=-HARD_TOL and charge.max()<=.088+HARD_TOL and
              debt.min()>=-HARD_TOL and np.max(abs(completion))<=HARD_TOL and
              np.max(abs(debt[:,:,-1,:]))<=HARD_TOL)
    return served,charge,good


class Feasible:
    def __init__(self,domain,background_multiplier):
        self.p=domain
        self.background_multiplier=background_multiplier
        self.feeders=[Feeder(background_multiplier, domain.grid.data_root) for _ in domain.worlds]
        self.ratio=self.feeders[0].ratio
        self.base,self.base_valid,self.base_rows,self.upper=self.base_case()
        self.grad=self.site_jacobians()

    def evaluate(self,served,ev,collect=False):
        pcc=[]
        valid=True
        rows=[]
        for j,(grid,world) in enumerate(zip(self.feeders,self.p.worlds,strict=True)):
            grid._compile()
            world_output=[]
            for t in range(N):
                observation=grid.slot(served[j,t],self.p.scale,ev[j,t],world.inputs.weather[t])
                ok=observation["converged"] and observation["voltage_gate_pass"] and observation["line_native_limit_pass"] is True
                world_output.append(observation["PCC_MW"])
                valid=valid and ok
                rows.append({"world":j,"slot":t,"valid":bool(ok),**observation} if collect else
                            {"world":j,"slot":t,"valid":bool(ok),"PCC_MW":observation["PCC_MW"],
                             "voltage_min":observation.get("voltage_min_pu"),"voltage_max":observation.get("voltage_max_pu"),
                             "native_current_limit":observation.get("highest_current_to_native_limit")})
            pcc.append(world_output)
        return np.array(pcc,dtype=float),valid,rows

    def base_case(self):
        p=self.p
        pcc,valid,rows=self.evaluate(p.b,p.ev)
        # An upper bound using only nonnegative passive base consumption and
        # losses, mandatory workload and rigid EV. Heat uses original limits.
        mandatory_it=.04+.16*(p.b-p.f)/p.scale
        ev_due=np.stack([p.arr[:,:,t,t+1] for t in range(N)],axis=1)/STEP_H
        static_floor=DC_FACTOR*self.ratio*mandatory_it.sum(axis=-1)+(p.u+ev_due).sum(axis=-1)
        renewable=self.ratio*p.wind.sum(axis=-1)
        conservative=(pcc - static_floor + renewable)[:,4:16].min(axis=1)
        heat=thermal_ceiling(p.b,p.f,p.scale).min(axis=1)*self.ratio
        return pcc,valid,rows,{E:conservative,H:heat}

    def site_jacobians(self):
        out=[]
        if not self.base_valid:
            return np.empty((self.p.ns,7))
        for i,(grid,w) in enumerate(zip(self.feeders,self.p.worlds,strict=True)):
            fixed_slot=4
            mu=self.p.b[i,fixed_slot].copy()
            charging=self.p.ev[i,fixed_slot].copy()
            weather=w.inputs.weather[fixed_slot]
            ref=grid.active_power(mu,self.p.scale,charging,weather)
            grad=[]
            for j in range(7):
                a,b=mu.copy(),charging.copy()
                step=.001
                if j<3:
                    a[j]+=step*self.p.scale[j]/.16
                else:
                    b[j-3]+=step
                direct=grid.active_power(a,self.p.scale,b,weather)
                grad.append(None if ref is None or direct is None else (direct-ref)/step)
            if None in grad:
                raise ValueError("unverified local P123 slope in a preregistered support path")
            out.append(grad)
        return np.asarray(out)

    def check(self,plan,product,collect=False):
        served,charging,resources=served_and_ev(self.p,plan)
        if not resources:
            return None,None,False,[],None
        pcc,volts,rows=self.evaluate(served,charging,collect=collect)
        hp=self.ratio*IT_HEAT*(.04+.16*served/self.p.scale).sum(axis=-1)
        ref_h=self.ratio*self.p.h_ref
        delivery=self.base-pcc if product==E else hp
        rebound=-delivery if product==E else ref_h-hp
        return delivery[:,4:16].min(axis=1),rebound[:,16:].max(axis=1),bool(volts),rows,pcc


class LocalRows(Allocation):
    def __init__(self,scope,product,mode,q,feedback,ignored,offset):
        p=scope.p
        super().__init__(p,mode,feedback)
        if mode=="recover":
            self.bounds[self.objective]=(-q,0.)
        for w in np.flatnonzero(~ignored):
            for t in range(4,N):
                if product==E:
                    j=scope.grad[w]
                    row=[z for a,x in zip(self.terms[w*N+t],j[:3],strict=True) for z in self.mul(a,x)]
                    row.extend((self.charge[w,t,s],j[3+s]) for s in range(4))
                    rhs=float(j[3:]@p.ev[w,t] - offset[w,t])
                else:
                    factor=scope.ratio*IT_HEAT
                    row=[z for a in self.terms[w*N+t] for z in self.mul(a,-factor)]
                    rhs=scope.ratio*p.h_ref[w,t] if t<16 else 0.
                if mode=="capacity":
                    row.append((self.objective,1 if t<16 else -1))
                elif mode=="fixed":
                    row.append((self.objective,1))
                    rhs+=-q if t<16 else q
                elif t<16:
                    rhs-=q
                else:
                    row.append((self.objective,1))
                self.le(row,rhs)


def select_mask(scope,product,mode,q,feedback,masks,deadline,initial=None):
    p=scope.p
    ceiling=scope.upper[product]
    highest=max(float(ceiling[~mask].min()) for mask,allowed in masks)
    upper=highest if mode=="capacity" else highest-q if mode=="fixed" else 0.
    if mode=="fixed" and upper<-SERVICE_TOL:
        return None,{"status":"EXCLUDED","upper":upper,"lower":None,
                     "proof":"upper bound independent of the proposed local linearization"}
    candidate=initial or p.immediate()
    best=lo=None
    records=[]
    for ignored,allowed in masks:
        if not allowed or perf_counter()>=deadline:
            continue
        if mode=="fixed" and float(ceiling[~ignored].min())-q<-SERVICE_TOL:
            continue
        offset=np.zeros((p.ns,N))
        for _ in range(MAX_ROUNDS):
            if perf_counter()>=deadline:
                break
            response,recover,gate,checks,pcc=scope.check(candidate,product)
            val=(max_certified_objective(response,recover,~ignored,mode,q) if gate else None)
            rec={"candidate_is_valid":gate,"possible_failure_set":np.flatnonzero(ignored).tolist(),
                 "observed_limit_failures":[c for c in checks if not c["valid"]],
                 "actual_found_objective":val,
                 "per_path_response_lower":response.tolist() if response is not None else None,
                 "per_path_rebound_upper":recover.tolist() if recover is not None else None}
            records.append(rec)
            if val is not None and (lo is None or val>lo):
                best,lo=candidate,val
            if (mode=="fixed" and lo is not None and lo>=-SERVICE_TOL) or (lo is not None and abs(upper-lo)<1e-7):
                break
            if pcc is not None and np.all(np.isfinite(pcc)):
                s,ev,_=served_and_ev(p,candidate)
                delta_it=.16*(s-p.b)/p.scale
                estimate=np.einsum("wi,wti->wt",scope.grad[:,:3],delta_it)+np.einsum("wi,wti->wt",scope.grad[:,3:],ev-p.ev)
                offset=pcc-scope.base-estimate
            remain=deadline-perf_counter()
            if remain<=0:
                break
            model=LocalRows(scope,product,mode,q,feedback,ignored,offset)
            candidate,lp=model.solve_once(max(.001,deadline-perf_counter()))
            # The native AC check, never this linearized objective, accepts the plan.
            rec["local_solver"]=lp
            if candidate is None:
                break
        if mode=="fixed" and lo is not None and lo>=-SERVICE_TOL:
            break
        candidate=best or initial or p.immediate()
    return best,{"status":("PASS" if mode=="fixed" and lo is not None and lo>=-SERVICE_TOL else
                          "INTERVAL" if mode=="capacity" and lo is not None else
                          "RECOVERY_WITNESS" if mode=="recover" and lo is not None else "UNKNOWN"),
                 "lower":lo,"upper":upper,"local_solve_is_witness_search_only":True,"rounds":records}


def select_tiers(scope,product,feedback,oracle=None):
    if not scope.base_valid:
        return None,{"state":"INCOMPLETE","reason":"ORIGINAL_P123_MATCHED_REFERENCE_NOT_VALIDATED",
                     "baseline_limit_violations":[c for c in scope.base_rows if not c["valid"]]}
    if oracle is None:
        masks=[(np.zeros(scope.p.ns,dtype=bool),True)]
    else:
        masks,_=admissible_masks(oracle)
    t=perf_counter()
    ca,capacity=select_mask(scope,product,"capacity",None,feedback,masks,t+SOLVE_CAP)
    rows=[]
    selected=None
    for q in LEVELS[product]:
        deadline=perf_counter()+SOLVE_CAP
        plan,info=select_mask(scope,product,"fixed",q,feedback,masks,deadline,initial=ca)
        row={"capacity":q,"fixed":info}
        if info["status"]=="PASS":
            recover,more=select_mask(scope,product,"recover",q,feedback,masks,deadline,initial=plan)
            row["recovery"]=more
            selected=(q,recover or plan)
        rows.append(row)
    if any(r["fixed"]["status"]=="UNKNOWN" for r in rows):
        state,final="INCOMPLETE",None
    else:
        state,final=("SELECTED_POSITIVE",selected) if selected else ("SELECTED_NO_CALL",None)
    return final,{"state":state,"capacity":capacity,"tiers":rows,"elapsed_seconds":perf_counter()-t}
