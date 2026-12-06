"""Optimize complete-window chance constraints on the original physical rows."""
from dataclasses import asdict
from fractions import Fraction
from time import perf_counter

import numpy as np

from .bank import ALPHA, N, record
from .fixed_gate import write_json as write_new
from .products import E, H, LEVELS, thermal_ceiling
from .synthesis import (Domain, Model, RadialGrid, DistFlowCuts, DC_BUSES, EV_BUSES,
                       DC_FACTOR, Q_DC, Q_EV, IT_HEAT, STEP_H, SERVICE_TOL,
                       DUAL_PAD_MW, MAX_ROUNDS, SOLVE_CAP, REPORTING_GAP_MW)
from .flex import FlexPlan
from .fixed_gate import exact_fixed
from .chance_transport import EmpiricalChance, WassersteinChance, SinkhornChance, whole_window_cost


def risk_models(forecaster, forecast, calibration):
    w = np.full(len(forecast.scenarios), 1./len(forecast.scenarios))
    if len(w) != 32:
        raise ValueError("registered empirical support has 32 complete paths")
    inputs = forecaster.inputs
    x = np.array([z.features/forecaster.scale_vector for z in forecast.scenarios])
    behavior = np.array([inputs.atoms[forecast.clock,z.kind].ravel()/inputs.behavior_scale
                         for z in forecast.scenarios])
    # Mean across standardized weather/work coordinates and full-ledger
    # L1 across vehicle coordinates use the same units in both transport models.
    costs = whole_window_cost(x.reshape(len(w),-1),behavior*behavior.shape[1])
    off_diagonal = costs[~np.eye(len(w),dtype=bool)]
    if off_diagonal.min() <= 0:
        raise ValueError("indistinguishable support atoms require registered mass aggregation")
    radius = float(ALPHA)*calibration["median_heldout_analog_L1"]
    epsilon = float(off_diagonal.min()/np.log(4*len(w)))
    entropic = SinkhornChance(w,costs,epsilon,radius/epsilon,w)
    return {"R1":EmpiricalChance(w),"R2":WassersteinChance(w,costs,radius),"R3":entropic}, {
        "same_complete_event_error_ceiling":str(ALPHA),"normalized_cost":costs.tolist(),
        "empirical_probability":w.tolist(),"sinkhorn_reference_measure":w.tolist(),
        "wasserstein_radius":radius,"entropy_epsilon":epsilon,
        "sinkhorn_original_transport_radius":entropic.transport_radius,"sinkhorn_KL_radius":entropic.kl_radius}


def admissible_masks(oracle):
    """Monotone exact enumeration of possible chance-feasible failure sets.

    This support has weights 1/32. Under the registered entropy smoothing
    the Gibbs diagonal exceeds 0.8, so two failed paths exceed alpha even
    under the center law. Verify that before using the singleton reduction.
    """
    n = len(oracle.weights)
    mask = np.zeros(n,dtype=bool)
    if isinstance(oracle,SinkhornChance):
        marg = oracle.weights @ np.exp(oracle.log_kernel)
    else:
        marg = oracle.weights
    if np.sort(marg)[:2].sum() <= float(ALPHA):
        raise ValueError("registered singleton reduction does not cover this finite ambiguity set")
    singletons=[]
    masks=[(mask.copy(),True)]
    for i in range(n):
        mask[i]=True
        risk=oracle.risk(mask)
        inside=Fraction(str(risk.upper))<=ALPHA
        outside=Fraction(str(risk.lower))>ALPHA
        singletons.append({"scenario":i,"lower":risk.lower,"upper":risk.upper,
                           "closed_admissible":inside,"excluded":outside})
        if not outside:
            masks.append((mask.copy(),inside))
        mask[i]=False
    return masks,{"center_two_smallest_total_mass":float(np.sort(marg)[:2].sum()),
                  "singleton_risks":singletons,"total_outer_masks":len(masks)}


class ScenarioModel(Model):
    def __init__(self,domain,product,mode,feedback,q,ignored):
        self.ignored=ignored
        super().__init__(domain,product,mode,feedback,q)

    def service(self,row,w,t,rhs):
        if not self.ignored[w]:
            super().service(row,w,t,rhs)


def branch_ceiling(domain,product):
    if product==H:
        ceiling=thermal_ceiling(domain.b,domain.f,domain.scale)
    else:
        floor_ev=np.stack([domain.arr[:,:,t,t+1] for t in range(N)],axis=1)/STEP_H
        floor=domain.grid.injection(domain.b-domain.f,domain.scale,domain.u+floor_ev,domain.wind)
        cut=DistFlowCuts(domain.grid).support(floor)
        dc=cut.p[...,DC_BUSES]*DC_FACTOR+cut.q[...,DC_BUSES]*Q_DC
        ev=cut.p[...,EV_BUSES]+cut.q[...,EV_BUSES]*Q_EV
        if min(dc.min(),ev.min())<=0:
            raise ValueError("single-slot upper bound needs monotone controllable injection")
        ceiling=(domain.ref["upper"]-cut.at(floor))[:,4:16]
    return ceiling.min(axis=1)+DUAL_PAD_MW


def physical_ranges(domain,product,plan):
    injection,active,health,ev=domain.evaluate(plan)
    if product==E:
        delivery=domain.ref["lower"]-active["upper"]
        rebound=-delivery
    else:
        delivery=IT_HEAT*(.04+.16*domain.served(plan)/domain.scale).sum(axis=-1)
        rebound=domain.h_ref-delivery
    return (injection,delivery[:,4:16].min(axis=1),rebound[:,16:].max(axis=1),health,
            bool(health["physical_pass"] and domain.reference_physical))


def max_certified_objective(delivery,rebound,keep,mode,q):
    if mode=="capacity":
        lo=float(delivery[keep].min())
        return lo if lo>=max(0.,float(rebound[keep].max())) else None
    if mode=="fixed":
        return float(min(delivery[keep].min()-q,q-rebound[keep].max()))
    value=max(0.,float(rebound[keep].max()))
    return -value if delivery[keep].min()>=q-SERVICE_TOL and value<=q+SERVICE_TOL else None


def solve_branch(domain, product, mode, feedback, q, ignored, upper, deadline, start_plan):
    """Reuse the original outer AC cuts and protected LP bound on each branch."""
    keep=~ignored
    model=ScenarioModel(domain,product,mode,feedback,q,ignored)
    model.cut(domain.in_ref)
    best=None
    best_detail=None
    lo=None
    history=[]

    def accept(plan):
        nonlocal best,best_detail,lo
        inj,d,r,physical,good=physical_ranges(domain,product,plan)
        value=max_certified_objective(d,r,keep,mode,q) if good else None
        if value is not None and (lo is None or value>lo):
            best,lo=plan,value
            best_detail={"min_delivery":float(d[keep].min()),"max_rebound":float(r[keep].max()),
                         "per_path_response":d.tolist(),"per_path_rebound":r.tolist(),"physical":physical}
        return inj

    if start_plan is not None:
        model.cut(accept(start_plan))
    elif mode=="capacity":
        immediate=domain.immediate()
        accept(immediate)
        if product==E and lo is None:
            # Under matched NO_CALL the exact PCC difference is identically zero.
            lo=0.
            best=immediate
    for i in range(MAX_ROUNDS):
        if mode=="fixed" and lo is not None and lo>=-SERVICE_TOL:
            break
        if mode!="fixed" and lo is not None and upper-lo<=REPORTING_GAP_MW:
            break
        remain=deadline-perf_counter()
        if remain<=0:
            break
        if product==E and mode=="capacity" and i==4 and upper-max(0.,lo or 0.)>REPORTING_GAP_MW:
            model.inset(min(.0002,max(0.,.10*upper)))
        derived,info=model.solve_once(remain)
        info["witness_only_inset_MW"]=model.capacity_guard
        history.append(info)
        if derived is None:
            break
        if not model.capacity_guard:
            upper=min(upper,info["outer_upper"])
        next_injection=accept(derived)
        if mode=="fixed" and upper<-SERVICE_TOL:
            break
        if product==H:
            break
        model.cut(next_injection)
    if lo is not None and lo>upper+max(DUAL_PAD_MW,1e-8):
        # Conflicting numerical evidence is never treated as an exclusion.
        return None,None,None,{"error":"BOUND_CONFLICT","lower_candidate":lo,"upper_candidate":upper,"rounds":history}
    return best,lo,upper,{"ignored":np.flatnonzero(ignored).tolist(),"lower":lo,
                           "upper":upper,"witness":best_detail,"rounds":history}


def optimize(domain,product,masks,feedback,mode,q,ceilings,budget=SOLVE_CAP,deadline=None,initial=None):
    start=perf_counter()
    deadline=start+budget if deadline is None else deadline
    if not domain.reference_physical:
        return None,{"status":"INVALID_MATCHED_REFERENCE","upper":None,"lower":None,"branches":[]}
    if mode=="recover":
        queued=[(0.,mask,exact) for mask,exact in masks]
    else:
        queued=[(float(ceilings[~mask].min())-(q or 0.),mask,exact) for mask,exact in masks]
    queued.sort(key=lambda item:-item[0])
    branches=[]
    bounds=[]
    best=None
    best_result=None
    lo=None
    for upper,mask,allowed in queued:
        if perf_counter()>=deadline or (mode!="fixed" and lo is not None and upper-lo<=REPORTING_GAP_MW) or (
                mode=="fixed" and (lo is not None and lo>=-SERVICE_TOL or upper < -SERVICE_TOL)):
            bounds.append(upper)
            continue
        plan,lower,bound,rec=solve_branch(domain,product,mode,feedback,q,mask,upper,
                                         deadline,best if best is not None else initial)
        bounds.append(upper if bound is None else bound)
        branches.append(rec)
        if allowed and lower is not None and (lo is None or lower>lo):
            best,lo,best_result=plan,lower,rec
    upper=max(bounds)
    if mode=="fixed":
        state="PASS" if lo is not None and lo>=-SERVICE_TOL else "EXCLUDED" if upper<-SERVICE_TOL else "UNKNOWN"
    elif mode=="capacity":
        state="INTERVAL" if lo is not None else "UPPER_ONLY"
    else:
        state="BOUNDED" if lo is not None and upper-lo<=REPORTING_GAP_MW else "UNKNOWN_RECOVERY_OPTIMUM"
    return best,{"status":state,"upper":upper,"lower":lo,"mode":mode,"witness":best_result,
                 "elapsed_seconds":perf_counter()-start,"evaluated_branch_count":len(branches),
                 "admissible_or_outer_branch_count":len(queued),"branches":branches}


def select(folder,method,domain,product,oracle=None):
    if oracle is None:
        masks=[(np.zeros(domain.ns,dtype=bool),True)]
        analytic={"total_outer_masks":1,"meaning":"every path admitted to this method's domain must pass"}
    else:
        masks,analytic=admissible_masks(oracle)
    feedback=method in ("R1","R2","R3","R5")
    upper=branch_ceiling(domain,product)
    cap_plan,capacity=optimize(domain,product,masks,feedback,"capacity",None,upper)
    tiers=[]
    for j,q in enumerate(LEVELS[product],1):
        deadline=perf_counter()+SOLVE_CAP
        plan,first=optimize(domain,product,masks,feedback,"fixed",q,upper,deadline=deadline,initial=cap_plan)
        action=f"{product}_QLEVEL_{j}"
        row={"q_MW_or_MWth":q,"action_id":action,"primary":first}
        if first["status"]=="PASS":
            replacement,recover=optimize(domain,product,masks,feedback,"recover",q,upper,deadline=deadline,initial=plan)
            row["recovery"]=recover
            if replacement is not None:
                plan=replacement
            _,delivery,rebound,physical,verified=physical_ranges(domain,product,plan)
            bad=(delivery<q-SERVICE_TOL)|(rebound>q+SERVICE_TOL)
            model_risk=oracle.risk(bad).upper if oracle else float(bad.any())
            row["witness"]={"physics":physical,"complete_path_service_failures":bad.tolist(),
                            "risk_upper":model_risk,
                            "max_active_response_lower_MW_or_MWth":float(delivery[~bad].min()) if not bad.all() else None,
                            "max_active_rebound_upper_MW_or_MWth":float(rebound[~bad].max()) if not bad.all() else None}
            risk_ok=Fraction(str(model_risk))<=ALPHA if oracle else model_risk==0.
            if verified and risk_ok:
                inliers=domain if not bad.any() else Domain(
                    [w for w,fail in zip(domain.worlds,bad,strict=True) if not fail],
                    # Reconstruct the forecast passed to released() for this subset.
                    domain.benchmark_forecast,domain.benchmark_norm,domain.grid)
                row["independent_original_AC"]=exact_fixed(inliers,plan,product,q,folder/f"AC_GATE_{j}.csv")
            if row.get("independent_original_AC",{}).get("gate_pass"):
                path=folder/f"PLAN_{j}.json"
                write_new(path,asdict(plan))
                row["plan"]=record(path)
                row["state"]="PHYSICAL_ADMITTED"
            else:
                row["state"]="INCOMPLETE"
                row["reason"]="SAVED_WITNESS_FAILED_ORIGINAL_WINDOW_OR_RISK"
        elif first["status"]=="EXCLUDED":
            row["state"]="EXCLUDED_UNDER_METHOD"
        else:
            row["state"]="INCOMPLETE"
        tiers.append(row)
    best=next((r for r in reversed(tiers) if r["state"]=="PHYSICAL_ADMITTED"),None)
    unfinished=any(r["state"]=="INCOMPLETE" for r in tiers)
    state="INCOMPLETE" if unfinished else "SELECTED_NO_CALL" if best is None else "SELECTED_POSITIVE"
    if state != "SELECTED_POSITIVE":
        best=None
    return {"product":product,"method":method,"state":state,"q_MW_or_MWth":best["q_MW_or_MWth"] if best else None,
            "action_id":best["action_id"] if best else None,"selected_plan":best["plan"] if best else None,
            "capacity":capacity,"tiers":tiers,"method_finite_chance_set":analytic,
            "per_path_necessary_response_upper_MW_or_MWth":upper.tolist()}
