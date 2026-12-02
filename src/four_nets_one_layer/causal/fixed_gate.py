"""Independent fixed-injection P33 gate, without archive or process state."""
import copy
from decimal import Decimal
import json
import math
from types import SimpleNamespace

import numpy as np
from pypower.ext2int import ext2int
from pypower.makeYbus import makeYbus
from pypower.makeSbus import makeSbus
from pypower.idx_bus import VM, VA, BASE_KV
from pypower.idx_brch import F_BUS, T_BUS, PF, QF, PT, QT

from .. import coupled_dryrun_v5_1 as original
from .bank import N
from .flex import SERVICE_TOL
from .products import E


def table(path, rows):
    """Write one explicitly requested fixed-injection witness table."""
    import csv

    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nonlinear_metrics(result,success):
    if not success:return dict(equation_residual=None,voltage_excess=None,current_excess=None,pass_gate=False)
    internal=ext2int(copy.deepcopy(result))
    Y,_,_=makeYbus(internal['baseMVA'],internal['bus'],internal['branch'])
    bus=internal['bus'];voltage=bus[:,VM]*np.exp(1j*np.pi/180*bus[:,VA])
    mismatch=voltage*np.conj(Y@voltage)-makeSbus(internal['baseMVA'],bus,internal['gen'])
    equation=float(max(np.max(np.abs(mismatch.real)),np.max(np.abs(mismatch.imag))))
    voltage_excess=float(max(0,.95-float(np.min(bus[:,VM])),float(np.max(bus[:,VM]))-1.05))
    branch=internal['branch'];fb=branch[:,F_BUS].astype(int);tb=branch[:,T_BUS].astype(int)
    amps_from=np.hypot(branch[:,PF],branch[:,QF])*1000/(math.sqrt(3)*bus[fb,BASE_KV]*bus[fb,VM])
    amps_to=np.hypot(branch[:,PT],branch[:,QT])*1000/(math.sqrt(3)*bus[tb,BASE_KV]*bus[tb,VM])
    current_excess=float(max(0,np.max(amps_from)/300-1,np.max(amps_to)/300-1))
    return dict(equation_residual=equation,voltage_excess=voltage_excess,current_excess=current_excess,
        maximum_branch_current_A=float(max(np.max(amps_from),np.max(amps_to))),
        normalization=dict(equation='per-unit power balance on10MVA',voltage='positive pu magnitude excess',current='positive I/300A-1'),
        pass_gate=equation<=1e-7 and voltage_excess<=5e-6 and current_excess<=5e-6)


def write_json(path,value):
    def convert(x):
        if isinstance(x,Decimal):
            return str(x)
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x))
    text=json.dumps(value,default=convert,ensure_ascii=False,indent=2,allow_nan=False)
    with path.open("x",encoding="utf-8",newline="\n") as out:
        out.write(text+"\n")


def exact_fixed(domain,plan,product,q,path=None):
    """Read-only original fixed injection check; no control is redispatched."""
    _,z,ev=domain.facts(plan,product,q)
    served=domain.served(plan)
    settings = original.ppoption(VERBOSE=0, OUT_ALL=0, PF_TOL=1e-10, PF_MAX_IT=100)
    flags=[]
    modes=[[1]*N for _ in range(3)]
    for j,w in enumerate(domain.worlds):
        view = SimpleNamespace(inputs=w.inputs, case=domain.grid.case)
        out={"compute_service_gpu_h":served[j].T.tolist(),"ev_charge_mw":ev[j].T.tolist(),"server_on":modes}
        ref={"compute_service_gpu_h":domain.b[j].T.tolist(),"ev_charge_mw":domain.ev[j].T.tolist(),"server_on":modes}
        for t in range(N):
            results=[original.runpf(original._build_ac_case(view,r,t),settings) for r in (out,ref)]
            checks=[nonlinear_metrics(r,s) for r,s in results]
            p=[float(r["gen"][0,1]) if s else None for r,s in results]
            diff=p[1]-p[0] if None not in p else None
            h=original.HEAT_CAPTURE_FRACTION*(1+1/(original.HEAT_PUMP_COP-1))*(
                .04+.16*served[j,t]/domain.scale).sum()
            deliver=diff if product==E else float(h)
            rebound=(-diff if diff is not None else None) if product==E else float(domain.h_ref[j,t]-h)
            flags.append({"source":w.index+1,"policy_atom":w.kind,"slot":t,"active_pcc_MW":p[0],"reference_pcc_MW":p[1],
                          "original_AC_solved":all(s for _,s in results),"original_AC_pass":all(v["pass_gate"] for v in checks),
                          "response_MW":deliver if 4<=t<16 else None,"rebound_MW":rebound if t>=16 else None})
    if path is not None:
        table(path,flags)
    response=[x["response_MW"] for x in flags if 4<=x["slot"]<16]
    rebound=[x["rebound_MW"] for x in flags if x["slot"]>=16]
    low=min(response) if None not in response else None
    high=max(rebound) if None not in rebound else None
    solved=all(x["original_AC_solved"] for x in flags)
    ref=z["reference_pass"]
    hard_violation=(not z["EV_arrival_departure_energy_ok"] or z["EV_violations_station_slots"]>0
                    or z["DC_failed_slots"]>0 or any(x["original_AC_solved"] and not x["original_AC_pass"] for x in flags))
    service_fail=(low is not None and low<q-SERVICE_TOL) or (high is not None and high>q+SERVICE_TOL)
    status=("INVALID_MATCHED_REFERENCE" if not ref else "FAILURE" if hard_violation or service_fail else
            "PASS" if solved and None not in (low,high) else "UNKNOWN")
    return {"status":status,"gate_pass":status=="PASS","known_hard_violation":hard_violation,
            "known_service_violation":bool(service_fail),"exact_response_low_MW":low,"exact_rebound_high_MW":high,
            "original_fixed_AC_solved":solved,"physical":z,"original_AC_slots":len(flags)}
