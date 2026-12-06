"""Bounded-loss primitives called by the C2 behavior study.

The caller supplies the loss, data split and distribution sensitivity.
"""
from dataclasses import dataclass
import math


def finite(values):
    values=tuple(float(x) for x in values)
    if not all(math.isfinite(x) for x in values):raise ValueError('nonfinite input')
    return values


@dataclass(frozen=True)
class Batch:
    ids: tuple[str,...]
    values: tuple[float,...]
    policy_id: str
    resolution: str='15min'
    def __post_init__(self):
        if len(self.ids)!=len(self.values) or len(set(self.ids))!=len(self.ids):raise ValueError('record identity mismatch')
        finite(self.values)


def coverage_majorant(score:float,threshold:float)->float:
    """I{score>threshold} <= min(1,score/threshold), Lipschitz 1/threshold.

    Candidate loss definition. Adopting it changes calibration meaning and requires
    approval; this function does not overwrite any legacy loss record.
    """
    score,threshold=finite([score,threshold])
    if score<0 or threshold<=0:raise ValueError('nonnegative score / positive threshold required')
    return min(1.0,score/threshold)


def prc_audit(*,current_policy,candidate_policy,current_theta,candidate_theta,
              generation_ids,safety:Batch,loss_function,alpha,delta,distribution_lipschitz,
              loss_lipschitz,trust_radius,event_active=False):
    if event_active:raise ValueError('policy cannot update during an event')
    if set(generation_ids)&set(safety.ids):raise ValueError('generation/safety records overlap')
    if safety.policy_id!=current_policy:raise ValueError('safety distribution does not match deployed policy')
    if not callable(loss_function):raise ValueError('candidate loss function must be fixed before safety evaluation')
    losses=finite(loss_function(x) for x in safety.values);a=finite(current_theta);b=finite(candidate_theta)
    if len(a)!=len(b) or len(losses)!=len(safety.ids) or not losses:raise ValueError('audit dimensions / samples')
    if any(x<0 or x>1 for x in losses) or not 0<alpha<1 or not 0<delta<1:raise ValueError('bounded loss / risk / confidence')
    ld,ll,trust_radius=finite([distribution_lipschitz,loss_lipschitz,trust_radius])
    if min(ld,ll,trust_radius)<0:raise ValueError('negative sensitivity or radius')
    distance=math.dist(a,b)
    empirical=math.fsum(losses)/len(losses)
    sampling=math.sqrt(math.log(1/delta)/(2*len(losses)))
    shift=ld*ll*distance
    upper=min(1.0,empirical+sampling+shift)
    accepted=distance<=trust_radius and upper<=alpha
    return dict(accepted=accepted,deployed_policy=candidate_policy if accepted else current_policy,
                empirical=empirical,sampling_margin=sampling,distribution_shift=shift,upper=upper,
                alpha=alpha,delta=delta,scope='mean loss; event bound only with a proved majorant')


def binomial_cdf(k:int,n:int,p:float)->float:
    if not 0<=k<=n:raise ValueError('invalid binomial count')
    if p<=0:return 1.0
    if p>=1:return float(k==n)
    terms=[math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1)+j*math.log(p)+(n-j)*math.log1p(-p) for j in range(k+1)]
    largest=max(terms)
    return min(1.0,math.exp(largest)*math.fsum(math.exp(x-largest) for x in terms))


def exact_binomial_upper(failures:int,n:int,delta:float)->float:
    """One-sided exact binomial bound. Empty groups cannot be certified."""
    if not isinstance(n,int) or not isinstance(failures,int) or not 0<=failures<=n or not 0<delta<1:raise ValueError('binomial domain')
    if n==0 or failures==n:return 1.0
    if failures==0:return -math.expm1(math.log(delta)/n)
    lo,hi=0.0,1.0
    for _ in range(90):
        mid=(lo+hi)/2
        if binomial_cdf(failures,n,mid)>delta:lo=mid
        else:hi=mid
    return hi
