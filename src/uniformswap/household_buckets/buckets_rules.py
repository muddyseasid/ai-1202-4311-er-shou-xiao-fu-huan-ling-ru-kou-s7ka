from dataclasses import dataclass
from hashlib import blake2b

from ..primitives import Problem

from .contracts import allow, refuse


def household_bucket(family, group):
    digest = blake2b(digest_size=8, person=b'wardrobe-swap')
    digest.update(f'{family}|{group}'.encode())
    return int.from_bytes(digest.digest(), 'big') % 10_000


@dataclass(frozen=True)
class HandoverRisk:
    receipts: int
    failures: int
    weight: float
    effective: float
    rate: float | None


def _latest(entries):
    """Keep the newest recorded value per receipt across one event kind."""
    chosen = {}
    for item in entries:
        receipt = item['receipt']
        prior = chosen.get(receipt)
        if prior is None or item.get('at', 0) >= prior.get('at', 0):
            chosen[receipt] = item
    return chosen


def handover_risk(signal):
    """Failure risk over receipts that have a matching exposure.

    Each counted outcome is weighted by ``1/propensity``: a failure seen after a
    low-probability exposure stands for more households and must not be diluted
    by the aggregate count. Receipts without an exposure (or whose exposure is
    not yet recorded / later than the outcome) never enter the rate. The Kish
    effective sample size records how much independent evidence the weighted
    count carries, so a single sparse exposure cannot masquerade as a full
    sample.
    """
    if signal is None:
        return HandoverRisk(0, 0, 0.0, 0.0, None)
    exposures = _latest(signal.exposure)
    outcomes = _latest(signal.outcome)
    weight = failure_weight = squares = 0.0
    measured = failed = 0
    for receipt, outcome in outcomes.items():
        exposure = exposures.get(receipt)
        if exposure is None or exposure.get('at', 0) > outcome.get('at', 0):
            continue
        propensity = exposure.get('propensity', 1.0)
        share = 1.0 / propensity if 0 < propensity <= 1 else 1.0
        measured += 1
        weight += share
        squares += share * share
        if not outcome.get('success'):
            failed += 1
            failure_weight += share
    effective = weight * weight / squares if squares else 0.0
    rate = failure_weight / weight if weight else None
    return HandoverRisk(measured, failed, weight, effective, rate)


def evaluate(hits, member, frame, states, intent):
    candidates, trace = {}, []
    for hit in hits:
        arm = hit.row['fields']
        if arm['arm'] in candidates:
            trace.append(refuse(hit, 'DUPLICATE_ARM_DEFINITION'))
        elif member.grade not in arm['grades'] or member.mutual_group != arm['allocation']:
            trace.append(refuse(hit, 'HOUSEHOLD_OUT_OF_STRATUM'))
        else:
            candidates[arm['arm']] = hit
    control = candidates.get('direct')
    treatment = candidates.get('fitting')
    if control is None or treatment is None:
        return trace + [refuse(hit, 'EXPERIMENT_PAIR_INCOMPLETE') for hit in candidates.values()]
    spec = treatment.row['fields']
    bucket = household_bucket(member.household, member.mutual_group)
    risk = handover_risk(states.get(treatment.row['key']))
    reason = 'EXPERIMENT_ARM'
    if member.prior_campaign not in ('none', spec['campaign']):
        reason = 'OTHER_CAMPAIGN_HOLD'
    elif control.row['fields']['weight'] + spec['weight'] != 10_000:
        reason = 'ALLOCATION_NOT_CONSERVED'
    elif risk.rate is not None and risk.effective >= spec['min_events'] and risk.rate >= spec['fail_limit']:
        reason = 'HANDOVER_BREAKER_OPEN'
    pick = treatment if reason == 'EXPERIMENT_ARM' and bucket >= control.row['fields']['weight'] else control
    result = allow(pick, reason, 1, active_route=pick.row['fields']['arm'], bucket=bucket, receipts=risk.receipts,
                   failures=risk.failures, failure_rate=risk.rate, effective_receipts=round(risk.effective, 6),
                   evidence_weight=round(risk.weight, 6), allocation_group=member.mutual_group)
    trace.extend(refuse(hit, 'OTHER_ARM_ASSIGNED') for hit in candidates.values() if hit is not pick)
    return [result, *trace]



def uniform_allocation(hit, requirements, frame):
    """Displayed traffic uses the same basis points as deterministic assignment."""
    listing = hit.row
    row = listing['fields']
    value = row['weight']/100
    return {
        'traffic_percent': round(value, 6),
        'published_weight': row['weight'],
        'listing_revision': listing['revision'],
        'record_opens': listing['opens'],
        'record_closes': listing['closes'],
    }


def verify_need(self):
    if self.grade not in ('jr','sr'):
        raise Problem('UNKNOWN_SCHOOL_GRADE')



def handover_disposition(requirements, confirmed, excluded):
    review = {
        'requested_grade': requirements.grade,
        'mutual_group': requirements.mutual_group,
        'prior_route': requirements.prior_campaign,
    }
    effects = {reason:0 for reason in ('HOUSEHOLD_OUT_OF_STRATUM', 'EXPERIMENT_PAIR_INCOMPLETE')}
    measurements = {}
    for decision in confirmed:
        part = decision.details.get('receipts')
        if part is not None:
            measurements[decision.hit.row['key']] = part
    for deferred in excluded:
        restriction = deferred.reason
        if restriction in effects:
            effects[restriction] += 1
    review['dispositions'] = effects
    review['observed_receipts'] = measurements
    review['material_checks_complete'] = all(item.hit.row['revision']>0 for item in confirmed)
    return {'wardrobe_handoff':review}
