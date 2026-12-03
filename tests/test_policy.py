from dataclasses import replace
from unittest import TestCase

from uniformswap.swap_launches.service import head
from uniformswap.household_lookup.service import prepare
from uniformswap.garment_lookup.service import retrieve
from uniformswap.household_buckets.service import decide
from uniformswap.household_buckets.buckets_rules import handover_risk
from uniformswap.handover_health.contracts import Signal
from uniformswap.handover_health.service import snapshot
from uniformswap.primitives import Problem, RequestFrame
from tests import Workspace


class TestDecision(Workspace):
    def choose(self, *, facts=None, altered=None, at=None):
        with self.desk.store.transaction() as tx:
            edition=head(tx)
            live=snapshot(tx,edition,self.at if at is None else at)
        frame=RequestFrame.read({**self.case['normal'],'facts':facts or self.case['normal']['facts'],
                                'at':self.at if at is None else at},self.reader)
        terms=prepare(frame,edition)
        supply=retrieve(terms,edition,frame,live)
        if altered is not None:
            hits=[]
            for hit in supply.hits:
                row=hit.row
                if row['key']=='desk-a':
                    row={**row,'fields':{**row['fields'],**altered}}
                hits.append(replace(hit,row=row))
            supply=replace(supply,hits=tuple(hits))
        return decide(supply,live,frame,terms),supply

    def test_business_rules_select_expected_result(self):
        self.install_catalog()
        self.install_observations()
        choices, evidence=self.choose()
        self.assertGreater(len(evidence.hits),0)
        self.assertEqual(choices.allowed[0].reason,self.case['expect']['baseline'])
        self.assertTrue(choices.allowed[0].details)

    def test_experiment_pair_incomplete(self):
        self.install_catalog()
        self.install_observations()
        choices, _ = self.choose(facts={**self.case['normal']['facts'], **{'grade': 'sr'}})
        self.assertIn('EXPERIMENT_PAIR_INCOMPLETE',{entry.reason for entry in choices.withheld})

    def test_domain_signal_changes_fulfillment_or_visible_results(self):
        self.install_catalog()
        self.install_observations()
        before,_=self.choose()
        for event in self.case['after']:
            self.desk.update(event)
        after,_=self.choose(at=self.at+90)
        evidence = [(r.hit.row['key'],r.reason,r.details) for r in after.allowed]
        previous = [(r.hit.row['key'],r.reason,r.details) for r in before.allowed]
        self.assertNotEqual(evidence,previous)
        self.assertEqual(after.allowed[0].reason, 'HANDOVER_BREAKER_OPEN')

    def test_each_candidate_has_exactly_one_disposition(self):
        self.install_catalog()
        self.install_observations()
        choices, supply=self.choose()
        accepted=[entry.hit.row['key'] for entry in (*choices.allowed,*choices.withheld)]
        self.assertCountEqual(accepted,[hit.row['key'] for hit in supply.hits])
        self.assertTrue(all(hit.hit.edition==1 for hit in choices.allowed))

    def test_rejects_unknown_request_facts(self):
        self.install_catalog()
        with self.assertRaisesRegex(Problem,'UNKNOWN_QUERY_FACT'):
            self.choose(facts={**self.case['normal']['facts'],'undefined-runtime-fact':123})

    def test_empty_query_evidence_does_not_admit_out_of_domain_candidate(self):
        self.install_catalog()
        request={**self.case['normal'],'query':'zxqvvpermuted','request':'foreign-input'}
        result=self.desk.lookup(request,self.reader)
        self.assertEqual(result['rows'],[])
        self.assertEqual(result['metrics']['considered'],0)


def exposure(receipt, propensity, at, arm='fitting'):
    return {'receipt':receipt,'propensity':propensity,'arm':arm,'at':at}


def outcome(receipt, success, at):
    return {'receipt':receipt,'success':success,'at':at}


class TestHandoverRisk(TestCase):
    def test_failure_behind_a_rarer_exposure_carries_more_weight(self):
        state=Signal(exposure=[exposure('common',1.0,1),exposure('rare',0.1,2)],
                     outcome=[outcome('common',True,3),outcome('rare',False,4)])
        risk=handover_risk(state)
        self.assertEqual((risk.receipts,risk.failures),(2,1))
        self.assertEqual(risk.rate,10/11)

    def test_one_sparse_exposure_does_not_look_like_a_full_sample(self):
        state=Signal(exposure=[exposure('only',0.1,1)],outcome=[outcome('only',False,2)])
        risk=handover_risk(state)
        self.assertEqual(risk.rate,1.0)
        self.assertAlmostEqual(risk.effective,1.0)

        whole=Signal(exposure=[exposure(f'r{i}',0.5,i) for i in range(4)],
                     outcome=[outcome(f'r{i}',False,i+10) for i in range(4)])
        self.assertAlmostEqual(handover_risk(whole).effective,4.0)

    def test_receipt_without_its_exposure_is_not_counted(self):
        state=Signal(exposure=[exposure('known',0.5,1)],
                     outcome=[outcome('known',True,2),outcome('orphan',False,3)])
        risk=handover_risk(state)
        self.assertEqual((risk.receipts,risk.failures),(1,0))
        self.assertEqual(risk.rate,0.0)
        self.assertEqual(handover_risk(None).rate,None)

    def test_exposure_newer_than_the_outcome_does_not_qualify(self):
        state=Signal(exposure=[exposure('late',0.5,9)],outcome=[outcome('late',False,4)])
        self.assertEqual(handover_risk(state).receipts,0)


class TestBreakerUsesWeightedEvidence(Workspace):
    def note(self, kind, label, at, **data):
        return {'event':f'{kind}-{label}','target':'desk-b','revision':1,'kind':kind,'at':at,'data':data}

    def exposed(self, receipt, at, propensity=0.9):
        return self.note('exposure',receipt,at,receipt=receipt,arm='fitting',propensity=propensity)

    def judged(self, receipt, at, success):
        return self.note('outcome',receipt,at,receipt=receipt,success=success)

    def breaker(self, request):
        self.install_catalog()
        return self.desk.lookup(request,self.reader)['rows'][0]['reason']

    def test_rare_exposure_failure_alone_does_not_stop_the_fitting_route(self):
        # A single 10% exposure followed by a failure is one household's evidence;
        # it must not read as a fully-sampled 100% failure rate.
        self.install_catalog()
        self.desk.update(self.exposed('r1',self.at+1,propensity=0.1))
        self.desk.update(self.judged('r1',self.at+2,False))
        row=self.desk.lookup({**self.case['normal'],'request':'sparse','at':self.at+90},self.reader)['rows'][0]
        self.assertEqual(row['reason'],'EXPERIMENT_ARM')
        self.assertEqual(row['details']['failure_rate'],1.0)
        self.assertAlmostEqual(row['details']['effective_receipts'],1.0)

    def test_failure_without_a_matching_exposure_is_ignored(self):
        # The write guard already rejects an outcome that has no exposure; the
        # estimator additionally keeps such a receipt out of the rate.
        self.install_catalog()
        with self.assertRaisesRegex(Problem,'OUTCOME_WITHOUT_PRIOR_EXPOSURE'):
            self.desk.update(self.judged('ghost',self.at+3,False))
        for receipt in ('r1','r2'):
            self.desk.update(self.exposed(receipt,self.at+1))
            self.desk.update(self.judged(receipt,self.at+2,True))
        row=self.desk.lookup({**self.case['normal'],'request':'orphan','at':self.at+90},self.reader)['rows'][0]
        self.assertEqual(row['reason'],'EXPERIMENT_ARM')
        self.assertEqual(row['details']['failures'],0)

    def test_enough_weighted_evidence_still_opens_the_breaker(self):
        self.install_catalog()
        for receipt in ('r1','r2'):
            self.desk.update(self.exposed(receipt,self.at+1))
            self.desk.update(self.judged(receipt,self.at+2,False))
        row=self.desk.lookup({**self.case['normal'],'request':'opens','at':self.at+90},self.reader)['rows'][0]
        self.assertEqual(row['reason'],'HANDOVER_BREAKER_OPEN')
        self.assertAlmostEqual(row['details']['effective_receipts'],2.0)
