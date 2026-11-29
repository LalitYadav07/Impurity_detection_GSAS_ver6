import copy
import random
import numpy as np
import pytest

torch=pytest.importorskip('torch')
from benchmarks.structural_campaign import cached_training_checkpoint as C


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=torch.nn.Linear(2,2).requires_grad_(False)
        self.head=torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(2,1))
    def get_extra_state(self):return {'architecture':'synthetic-cached-head/v1'}
    def set_extra_state(self,state):
        if state!=self.get_extra_state():raise ValueError('Wrong architecture')
    def forward(self,x):return self.head(x)


def make(seed=4,lr=.001):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    model=Tiny();opt=torch.optim.AdamW(model.head.parameters(),lr=lr,weight_decay=.0001)
    return model,opt


SCHEDULE=np.arange(24,dtype=np.int64).reshape(6,4)
CONTRACT={'cache':'a'*64,'catalogues':('b'*64,'c'*64),'schedule_order':['x','y','z']}
DATA=torch.arange(48,dtype=torch.float32).reshape(24,2)/48


def steps(model,opt,start,stop):
    for row in SCHEDULE[start:stop]:
        opt.zero_grad(set_to_none=True)
        loss=(model(DATA[row])**2).mean()*(1+random.random()+float(np.random.random()))
        loss.backward();opt.step()


def test_exact_resume_model_adam_rng_and_next_updates(tmp_path):
    torch.set_num_threads(1)
    a,oa=make();steps(a,oa,0,3)
    before=C.fingerprint(a,oa);C.save(tmp_path/'c3',a,oa,completed_updates=3,contract=CONTRACT,schedule=SCHEDULE)
    assert C.fingerprint(a,oa)==before
    steps(a,oa,3,6);expected=C.fingerprint(a,oa)
    b,ob=make(81)
    assert C.restore(tmp_path/'c3',b,ob,contract=CONTRACT,schedule=SCHEDULE)==3
    assert C.fingerprint(b,ob)==before
    steps(b,ob,3,6)
    assert C.fingerprint(b,ob)==expected
    assert all(torch.equal(x,y)for x,y in zip(a.parameters(),b.parameters()))


def test_initial_empty_adam_roundtrip_and_no_encoder_calls(tmp_path):
    a,oa=make();a.encoder.forward=lambda *_:(_ for _ in()).throw(AssertionError('H entered'))
    C.save(tmp_path/'c0',a,oa,completed_updates=0,contract=CONTRACT,schedule=SCHEDULE)
    b,ob=make(9);C.restore(tmp_path/'c0',b,ob,contract=CONTRACT,schedule=SCHEDULE)
    assert not ob.state
    steps(a,oa,0,1)


@pytest.mark.parametrize('what',['contract','schedule','lr','order'])
def test_changed_contract_or_optimizer_rejected_before_state_mutation(tmp_path,what):
    a,oa=make();steps(a,oa,0,3);C.save(tmp_path/'c',a,oa,completed_updates=3,contract=CONTRACT,schedule=SCHEDULE)
    b,ob=make(99,lr=.02 if what=='lr' else .001)
    if what=='order':ob.param_groups[0]['params'].reverse()
    before=C.fingerprint(b,ob)
    contract=dict(CONTRACT,cache='d'*64)if what=='contract'else CONTRACT
    schedule=SCHEDULE[::-1].copy()if what=='schedule'else SCHEDULE
    with pytest.raises(ValueError):C.restore(tmp_path/'c',b,ob,contract=contract,schedule=schedule)
    assert C.fingerprint(b,ob)==before


def test_no_checkpoint_overwrite(tmp_path):
    a,o=make();C.save(tmp_path/'c',a,o,completed_updates=0,contract=CONTRACT,schedule=SCHEDULE)
    with pytest.raises(ValueError,match='overwritten'):C.save(tmp_path/'c',a,o,completed_updates=0,contract=CONTRACT,schedule=SCHEDULE)


def test_incomplete_directory_is_not_admitted(tmp_path):
    (tmp_path/'partial').mkdir()
    with pytest.raises(FileNotFoundError):C.restore(tmp_path/'partial',*make(),contract=CONTRACT,schedule=SCHEDULE)


def test_corrupt_npz_is_not_admitted(tmp_path):
    a,o=make();C.save(tmp_path/'c',a,o,completed_updates=0,contract=CONTRACT,schedule=SCHEDULE)
    with (tmp_path/'c/arrays.npz').open('ab')as f:f.write(b'x')
    with pytest.raises(ValueError,match='bytes'):C.restore(tmp_path/'c',*make(),contract=CONTRACT,schedule=SCHEDULE)


def test_nonfinite_state_cannot_be_saved(tmp_path):
    a,o=make()
    with torch.no_grad():next(a.parameters()).fill_(float('nan'))
    with pytest.raises(ValueError,match='Nonfinite'):C.save(tmp_path/'c',a,o,completed_updates=0,contract=CONTRACT,schedule=SCHEDULE)


def test_adam_step_must_match_committed_schedule(tmp_path):
    a,o=make();steps(a,o,0,2)
    with pytest.raises(ValueError,match='step'):C.save(tmp_path/'c',a,o,completed_updates=3,contract=CONTRACT,schedule=SCHEDULE)


def test_object_metadata_rejected(tmp_path):
    a,o=make()
    with pytest.raises(ValueError,match='metadata'):C.save(tmp_path/'c',a,o,completed_updates=0,contract={'bad':object()},schedule=SCHEDULE)


def test_pending_directory_is_not_a_committed_checkpoint(tmp_path):
    a,o=make();C.save(tmp_path/'c',a,o,completed_updates=0,contract=CONTRACT,schedule=SCHEDULE)
    (tmp_path/'c').rename(tmp_path/'.c.pending-interrupted')
    with pytest.raises(ValueError,match='published'):C.restore(tmp_path/'.c.pending-interrupted',*make(),contract=CONTRACT,schedule=SCHEDULE)
