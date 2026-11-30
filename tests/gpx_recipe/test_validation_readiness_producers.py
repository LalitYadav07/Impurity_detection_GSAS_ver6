"""Stored synthetic logits; no neural model is constructed or evaluated."""
import numpy as np
import torch
from gpx_recipe.preparation import structural_attention_metrics as A,structural_ranker as L,structural_validation_readiness as R

def fixture():
    return torch.tensor([[4.,0.],[4.,0.],[4.,0.]]),np.array([[True,False],[False,True],[False,True]]),np.zeros((3,3,64),np.float32)

def test_attention_capture_reuses_existing_order_and_metric_values(monkeypatch):
    logits,targets,values=fixture();calls=[]
    monkeypatch.setattr(A,'_evaluation_batches',lambda *args,**kw:iter([(np.arange(3),values)]))
    monkeypatch.setattr(A,'forward',lambda model,x:(calls.append('stored')or logits))
    args=(object(),values,targets,np.arange(3),0,1,np.array([1,2]))
    old=A.evaluate(*args);new=A.evaluate(*args,_classification_summary=True);captured=new.pop(R.SUMMARY)
    assert old==new and calls==['stored','stored']
    assert R.classify(captured)['status']=='constant_top1_limitation'

def test_legacy_capture_reuses_existing_order_and_metric_values(monkeypatch):
    logits,targets,values=fixture();calls=[]
    monkeypatch.setattr(L,'batches',lambda *args,**kw:iter([(np.arange(3),values)]))
    def stored(x):calls.append('stored');return logits
    args=(stored,values,targets,np.arange(3),0,1)
    old=L._score_batches(*args);new=L._score_batches(*args,_classes=[1,2]);captured=new.pop(R.SUMMARY)
    assert old==new and calls==['stored','stored']
    assert R.classify(captured)['status']=='constant_top1_limitation'


def test_checkpoint_restore_keeps_selected_summary_not_last(tmp_path):
    import warnings
    from gpx_recipe.preparation import structural_training_checkpoint as C
    a=R.Accumulator([1,2],2);a.add([0,0],[[True,False],[False,True]])
    b=R.Accumulator([1,2],2);b.add([0,1],[[True,False],[False,True]])
    history=[dict(epoch=1,checkpoint_eligible=True,validation=dict(macro_top5=.9,top5=.9,loss=.1,classification_summary=a.finish())),
             dict(epoch=2,checkpoint_eligible=True,validation=dict(macro_top5=.8,top5=.8,loss=.2,classification_summary=b.finish()))]
    def objects():
        model=torch.nn.Linear(2,2)  # Transport fixture only: never forwarded or optimized.
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=3,eta_min=.00001)
        return model,optimizer,scheduler,np.random.default_rng(17),np.zeros(2,bool)
    with torch.random.fork_rng():
        model,opt,scheduler,rng,visited=objects()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            scheduler.step();scheduler.step()
        C.save(tmp_path,'a'*64,model,opt,scheduler,rng,visited,warmup=200,epochs=2,history=history,
            best={k:v.clone()for k,v in model.state_dict().items()},selected_epoch=1,best_key=[-.9,-.9,.1],elapsed_seconds=1.)
        restored=C.restore(tmp_path,'a'*64,*objects(),epochs=3,warmup_steps=200)
        assert restored['history']==history and restored['selected_epoch']==1
        meta=dict(classes=[1,2],weights_sha256='a'*64,input_sha256=['b'*64,'c'*64],selected_epoch=1,history=restored['history'],
            candidates=[dict(id='a'),dict(id='b')],candidate_groups={'a':1,'b':2},class_candidate_ids={'1':['a'],'2':['b']})
        meta['validation_readiness']=R.record_from_model(meta)
        assert meta['validation_readiness']['binding']['input_sha256']==['b'*64,'c'*64]
        assert R.describe(meta)['status']=='constant_top1_limitation'
