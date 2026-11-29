"""Research-only three-curve encoder with local and global softmax attention.

This is a capacity/inductive-bias hypothesis, not a qualified replacement.
Local peak features and window attention precede global pooling. Four learned
queries gather the resulting global features instead of one flattened coarse
grid. Exactly BEFORE, CURRENT and signed DIFFERENCE enter the model.
"""
import math

ARCHITECTURE = 'three-curve-hierarchical-local-global-softmax/research-v1'
WIDTH = 64
HEADS = 4
WINDOW = 32
GLOBAL_TOKENS = 256
GLOBAL_BLOCKS = 2
QUERIES = 4
FEATURES = 128


def description():
    return dict(architecture=ARCHITECTURE, channels=['BEFORE','CURRENT','CURRENT-minus-BEFORE'],
                convolution_width=WIDTH, local_window_tokens=WINDOW, attention_heads=HEADS,
                maximum_global_tokens=GLOBAL_TOKENS, global_attention_blocks=GLOBAL_BLOCKS,
                pooling_queries=QUERIES, embedding_features=FEATURES,
                amplitude_normalization='shared BEFORE/CURRENT RMS; signed difference not independently amplified',
                invalid_input_policy='zero before arithmetic; discard convolution locations touching invalid bins',
                position_convention='input physical-grid bin centers normalized across the declared fixed Q interval',
                additional_input_channels=0, pretrained_weights=False, accuracy_qualified=False,
                legacy_checkpoint_compatible=False, candidate_pruning_authorized=False)


def network(class_count):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from gpx_recipe.preparation.structural_attention_pool import masked_adaptive
    if type(class_count) is not int or not 1 <= class_count <= 4096:
        raise ValueError('A bounded explicit class vocabulary is required')

    def erode(valid, layer):
        invalid = F.max_pool1d((~valid).float()[:,None,:], layer.kernel_size,
                             stride=layer.stride, padding=layer.padding)
        return invalid[:,0,:] == 0

    class PeakResidual(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(WIDTH)
            self.conv1 = nn.Conv1d(WIDTH, WIDTH, 5, padding=2)
            self.conv2 = nn.Conv1d(WIDTH, WIDTH, 3, padding=1)
        def forward(self, values, valid):
            residual = values
            values = self.norm(values.transpose(1,2)).transpose(1,2)
            values = values.masked_fill(~valid[:,None,:], 0.)
            values = F.gelu(self.conv1(values)); valid = erode(valid, self.conv1)
            values = values.masked_fill(~valid[:,None,:], 0.)
            values = self.conv2(values); valid = erode(valid, self.conv2)
            return F.gelu(values+residual).masked_fill(~valid[:,None,:], 0.), valid

    class WindowBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(WIDTH)
            self.attention = nn.MultiheadAttention(WIDTH, HEADS, dropout=.1, batch_first=True)
            self.ff_norm = nn.LayerNorm(WIDTH)
            self.ff = nn.Sequential(nn.Linear(WIDTH,3*WIDTH),nn.GELU(),nn.Dropout(.1),nn.Linear(3*WIDTH,WIDTH))
            self.drop = nn.Dropout(.1)
        def forward(self, values, valid):
            batch, length, width = values.shape
            extra = (-length) % WINDOW
            padded = F.pad(values,(0,0,0,extra)); support = F.pad(valid,(0,extra),value=False)
            windows = padded.reshape(-1,WINDOW,width); masks = support.reshape(-1,WINDOW)
            active = masks.any(1)
            # Entirely masked windows are omitted, avoiding undefined softmax.
            selected = windows[active]; selected_mask = masks[active]
            normalized = self.norm(selected).masked_fill(~selected_mask[:,:,None],0.)
            attended,_ = self.attention(normalized,normalized,normalized,
                key_padding_mask=~selected_mask,need_weights=False)
            selected = selected+self.drop(attended)
            selected = selected+self.drop(self.ff(self.ff_norm(selected)))
            result = torch.zeros_like(windows)
            result[active] = selected.masked_fill(~selected_mask[:,:,None],0.)
            return result.reshape(batch,length+extra,width)[:,:length,:]

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = nn.ModuleList([nn.Conv1d(3,WIDTH,9,padding=4),
                nn.Conv1d(WIDTH,WIDTH,7,stride=2,padding=3),
                nn.Conv1d(WIDTH,WIDTH,5,stride=2,padding=2)])
            self.residual = nn.ModuleList([PeakResidual(),PeakResidual()])
            self.position_scale = nn.Parameter(torch.tensor(.1))
            self.local_attention = WindowBlock()
            self.global_attention = nn.ModuleList([nn.TransformerEncoderLayer(
                WIDTH,HEADS,3*WIDTH,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
                for _ in range(GLOBAL_BLOCKS)])
            self.query = nn.Parameter(torch.randn(1,QUERIES,WIDTH)*.02)
            self.query_norm = nn.LayerNorm(WIDTH)
            self.query_attention = nn.MultiheadAttention(WIDTH,HEADS,dropout=.1,batch_first=True)
            self.readout = nn.Sequential(nn.Flatten(),nn.Linear(QUERIES*WIDTH,FEATURES),
                nn.LayerNorm(FEATURES),nn.GELU(),nn.Dropout(.1))
            self.amplitude = nn.Linear(3,FEATURES)
            nn.init.zeros_(self.amplitude.weight);nn.init.zeros_(self.amplitude.bias)

        def embedding(self, values, valid):
            if (not isinstance(values,torch.Tensor) or values.dtype!=torch.float32
                    or values.ndim!=3 or values.shape[1]!=3 or not 1<=values.shape[0]<=256
                    or not 64<=values.shape[2]<=8192 or not isinstance(valid,torch.Tensor)
                    or valid.dtype!=torch.bool or valid.device!=values.device
                    or valid.shape!=(values.shape[0],values.shape[2]) or not valid.any(1).all()
                    or not torch.isfinite(values.masked_select(valid[:,None,:])).all()):
                raise ValueError('Finite supported float32 three-curve input and Boolean validity required')
            full_length=values.shape[2]
            safe=values.masked_fill(~valid[:,None,:],0.)
            # Scale before squaring so a finite large intensity cannot
            # overflow the RMS, while retaining the original amplitudes.
            peak=safe.abs().amax(-1,keepdim=True).clamp_min(torch.finfo(values.dtype).tiny)
            squared=(safe/peak).square().sum(-1)/valid.sum(-1,keepdim=True)
            positive=squared>0
            rms=peak[:,:,0]*torch.where(positive,torch.sqrt(torch.where(positive,squared,torch.ones_like(squared))),torch.zeros_like(squared))
            shared=rms[:,:2].amax(1,keepdim=True).clamp_min(1e-4)
            values=safe/shared[:,:,None]
            amplitude=torch.log1p(rms/shared)
            for conv in self.local:
                values=F.gelu(conv(values));valid=erode(valid,conv)
                values=values.masked_fill(~valid[:,None,:],0.)
            for block in self.residual:values,valid=block(values,valid)
            if not valid.any(1).all():raise ValueError('No complete local receptive field remains')
            length=values.shape[-1]
            # Padding in the three convolutions leaves centers at input 0,4,...
            position=(torch.arange(length,device=values.device,dtype=values.dtype)*4+.5)/full_length*1024
            frequencies=torch.exp(torch.arange(0,WIDTH,2,device=values.device,dtype=values.dtype)*(-math.log(10000.)/WIDTH))
            phase=position[:,None]*frequencies
            encoding=torch.stack((phase.sin(),phase.cos()),-1).reshape(length,WIDTH)
            tokens=(values.transpose(1,2)+self.position_scale*encoding).masked_fill(~valid[:,:,None],0.)
            tokens=self.local_attention(tokens,valid).transpose(1,2)
            count=min(GLOBAL_TOKENS,length)
            average,support=masked_adaptive(tokens,count,valid)
            maximum,max_support=masked_adaptive(tokens,count,valid,maximum=True)
            support=support&max_support
            if not support.any(1).all():raise ValueError('No complete global token remains')
            tokens=(.5*(average+maximum)).transpose(1,2)
            for layer in self.global_attention:
                tokens=layer(tokens,src_key_padding_mask=~support).masked_fill(~support[:,:,None],0.)
            query=self.query.expand(len(values),-1,-1)
            tokens=self.query_norm(tokens).masked_fill(~support[:,:,None],0.)
            pooled,_=self.query_attention(query,tokens,tokens,key_padding_mask=~support,need_weights=False)
            embedding=self.readout(pooled)+self.amplitude(amplitude)
            if not torch.isfinite(embedding).all():raise ValueError('Nonfinite hierarchical embedding')
            return embedding

    class Ranker(nn.Module):
        def __init__(self):
            super().__init__();self.encoder=Encoder();self.head=nn.Linear(FEATURES,class_count)
            self._portable_architecture=ARCHITECTURE
        def forward(self,values,valid):return self.head(self.encoder.embedding(values,valid))

    return Ranker()
