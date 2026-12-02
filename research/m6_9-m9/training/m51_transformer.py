"""Separate ordinary Transformer baseline; never an AliceNativeCore replacement."""
from __future__ import annotations
from dataclasses import asdict,dataclass
import hashlib
import json
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size:int=32768
    hidden_size:int=768
    intermediate_size:int=2384
    num_hidden_layers:int=16
    num_attention_heads:int=12
    num_key_value_heads:int=4
    head_dim:int=64
    max_position_embeddings:int=2048
    rms_norm_eps:float=1e-6
    rope_theta:float=10000.
    initializer_range:float=.02
    tie_word_embeddings:bool=True

    def __post_init__(self):
        for name in ('vocab_size','hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim','max_position_embeddings'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:raise ValueError('Invalid Transformer geometry')
        if self.hidden_size!=self.num_attention_heads*self.head_dim or self.num_attention_heads%self.num_key_value_heads or self.head_dim%2:
            raise ValueError('Invalid GQA/RoPE head geometry')
        if not self.tie_word_embeddings:raise ValueError('This baseline declares tied embeddings')

    def parameter_count(self):
        d=self.hidden_size;kv=self.num_key_value_heads*self.head_dim
        return self.vocab_size*d+self.num_hidden_layers*(2*d*d+2*d*kv+3*d*self.intermediate_size+2*d)+d

    def to_dict(self):return asdict(self)

    def architecture_manifest(self):
        return {'family':'m51.simple_gqa_transformer.v1','config':self.to_dict(),'residual':'ordinary sequential pre-norm',
            'KDA':False,'AttnRes':False,'Bridge':False,'Memory':False,'qk_norm':False}

    def architecture_hash(self):
        return hashlib.sha256(json.dumps(self.architecture_manifest(),sort_keys=True,separators=(',',':')).encode()).hexdigest()


class GQA(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;d=config.hidden_size;kv=config.num_key_value_heads*config.head_dim
        self.q_proj=nn.Linear(d,d,bias=False);self.k_proj=nn.Linear(d,kv,bias=False)
        self.v_proj=nn.Linear(d,kv,bias=False);self.o_proj=nn.Linear(d,d,bias=False)

    def forward(self,x):
        c=self.config;b,t,_=x.shape
        q=self.q_proj(x).view(b,t,c.num_attention_heads,c.head_dim).transpose(1,2)
        k=self.k_proj(x).view(b,t,c.num_key_value_heads,c.head_dim).transpose(1,2)
        v=self.v_proj(x).view(b,t,c.num_key_value_heads,c.head_dim).transpose(1,2)
        with torch.autocast(x.device.type,enabled=False):
            inv=1/c.rope_theta**(torch.arange(0,c.head_dim,2,device=x.device).float()/c.head_dim)
            phase=torch.arange(t,device=x.device).float()[:,None]*inv[None];phase=torch.cat((phase,phase),-1)
            cosine,sine=phase.cos().to(q.dtype)[None,None],phase.sin().to(q.dtype)[None,None]
        def rotate(y):
            half=c.head_dim//2
            return y*cosine+torch.cat((-y[...,half:],y[...,:half]),-1)*sine
        y=F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True,enable_gqa=True)
        return self.o_proj(y.transpose(1,2).reshape(b,t,c.hidden_size))


class Layer(nn.Module):
    def __init__(self,c):
        super().__init__();self.attention_norm=nn.RMSNorm(c.hidden_size,eps=c.rms_norm_eps);self.attention=GQA(c)
        self.ffn_norm=nn.RMSNorm(c.hidden_size,eps=c.rms_norm_eps)
        self.gate_proj=nn.Linear(c.hidden_size,c.intermediate_size,bias=False)
        self.up_proj=nn.Linear(c.hidden_size,c.intermediate_size,bias=False)
        self.down_proj=nn.Linear(c.intermediate_size,c.hidden_size,bias=False)

    def forward(self,x):
        x=x+self.attention(self.attention_norm(x));h=self.ffn_norm(x)
        return x+self.down_proj(F.silu(self.gate_proj(h))*self.up_proj(h))


class SimpleTransformer(nn.Module):
    def __init__(self,config=None):
        super().__init__();self.config=config or TransformerConfig();c=self.config
        self.embed_tokens=nn.Embedding(c.vocab_size,c.hidden_size)
        self.layers=nn.ModuleList(Layer(c) for _ in range(c.num_hidden_layers))
        self.norm=nn.RMSNorm(c.hidden_size,eps=c.rms_norm_eps);self.lm_head=nn.Linear(c.hidden_size,c.vocab_size,bias=False)
        self.apply(self._initialize);self.lm_head.weight=self.embed_tokens.weight
        assert sum(p.numel() for p in self.parameters())==c.parameter_count()

    def _initialize(self,module):
        if isinstance(module,(nn.Linear,nn.Embedding)):nn.init.normal_(module.weight,std=self.config.initializer_range)

    def forward(self,input_ids,*,logits_to_keep=0):
        if input_ids.ndim!=2 or input_ids.dtype not in (torch.int32,torch.int64) or not 0<input_ids.shape[1]<=self.config.max_position_embeddings:
            raise ValueError('Transformer requires integer document rows within context limit')
        if (input_ids<0).any() or (input_ids>=self.config.vocab_size).any():raise ValueError('Token outside Transformer vocabulary')
        if type(logits_to_keep) is not int or logits_to_keep<0:raise ValueError('Invalid logits slice')
        x=self.embed_tokens(input_ids)
        for layer in self.layers:x=layer(x)
        x=self.norm(x)
        return self.lm_head(x[:,-logits_to_keep:] if logits_to_keep else x)

    def parameter_counts(self):
        n=sum(p.numel() for p in self.parameters())
        return {'comparison_transformer':n,'total':n,'trainable':sum(p.numel() for p in self.parameters() if p.requires_grad)}

    def execution_backends(self):return ['pytorch_sdpa_gqa']*len(self.layers)

    def tensor_manifest(self):return {k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in self.state_dict().items()}
