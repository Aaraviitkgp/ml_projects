import torch
import torch.nn
from datasets import load_dataset
dataset=load_dataset("wmt14","fr-en")
train_data=dataset["train"]["translation"]
val_data=dataset["validation"]["translation"]
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
class TokenEmbedding(nn.Module):
  def __init__(self,vocab_size,d_model):
    super().__init__()
    self.embedding=nn.Embedding(vocab_size,d_model)
  def forward(self,x):
    return self.embedding(x)

class positional_encoding(nn.Module):
  def __init__(self,d_model,max_len=5000):
    super().__init__()
    pe=torch.zeros(max_len,d_model)
    position=torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
    div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
    pe[:,0::2]=torch.sin(position*div_term)
    pe[:,1::2]=torch.cos(position*div_term)
    self.pe=pe.unsqueeze(0)

  def forward(self,x):
    return x+self.pe[:,:x.shape[1]].to(x.device)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.d_k = d_k

    def forward(self, Q, K, V, mask=None):
        attn_scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9) 

        attn_weights = torch.softmax(attn_scores, dim=-1)
        return attn_weights @ V

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.shape[0]

        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        attn_output = ScaledDotProductAttention(self.d_k)(Q, K, V, mask)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        return self.W_o(attn_output)
    

class transformer_encoder_layer(nn.Module):
  def __init__(self,d_model,num_heads,dim_feedforward,dropout=0.1):
    super().__init__()
    self.attn=MultiHeadAttention(d_model,num_heads)
    self.ff=nn.Sequential(
        nn.Linear(d_model,dim_feedforward),
        nn.ReLU(),
        nn.Linear(dim_feedforward,d_model)
    )
    self.norm1=nn.LayerNorm(d_model)
    self.norm2=nn.LayerNorm(d_model)
    self.dropout=nn.Dropout(dropout)
  def forward(self,x,mask=None):
     attn_out=self.attn(x,x,x,mask)
     x=self.norm1(x+self.dropout(attn_out))
     ff_out=self.ff(x)
     x=self.norm2(x+self.dropout(ff_out))
     return x

class transformer_decoder_layer(nn.Module):
  def __init__(self,d_model,num_heads,d_ff,dropout=0.1):
    super().__init__()
    self.self_attn=MultiHeadAttention(d_model,num_heads)
    self.cross_attn=MultiHeadAttention(d_model,num_heads)
    self.ff=nn.Sequential(
        nn.Linear(d_model,d_ff),
        nn.ReLU(),
        nn.Linear(d_ff,d_model)
    )
    self.norm1=nn.LayerNorm(d_model)
    self.norm2=nn.LayerNorm(d_model)
    self.norm3=nn.LayerNorm(d_model)
    self.dropout=nn.Dropout(dropout)

  def forward(self,x,enc_out,src_mask=None,tgt_mask=None):
    self_attn_out=self.self_attn(x,x,x,tgt_mask)
    x=self.norm1(x+self.dropout(self_attn_out))
    cross_attn_out=self.cross_attn(x,enc_out,enc_out,src_mask)
    x=self.norm2(x+self.dropout(cross_attn_out))
    ff_out=self.ff(x)
    x=self.norm3(x+self.dropout(ff_out))
    return x



class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, d_ff=2048):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = positional_encoding(d_model)

        self.encoder_layers = nn.ModuleList([
            transformer_encoder_layer(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            transformer_decoder_layer(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])

        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src = self.pos_encoding(self.embedding(src))
        tgt = self.pos_encoding(self.embedding(tgt))

        for layer in self.encoder_layers:
            src = layer(src, src_mask)

        for layer in self.decoder_layers:
            tgt = layer(tgt, src, src_mask, tgt_mask)

        return self.fc_out(tgt)