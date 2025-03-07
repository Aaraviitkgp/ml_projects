import torch
import torch.nn as nn
import torch.optim as optim
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from flask import Flask, request, jsonify
import math
from torchtext.datasets import Multi30k
from torch.nn import Transformer  # Added import

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

en_tokenizer = get_tokenizer("spacy", language="en_core_web_sm")
fr_tokenizer = get_tokenizer("spacy", language="fr_core_news_sm")

def yield_tokens(data, tokenizer):
    for text in data:
        yield tokenizer(text)

train_data = list(Multi30k(split='train'))
en_sentences = [example[0] for example in train_data]
fr_sentences = [example[1] for example in train_data]

en_vocab = build_vocab_from_iterator(
    yield_tokens(en_sentences, en_tokenizer),
    specials=["<unk>", "<pad>", "<bos>", "<eos>"],
    min_freq=1
)
fr_vocab = build_vocab_from_iterator(
    yield_tokens(fr_sentences, fr_tokenizer),
    specials=["<unk>", "<pad>", "<bos>", "<eos>"],
    min_freq=1
)
en_vocab.set_default_index(en_vocab["<unk>"])
fr_vocab.set_default_index(fr_vocab["<unk>"])

class PositionalEncoding(nn.Module):
    def __init__(self, emb_dim, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, emb_dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, emb_dim, 2) * (-math.log(10000.0)/emb_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, emb_dim, nhead, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.pos_encoder = PositionalEncoding(emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=nhead)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
    
    def forward(self, src):
        src = self.embedding(src) * math.sqrt(emb_dim)
        src = self.pos_encoder(src)
        return self.encoder(src)

class TransformerDecoder(nn.Module):
    def __init__(self, output_dim, emb_dim, nhead, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.pos_encoder = PositionalEncoding(emb_dim)
        decoder_layer = nn.TransformerDecoderLayer(d_model=emb_dim, nhead=nhead)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(emb_dim, output_dim)
    
    def forward(self, trg, memory, tgt_mask=None):
        trg = self.embedding(trg) * math.sqrt(emb_dim)
        trg = self.pos_encoder(trg)
        output = self.decoder(trg, memory, tgt_mask=tgt_mask)
        return self.fc_out(output)

class TransformerTranslator(nn.Module):
    def __init__(self, input_dim, output_dim, emb_dim=512, nhead=8, num_layers=3):
        super().__init__()
        self.encoder = TransformerEncoder(input_dim, emb_dim, nhead, num_layers)
        self.decoder = TransformerDecoder(output_dim, emb_dim, nhead, num_layers)
    
    def forward(self, src, trg, tgt_mask=None):
        memory = self.encoder(src)
        return self.decoder(trg, memory, tgt_mask=tgt_mask)

emb_dim = 512
nhead = 8
num_layers = 3
model = TransformerTranslator(len(en_vocab), len(fr_vocab), emb_dim, nhead, num_layers).to(device)

def collate_batch(batch):
    en_batch, fr_batch = zip(*batch)
    
    en_tensors = [torch.tensor(en_vocab(en_tokenizer(text))) for text in en_batch]
    fr_tensors = [torch.tensor(fr_vocab(fr_tokenizer(text))) for text in fr_batch]
    
    en_tensors = pad_sequence(en_tensors, padding_value=en_vocab["<pad>"])
    fr_tensors = pad_sequence(fr_tensors, padding_value=fr_vocab["<pad>"])
    
    return en_tensors, fr_tensors

train_loader = DataLoader(
    list(zip(en_sentences, fr_sentences)),
    batch_size=128,
    collate_fn=collate_batch,
    shuffle=True
)

criterion = nn.CrossEntropyLoss(ignore_index=fr_vocab["<pad>"])
optimizer = optim.Adam(model.parameters(), lr=3e-4)

#model.train()
#for epoch in range(15):  # Increase epochs if needed
 #   total_loss = 0
  #  for src, trg in train_loader:
   #     src, trg = src.to(device), trg.to(device)
#    optimizer.zero_grad()
    #    output = model(src, trg[:-1, :])
     #   loss = criterion(
 #           output.view(-1, output.shape[-1]),
  #          trg[1:, :].view(-1)
   #     )
    #    loss.backward()
     #   optimizer.step()
      #  total_loss += loss.item()
    #print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")
#torch.save(model.state_dict(), "transformer_model.pth")

# Load trained model
model.load_state_dict(torch.load("transformer_model.pth", map_location=device))
model.eval()

def translate_sentence(sentence, beam_size=3, max_length=50, temperature=0.7):
    model.eval()
    tokens = en_tokenizer(sentence)
    
    if tokens and hasattr(tokens[0], 'text'):
        token_indices = [en_vocab[token.text.lower()] for token in tokens]
    else:
        token_indices = [en_vocab[token.lower()] for token in tokens]
    
    input_ids = torch.tensor(token_indices).unsqueeze(1).to(device)
    
    with torch.no_grad():
        memory = model.encoder(input_ids)
        
        # Beam search initialization
        hypotheses = [[fr_vocab["<bos>"]]]
        scores = torch.zeros(1, device=device)
        
        for _ in range(max_length):
            tgt_mask = Transformer.generate_square_subsequent_mask(len(hypotheses[0])).to(device)
            all_candidates = []
            
            for hyp in hypotheses:
                trg_ids = torch.tensor([hyp]).t().to(device)
                output = model.decoder(trg_ids, memory, tgt_mask=tgt_mask)
                next_token_logits = output[-1, :, :] / temperature
                probs = torch.softmax(next_token_logits, dim=-1)
                topk_probs, topk_indices = torch.topk(probs, beam_size)
                
                for i in range(beam_size):
                    candidate = hyp + [topk_indices[0, i].item()]
                    candidate_score = scores + torch.log(topk_probs[0, i])
                    all_candidates.append((candidate, candidate_score.item()))
            
            # Select top beam_size candidates
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            hypotheses = [c[0] for c in all_candidates[:beam_size]]
            scores = torch.tensor([c[1] for c in all_candidates[:beam_size]], device=device)
            
            # Check for EOS
            completed = []
            for hyp in hypotheses:
                if hyp[-1] == fr_vocab["<eos>"]:
                    completed.append(hyp)
            if completed:
                break
        
        # Choose best hypothesis
        best_hypothesis = max(zip(hypotheses, scores), key=lambda x: x[1])[0]
        translation = [fr_vocab.get_itos()[idx] for idx in best_hypothesis]
        translation = [t for t in translation if t not in ["<bos>", "<eos>", "<pad>"]]
    
    return " ".join(translation)

app = Flask(__name__)

@app.route('/translate', methods=['POST'])
def translate():
    data = request.get_json()
    
    if not data:
        return jsonify({"error": "Invalid input"}), 400
    
    if 'sentence' in data:
        sentence = data['sentence']
    elif 'text' in data:
        sentence = data['text']
    else:
        return jsonify({"error": "Missing sentence or text field"}), 400
    
    translation = translate_sentence(sentence)
    return jsonify({
        "input": sentence,
        "translation": translation
    })

if __name__ == '__main__':
    app.run(debug=True)