from .istftnet import Decoder
from .modules import CustomAlbert, ProsodyPredictor, TextEncoder, lengthAwareLSTM
from .g2p import G2PConverter, G2PItem, G2PResult
from dataclasses import dataclass
from huggingface_hub import hf_hub_download
from loguru import logger
from transformers import AlbertConfig
from typing import Dict, Optional, Union
from torch.nn.utils.rnn import pad_sequence
from torch._tensor import Tensor
import json
import torch
import torch.nn.functional as F

class KModel(torch.nn.Module):
    '''
    KModel is a torch.nn.Module with 2 main responsibilities:
    1. Init weights, downloading config.json + model.pth from HF if needed
    2. forward(phonemes: str, ref_s: FloatTensor) -> (audio: FloatTensor)

    You likely only need one KModel instance, and it can be reused across
    multiple KPipelines to avoid redundant memory allocation.

    Unlike KPipeline, KModel is language-blind.

    KModel stores self.vocab and thus knows how to map phonemes -> input_ids,
    so there is no need to repeatedly download config.json outside of KModel.
    '''

    MODEL_NAMES = {
        'hexgrad/Kokoro-82M': 'kokoro-v1_0.pth',
        'hexgrad/Kokoro-82M-v1.1-zh': 'kokoro-v1_1-zh.pth',
    }

    def __init__(
        self,
        repo_id: Optional[str] = None,
        config: Union[Dict, str, None] = None,
        model: Optional[str] = None,
        disable_complex: bool = False
    ):
        super().__init__()
        if repo_id is None:
            repo_id = 'hexgrad/Kokoro-82M'
            print(f"WARNING: Defaulting repo_id to {repo_id}. Pass repo_id='{repo_id}' to suppress this warning.")
        self.repo_id = repo_id
        if not isinstance(config, dict):
            if not config:
                logger.debug("No config provided, downloading from HF")
                config = hf_hub_download(repo_id=repo_id, filename='config.json')
            with open(config, 'r', encoding='utf-8') as r:
                config = json.load(r)
                logger.debug(f"Loaded config: {config}")
        self.vocab = config['vocab']
        self.bert = CustomAlbert(AlbertConfig(vocab_size=config['n_token'], **config['plbert']))
        self.bert_encoder = torch.nn.Linear(self.bert.config.hidden_size, config['hidden_dim'])
        self.context_length = self.bert.config.max_position_embeddings
        self.predictor = ProsodyPredictor(
            style_dim=config['style_dim'], d_hid=config['hidden_dim'],
            nlayers=config['n_layer'], max_dur=config['max_dur'], dropout=config['dropout']
        )
        self.text_encoder = TextEncoder(
            channels=config['hidden_dim'], kernel_size=config['text_encoder_kernel_size'],
            depth=config['n_layer'], n_symbols=config['n_token']
        )
        self.decoder = Decoder(
            dim_in=config['hidden_dim'], style_dim=config['style_dim'],
            dim_out=config['n_mels'], disable_complex=disable_complex, **config['istftnet']
        )
        if not model:
            model = hf_hub_download(repo_id=repo_id, filename=KModel.MODEL_NAMES[repo_id])
        for key, state_dict in torch.load(model, map_location='cpu', weights_only=True).items():
            assert hasattr(self, key), key
            try:
                getattr(self, key).load_state_dict(state_dict)
            except:
                logger.debug(f"Did not load {key} from state_dict")
                state_dict = {k[7:]: v for k, v in state_dict.items()}
                getattr(self, key).load_state_dict(state_dict, strict=False)

    @property
    def device(self):
        return self.bert.device

    @dataclass
    class Output:
        audio: torch.FloatTensor
        pred_dur: Optional[torch.LongTensor] = None
        
    def prep_phonemes(
        self,
        phoneme_results: list[str],
        pack: Tensor,
        speed: float
    ):
        input_ids = [
            torch.LongTensor([
                0,
                *(self.vocab[p] for p in ph if self.vocab.get(p) is not None),
                0
            ]).to(self.device) for ph in phoneme_results
        ]
        input_lengths = torch.LongTensor([t.shape[0] for t in input_ids])
        input_ids = pad_sequence(input_ids, batch_first = True, padding_value=0).to(self.device)
        pack_tensors = torch.stack(
            [
                pack[len(ph)-1].squeeze(0) if len(ph) else pack[0] for ph in phoneme_results
            ]
        ).to(self.device)
        speed_tensors = torch.full(
            (len(phoneme_results),),
            speed,
            dtype=torch.float32,
            device=self.device 
        )
        return input_ids, input_lengths, pack_tensors, speed_tensors
    
    @torch.no_grad()
    def forward_with_tokens(
        self,
        input_ids: torch.LongTensor,
        input_lengths: torch.LongTensor,
        ref_s: torch.FloatTensor,
        speed_tensors: torch.FloatTensor,
    ) -> tuple[torch.FloatTensor, torch.LongTensor]:

        text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
        text_mask = torch.gt(text_mask+1, input_lengths.unsqueeze(1)).to(self.device)
        attention_mask = (~text_mask).float()
        bert_dur = self.bert(input_ids, attention_mask=attention_mask)
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = self.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = lengthAwareLSTM(self.predictor.lstm, d, input_lengths)
        duration = self.predictor.duration_proj(x)
        pred_dur = torch.round(((torch.sigmoid(duration)).sum(dim=-1).clamp(min=1) * attention_mask) / speed_tensors.unsqueeze(1).to(self.device)).long()
        sequence_lengths = pred_dur.sum(dim=1)
        max_frames = sequence_lengths.max().item()
        indices = torch.arange(max_frames, device=self.device).view(1, 1, -1)
        duration_cumulative = pred_dur.cumsum(dim=1).unsqueeze(-1)
        mask1 = duration_cumulative > indices
        mask2 = indices >= torch.cat([torch.zeros(duration.shape[0], 1, 1, device=self.device), duration_cumulative[:,:-1,:]],dim=1)
        pred_aln_trgs = (mask1 & mask2).float()
        en = d.transpose(-1, -2) @ pred_aln_trgs
        t_en = self.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trgs
        updated_frame_mask = (indices.squeeze(1).expand(en.shape[0], -1) >= sequence_lengths.unsqueeze(1)).to(self.device)
        updated_frame_mask = (~updated_frame_mask).float()
        F0_pred, N_pred = self.predictor.F0Ntrain(en , s, sequence_lengths, updated_frame_mask)
        m = self.decoder(asr, F0_pred, N_pred, ref_s[:, :128], updated_frame_mask)
        updated_frame_mask = F.interpolate(updated_frame_mask.unsqueeze(1), scale_factor=2, mode='nearest').squeeze(1)
        audio = self.decoder.generator(m, ref_s[:, :128], F0_pred.squeeze(1), updated_frame_mask).squeeze(1)
        pred_durs = (sequence_lengths * (audio.shape[-1]//max_frames)).long()

        return audio, pred_durs
    
    def forward(
        self,
        phonemes: list[str],
        # ref_s: torch.FloatTensor,
        pack: Tensor,
        speed: float = 1,
        return_output: bool = False
    ):
        input_ids, input_lengths, pack_tensors, speed_tensors = self.prep_phonemes(
            phonemes,
            pack,
            speed
        )
        audio, pred_durs = self.forward_with_tokens(
            input_ids,
            input_lengths,
            pack_tensors,
            speed_tensors
        )
        audio = [a[:l].cpu() for a, l in zip(audio, pred_durs)]
        
        return audio

class KModelForONNX(torch.nn.Module):
    def __init__(self, kmodel: KModel):
        super().__init__()
        self.kmodel = kmodel

    def forward(
        self,
        input_ids: torch.LongTensor,
        ref_s: torch.FloatTensor,
        speed: float = 1
    ) -> tuple[torch.FloatTensor, torch.LongTensor]:
        waveform, duration = self.kmodel.forward_with_tokens(input_ids, ref_s, speed)
        return waveform, duration
