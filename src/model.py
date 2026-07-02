"""PyTorch 기반 문자 단위 Seq2Seq 번역 모델을 정의하는 파일입니다."""

import torch
import torch.nn as nn
from src.config import PAD_TOKEN


class Encoder(nn.Module):
    """입력 문장을 읽어 문장 전체 의미를 은닉 상태로 압축하는 인코더입니다."""

    def __init__(self, vocab_size, embed_size, hidden_size):
        # 부모 클래스(nn.Module)의 초기화 기능을 실행합니다.
        super().__init__()
        # 문자 인덱스를 밀집 벡터로 변환하는 임베딩 계층입니다.
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        # 순차 데이터를 처리하는 GRU 계층입니다.
        # batch_first=True는 입력 텐서 형태를 [배치, 시간, 특성]으로 사용하겠다는 의미입니다.
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)

    def forward(self, source_ids):
        # 정수 인덱스 문장을 임베딩 벡터 시퀀스로 변환합니다.
        embedded = self.embedding(source_ids)
        # GRU가 입력 문장을 순서대로 읽고 마지막 은닉 상태를 생성합니다.
        outputs, hidden = self.gru(embedded)
        # 디코더는 주로 마지막 hidden을 사용하므로 hidden을 반환합니다.
        return hidden


class Decoder(nn.Module):
    """인코더 은닉 상태를 기반으로 번역 문장을 한 글자씩 생성하는 디코더입니다."""

    def __init__(self, vocab_size, embed_size, hidden_size):
        # 부모 클래스(nn.Module)의 초기화 기능을 실행합니다.
        super().__init__()
        # 출력 언어의 문자 인덱스를 벡터로 바꾸기 위한 임베딩 계층입니다.
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        # 이전 글자와 이전 은닉 상태를 이용해 다음 은닉 상태를 계산하는 GRU 계층입니다.
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        # GRU 출력 벡터를 전체 문자 사전 크기의 점수로 변환하는 선형 계층입니다.
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, decoder_input_ids, hidden):
        # 디코더 입력 글자 인덱스를 임베딩 벡터로 변환합니다.
        embedded = self.embedding(decoder_input_ids)
        # 인코더에서 전달받은 hidden을 초기 상태로 사용하여 출력 시퀀스를 계산합니다.
        outputs, hidden = self.gru(embedded, hidden)
        # 각 시점의 GRU 출력 벡터를 문자별 점수(logits)로 변환합니다.
        logits = self.fc(outputs)
        # 학습에는 logits가 필요하고, 다음 단계 추론에는 hidden이 필요합니다.
        return logits, hidden


class Seq2SeqTranslator(nn.Module):
    """인코더와 디코더를 하나로 묶은 전체 번역 모델입니다."""

    def __init__(self, vocab_size, embed_size, hidden_size):
        # 부모 클래스(nn.Module)의 초기화 기능을 실행합니다.
        super().__init__()
        # 입력 문장을 의미 벡터로 압축하는 인코더를 생성합니다.
        self.encoder = Encoder(vocab_size, embed_size, hidden_size)
        # 의미 벡터로부터 번역 문장을 생성하는 디코더를 생성합니다.
        self.decoder = Decoder(vocab_size, embed_size, hidden_size)

    def forward(self, source_ids, decoder_input_ids):
        # 인코더가 입력 문장을 읽고 마지막 은닉 상태를 반환합니다.
        hidden = self.encoder(source_ids)
        # 디코더가 정답 문장의 이전 글자들을 입력받아 다음 글자 점수를 예측합니다.
        logits, _ = self.decoder(decoder_input_ids, hidden)
        # 문자별 점수 텐서를 반환합니다.
        return logits
