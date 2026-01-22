"""Transkun TorchScript 자동 변환"""
import torch
import json
from pathlib import Path
import gc

print("=" * 60)
print("🎹 Transkun → TorchScript 변환")
print("=" * 60)

# 메모리 최적화
gc.collect()

# 모듈 임포트
from transkun.ModelTransformer import TransKun, Config
import transkun

# 모델 경로
pkg = Path(transkun.__file__).parent
cf = pkg / 'pretrained' / '2.0.conf'
wt = pkg / 'pretrained' / '2.0.pt'

print(f"\n📄 Config: {cf.name}")
print(f"💾 Weights: {wt.name}")

# 설정 로드
with open(cf) as f:
    conf = json.load(f)['Model']['config']

config = Config()
for k, v in conf.items():
    setattr(config, k, v)

# 모델 생성
print("\n🏗️  모델 생성 중...")
model = TransKun(config)
checkpoint = torch.load(wt, map_location='cpu')
model.load_state_dict(checkpoint['state_dict'])
model.eval()

params = sum(p.numel() for p in model.parameters())
print(f"✓ 파라미터: {params:,}")

del checkpoint
gc.collect()

# Wrapper
class TransKunWrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.model = m
    
    def forward(self, audio):
        return self.model.transcribe(audio)

print("\n🔧 Wrapper 생성...")
wrapped = TransKunWrapper(model).eval()

# 변환
print("🔄 TorchScript 변환 중...")
dummy = torch.randn(1, 32000)  # 2초 @ 16kHz

with torch.no_grad():
    traced = torch.jit.trace(wrapped, dummy)

# 저장
output = "transkun.pt"
traced.save(output)

size = Path(output).stat().st_size / (1024 * 1024)

print("\n" + "=" * 60)
print("✅ 변환 완료!")
print("=" * 60)
print(f"📦 파일: {output}")
print(f"📊 크기: {size:.1f} MB")
print(f"🎯 포맷: TorchScript")
print("=" * 60)

# 검증
print("\n🧪 변환 검증...")
loaded = torch.jit.load(output)
test_out = loaded(torch.randn(1, 16000))
print("✓ 로드 및 추론 성공!")

print("\n🎉 모든 작업 완료!")
