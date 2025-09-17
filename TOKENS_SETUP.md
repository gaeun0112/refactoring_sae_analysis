# 🔐 Tokens Setup Guide

이 가이드는 HuggingFace와 기타 API 토큰을 안전하게 설정하는 방법을 설명합니다.

## 🚀 Quick Setup

### 1. 토큰 파일 생성
```bash
cp config/tokens.yaml.template config/tokens.yaml
```

### 2. 토큰 파일 편집
```bash
nano config/tokens.yaml  # 또는 선호하는 편집기 사용
```

### 3. 실제 토큰으로 교체
```yaml
huggingface:
  token: "hf_your_actual_token_here"  # 실제 토큰으로 교체

openai:
  api_key: "sk-your_openai_key_here"  # 선택사항

wandb:
  api_key: "your_wandb_key_here"      # 선택사항
```

## 📋 토큰 발급 방법

### HuggingFace Token
1. [HuggingFace Settings](https://huggingface.co/settings/tokens) 방문
2. "New token" 클릭
3. Token name 입력 (예: "sae-analysis")
4. Role: "Read" 선택
5. "Generate a token" 클릭
6. 생성된 토큰을 복사하여 `config/tokens.yaml`에 붙여넣기

### Gemma 모델 접근 권한
1. [Gemma-2-2B 모델 페이지](https://huggingface.co/google/gemma-2-2b) 방문
2. "Request access" 버튼 클릭
3. 약관 동의 후 제출
4. 보통 즉시 승인됨

## 🔒 보안 사항

### ✅ 안전한 관리
- `config/tokens.yaml`은 `.gitignore`에 포함되어 git에 업로드되지 않음
- 토큰은 환경 변수로 자동 설정됨
- 템플릿 파일(`tokens.yaml.template`)만 git에 포함

### ❌ 절대 하지 말 것
- 실제 토큰을 코드에 하드코딩
- `config/tokens.yaml`을 git에 커밋
- 토큰을 공개적으로 공유

## 🛠️ 사용법

토큰 설정 후 일반적으로 스크립트 실행:

```bash
# 토큰이 자동으로 로드됨
python scripts/run_analysis.py \
    --config config/gpu_2_3_config.yaml \
    --input data/input/example_entities.json
```

## 🔍 확인 방법

스크립트 실행 시 다음과 같은 메시지가 나타나야 함:
```
✅ HuggingFace token loaded
```

토큰이 없거나 잘못되었을 때:
```
⚠️  Tokens file not found: config/tokens.yaml
📋 Create config/tokens.yaml from config/tokens.yaml.template and add your tokens
```

## 🆘 문제 해결

### 1. "Tokens file not found" 오류
```bash
# 템플릿에서 복사
cp config/tokens.yaml.template config/tokens.yaml
# 편집기로 실제 토큰 입력
nano config/tokens.yaml
```

### 2. "Access to model is restricted" 오류
- HuggingFace에서 Gemma 모델 접근 권한 요청
- 토큰이 올바르게 설정되었는지 확인

### 3. 다른 모델 사용
```bash
# 공개 모델 사용 (토큰 불필요)
python scripts/run_analysis.py \
    --config config/gpu_2_3_config.yaml \
    --input data/input/example_entities.json \
    --model gpt2
```

## 🔧 고급 설정

### 환경 변수 직접 설정
```bash
export HUGGINGFACE_HUB_TOKEN="your_token_here"
export OPENAI_API_KEY="your_key_here"
```

### Docker 환경
```dockerfile
ENV HUGGINGFACE_HUB_TOKEN=${HUGGINGFACE_HUB_TOKEN}
```

이 방식으로 토큰을 안전하게 관리하고 git에 실수로 커밋하는 것을 방지할 수 있습니다! 🛡️