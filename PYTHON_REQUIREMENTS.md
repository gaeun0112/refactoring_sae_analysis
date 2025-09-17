# Python Version Requirements

## Recommended Python Version

**Python 3.9 - 3.11** (권장: **Python 3.10**)

## Version Compatibility Analysis

### 주요 의존성별 Python 버전 요구사항:

| Package | Version | Python Requirement |
|---------|---------|-------------------|
| torch | ≥2.0.0 | Python 3.8-3.11 |
| transformers | ≥4.30.0 | Python 3.8+ |
| transformer-lens | ≥1.0.0 | Python 3.9+ |
| sae-lens | ≥1.0.0 | Python 3.9+ |
| numpy | ≥1.24.0 | Python 3.8-3.11 |
| pandas | ≥1.5.0 | Python 3.8+ |
| plotly | ≥5.14.0 | Python 3.6+ |
| matplotlib | ≥3.7.0 | Python 3.9+ |

### 호환성 매트릭스:

| Python Version | 호환성 | 추천도 | 비고 |
|---------------|-------|-------|-----|
| 3.8 | ⚠️ 제한적 | ❌ | matplotlib 3.7+ 호환 이슈 |
| 3.9 | ✅ 호환 | ⭐⭐⭐ | 안정적, 대부분 패키지 지원 |
| 3.10 | ✅ 최적 | ⭐⭐⭐⭐⭐ | **최고 권장**, 모든 패키지 완전 호환 |
| 3.11 | ✅ 호환 | ⭐⭐⭐⭐ | 최신, 성능 우수 |
| 3.12+ | ❓ 미지원 | ❌ | 일부 패키지 호환성 확인 필요 |

## 설치 가이드

### 1. Python 3.10 설치 (권장)

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install python3.10 python3.10-venv python3.10-dev
```

**CentOS/RHEL:**
```bash
sudo dnf install python3.10 python3.10-venv python3.10-devel
```

**macOS (Homebrew):**
```bash
brew install python@3.10
```

**Windows:**
- [Python.org](https://www.python.org/downloads/)에서 Python 3.10 다운로드

### 2. 가상환경 생성

```bash
# Python 3.10으로 가상환경 생성
python3.10 -m venv sae_env

# 가상환경 활성화
# Linux/macOS:
source sae_env/bin/activate
# Windows:
sae_env\Scripts\activate
```

### 3. 의존성 설치

```bash
# 기본 설치
pip install --upgrade pip
pip install -r requirements.txt

# CUDA 지원 PyTorch (GPU 사용시)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 특별 고려사항

### GPU 지원
- **CUDA**: PyTorch 2.0+ 호환 CUDA 11.8 또는 12.1 권장
- **Python 3.10 + CUDA 11.8** 조합이 가장 안정적

### 메모리 요구사항
- **최소**: 16GB RAM (작은 모델용)
- **권장**: 32GB RAM (Gemma-2B 급)
- **이상적**: 64GB+ RAM (Gemma-9B 이상)

### GPU 메모리
- **최소**: 8GB VRAM (Gemma-2B)
- **권장**: 16GB+ VRAM (Gemma-9B)
- **멀티GPU**: 2x RTX 3090/4090 또는 A100

## 문제해결

### Python 버전 확인
```bash
python --version
python -c "import sys; print(sys.version_info)"
```

### 패키지 호환성 확인
```bash
pip check  # 의존성 충돌 확인
pip list   # 설치된 패키지 버전 확인
```

### 일반적인 이슈들

**1. PyTorch 설치 실패:**
```bash
# CPU 전용 설치
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**2. TransformerLens 설치 실패:**
```bash
# 소스에서 설치
pip install git+https://github.com/neelnanda-io/TransformerLens.git
```

**3. SAE-lens 설치 실패:**
```bash
# 최신 버전 설치
pip install --upgrade sae-lens
```

**4. CUDA 호환성 이슈:**
```bash
# CUDA 버전 확인
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

## 개발 환경 권장사항

### VS Code 설정
```json
{
    "python.defaultInterpreterPath": "./sae_env/bin/python",
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black"
}
```

### Jupyter 설정
```bash
# 가상환경을 Jupyter 커널로 등록
pip install ipykernel
python -m ipykernel install --user --name=sae_env
```

## 성능 최적화

### Python 3.10 사용시 추가 최적화:
```bash
# 빠른 패키지 설치
pip install --upgrade pip setuptools wheel

# NumPy/SciPy 최적화 버전
pip install --upgrade numpy scipy --config-settings="--build-option=--enable-optimizations"
```

### 환경변수 설정:
```bash
export OMP_NUM_THREADS=8  # CPU 코어 수에 맞게 조정
export CUDA_VISIBLE_DEVICES=0,1  # 사용할 GPU 지정
export TOKENIZERS_PARALLELISM=false  # Transformers 경고 제거
```

---

**결론**: **Python 3.10**이 이 toolkit의 모든 의존성과 가장 잘 호환되며, 안정성과 성능면에서 최적의 선택입니다.