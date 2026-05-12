# Configuration Directory

이 폴더는 분석 파이프라인의 설정 파일을 저장합니다.

## Files

- **session_config.json**: 세션 설정 및 분석 파라미터
  - 선택된 세션 ID
  - 타겟 뇌 영역
  - 분석 파라미터

## Usage

설정은 `data_manager.py`를 통해 자동으로 관리됩니다:

```python
from data_manager import save_config, load_config

# 설정 저장
save_config(
    session_id=715093703,
    primary_regions=['VISp', 'CA1']
)

# 설정 불러오기
config = load_config()
session_id = config['session_id']
```
