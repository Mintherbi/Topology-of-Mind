# Outputs Directory

이 폴더는 최종 결과물을 저장합니다.

## Contents

- **figures/**: 생성된 그래프 및 시각화
- **tables/**: 결과 테이블 (CSV, Excel 등)
- **reports/**: 분석 보고서
- **videos/**: 애니메이션 및 동영상

## Usage

파일 저장 예시:

```python
from pathlib import Path

# 그림 저장
output_dir = Path("outputs/figures")
output_dir.mkdir(parents=True, exist_ok=True)

fig.savefig(output_dir / "manifold_visualization.png", dpi=300, bbox_inches='tight')
```
