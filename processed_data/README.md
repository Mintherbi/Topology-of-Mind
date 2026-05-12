# Processed Data Directory

이 폴더는 각 분석 단계의 중간 결과를 저장합니다.

## Structure

각 단계는 다음 형식으로 데이터를 저장합니다:
- `01_01_session_selection.pkl`: Session selection 결과
- `02_01_data_loading.pkl`: Data loading 결과
- `stage_03_data.pkl`: Neural representation 결과
- `stage_04_data.pkl`: Dimensionality reduction 결과
- `stage_05_data.pkl`: Topology analysis 결과
- `stage_06_data.pkl`: Natural movie trajectory 결과

## Usage

데이터는 `data_manager.py`를 통해 자동으로 저장/로드됩니다:

```python
from data_manager import save_stage, load_stage

# 현재 단계 데이터 저장
save_stage(
    units_filtered=units_filtered,
    spike_times_by_region=spike_times_by_region,
    stimulus_presentations=stimulus_presentations
)

# 이전 단계 데이터 불러오기
data = load_stage('stage_02')
spike_times = data['spike_times_by_region']
```

## Notes

- 파일 크기가 클 수 있으므로 Git에 커밋하지 마세요 (.gitignore에 포함됨)
- 필요시 `data_manager.clear_stage_data()`로 정리 가능
