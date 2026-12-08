# Deep-Reinforcement-Pure-Pursuit (DRPP v2)

강화학습 기반 Pure Pursuit Lookahead Distance(LFD) 제어기입니다.
로컬 플래너(`local_path_real`)가 발행하는 **4~10m Frenet 3차 스플라인 동적 로컬 경로(`/local_path`)** 와 **타겟 속도(`/target_v`)** 에 맞춰 1D LFD를 최적화하며, 2D 고속 병렬 사전학습(Domain Randomization + 2차선 스위칭) → FSDS / 실차 배포까지 동일한 코어를 공유합니다.

## 주요 특징
- **1D LFD 전담 RL (`TQC` 기본, `CrossQ` / `SAC` / `TD3` YAML 1줄 교체)**: 장애물/상대차량 회피용 로컬 플래너 속도 프로파일을 100% 존중하면서 코너 추종 오차와 조향 진동 최소화
- **로컬 경로 길이 연동 안전 매핑**: `/local_path`가 4m로 단축되어도 `LFD ≤ 0.98 * local_path_length`를 보장해 조향 풀림(`steering=0`) 방지
- **2D 고속 사전학습 (`sim2d_env.py`)**: `path_generator.cpp`와 동일한 Frenet 3차 스플라인, Inside/Outside 2차선 스위칭, 장애물 경로 단축, 조향/가속 지연·언더스티어·센서 노이즈 Domain Randomization 포함
- **초고속 추론 (`FastNumpyPolicy`)**: 학습 완료된 Actor와 `VecNormalize`를 `.npz`로 추출해 PyTorch/SB3 없이 **순수 NumPy로 0.1ms 이하** 추론

## 빠른 시작

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

### 2. 2D 병렬 사전학습 (Headless, 기본 TQC)
```bash
python3 src/control_ws/scripts/train_agent.py --mode sim2d
# 알고리즘 변경 예시 (CrossQ / SAC / TD3)
python3 src/control_ws/scripts/train_agent.py --mode sim2d --algo crossq --n-envs 8
```
학습 완료 시 `models/<run_name>/`에 SB3 체크포인트(`.zip`, `.pkl`, `replay_buffer.pkl`)와 초고속 추론용 `.npz`가 자동 생성됩니다.

### 3. 2D 평가 및 Matplotlib 시각화 (`--render`)
```bash
# 룰베이스 기준선 시각화
python3 src/control_ws/scripts/eval_sim2d.py --render

# 학습된 RL(.npz) vs 룰베이스 비교 및 시각화
python3 src/control_ws/scripts/eval_sim2d.py --policy models/drpp_v2_tqc_sim2d_tqc/best_policy.npz --render
```

### 4. FSDS 파인튜닝 및 ROS 실행
```bash
# 2D 사전학습 모델에서 FSDS 파인튜닝
python3 src/control_ws/scripts/train_agent.py --mode fsds --resume models/drpp_v2_tqc_sim2d_tqc/best_model

# 초고속 추론 노드 실행 (대회 local_path_real 연동: path_mode:=local / FSDS 글로벌 경로: path_mode:=global)
roslaunch control_ws eval_rl.launch policy_path:=$(pwd)/models/drpp_v2_tqc_sim2d_tqc/best_policy.npz path_mode:=local

# 룰베이스 Pure Pursuit 비교 실행
roslaunch control_ws eval_rule.launch
```

### 5. 자동 테스트 실행
```bash
pytest src/control_ws/tests -v
```
