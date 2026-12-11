# Deep-Reinforcement-Pure-Pursuit (DRPP v2)

강화학습 기반 Pure Pursuit Lookahead Distance(LFD) 제어기입니다.
로컬 플래너(`local_path_real`)가 발행하는 **4~10m Frenet 3차 스플라인 동적 로컬 경로(`/local_path`)** 와 **타겟 속도(`/target_v`)** 에 맞춰 **1D LFD**를 최적화하며, **2D 고속 병렬 사전학습 → CARLA 1.0 / FSDS 파인튜닝 및 검증 → 실차 ROS 배포**까지 하나의 공통 코어(`src/drpp/`)로 동작합니다.

---

## 주요 특징

- **1D LFD 전담 RL (`TQC` 기본, `CrossQ` / `SAC` / `TD3` YAML 1줄 교체)**
  - 로컬 플래너의 곡률·장애물·상대차량 기반 속도 프로파일(`/target_v`)을 100% 존중하면서 코너 추종 오차(CTE)와 조향 진동을 최소화합니다.
  - 관측(25차원): `current_speed`, `target_speed - current_speed`, `yaw_rate`, `local_path_length`, `prev_lfd`, 정규화 호길이(10%~100%) 로컬 웨이포인트 10개
  - 안전 매핑: `/local_path`가 장애물로 `4m`까지 단축되어도 `LFD ≤ 0.98 * local_path_length`와 변화율 제한(Rate Limiter)을 보장해 조향 풀림을 방지합니다.
- **2D 고속 병렬 사전학습 (`sim2d_env.py`)**
  - `path_generator.cpp`와 동일한 Frenet 3차 스플라인 로컬 경로 생성, Inside/Outside 2차선 스위칭(회피/추월 모사), 장애물 경로 단축, 조향/가속 지연·언더스티어·센서 노이즈 Domain Randomization을 포함합니다.
  - `SubprocVecEnv`(16병렬)로 수 분 내 사전학습 완료 및 Matplotlib 2D 비교 뷰어(`eval_sim2d.py`)를 지원합니다.
- **CARLA 1.0 (UE5) 커스텀 차량(ERP42) 파인튜닝 & 검증 (`carla_env.py`, `carla_eval.py`)**
  - ROS 브릿지 없이 CARLA Python API Synchronous Mode(20Hz)로 직접 파인튜닝(`--no-render`) 및 1랩 비교 평가를 수행합니다.
- **초고속 순수 NumPy 추론기 (`FastNumpyPolicy`)**
  - 학습된 SB3 Actor 가중치와 `VecNormalize` 통계를 `.npz`로 추출하여, 추론 시 PyTorch/SB3 없이 **0.2 ms 미만**으로 동작합니다 (`CrossQ`의 `BatchRenorm1d` 자동 폴딩 지원).

---

## CARLA 1.0 (UE5) 검증 결과 (ERP42, `racemap2_short`, 20 km/h)

2D 사전학습(40만 스텝) 후 CARLA 1.0 `racemap2_short`(328.7m, 최소 회전반경 $R_{\min}=2.94\text{m}$)에서 5만 스텝 파인튜닝한 `final_policy.npz`와 룰베이스 Pure Pursuit의 1랩 비교 결과입니다:

| 지표 | Rule-Based Pure Pursuit | **DRPP v2 (`TQC`, `.npz`)** | 차이 (RL vs Rule) |
| :--- | :---: | :---: | :---: |
| **Off-track (이탈)** | `False` | `False` | — |
| **Lap Time [s]** | 64.55 | 64.85 | +0.5% |
| **Avg Speed [m/s]** | 5.04 | 5.04 | +0.1% |
| **Avg `\|CTE\|` [m]** | 0.123 | **0.118** | **-3.9%** |
| **Max `\|CTE\|` [m]** | 0.608 | **0.422** | **-30.5%** |
| **Steering Std [rad]** | 0.1035 | 0.1039 | +0.3% |
| **Avg LFD [m]** | 3.02 | 4.01 | 급헤어핀 Early Turn-in |
| **Avg Comp Time [ms]** | 0.1435 | **0.1985** | +0.055 ms (0.2 ms 미만) |

---

## 프로젝트 구조

```text
src/control_ws/
├── config/
│   ├── vehicle.yaml          # FSDS 기본 차량 설정 (L=1.55m, 10 m/s)
│   ├── train.yaml            # FSDS/일반 학습 설정
│   ├── vehicle_real.yaml     # 대회 실차(ERP42) 설정 (L=1.212m, 20 deg, 20 km/h)
│   └── train_real.yaml       # 대회 실차 전용 학습 설정 (TQC, 16병렬)
├── src/drpp/                 # 시뮬레이터/ROS 비의존 공통 코어 (순수 NumPy)
│   ├── path_utils.py         # GlobalPath, FrenetLocalPathGenerator, 리샘플링
│   ├── pure_pursuit.py       # PurePursuit, SpeedPID, 곡률 속도 프로파일, 룰베이스
│   ├── obs_builder.py        # 25차원 관측 생성 및 LFD 안전 매핑
│   ├── fast_policy.py        # SB3 -> .npz 추출기 & FastNumpyPolicy
│   └── envs/
│       ├── sim2d_env.py      # 2D 고속 병렬 사전학습 환경
│       ├── carla_env.py      # CARLA 1.0 파인튜닝 환경
│       └── fsds_env.py       # FSDS ROS 파인튜닝/평가 환경
├── scripts/
│   ├── train_agent.py        # 학습 통합 CLI (--mode sim2d | carla | fsds)
│   ├── export_policy.py      # .zip + .pkl -> .npz 변환 및 정밀도 검증
│   ├── eval_sim2d.py         # 2D RL vs Rule 동시 비교 뷰어 (--render, --watch)
│   ├── carla_eval.py         # CARLA 1.0 스모크테스트 / 맵 추출 / 1랩 비교
│   ├── run_agent.py          # 실차/FSDS 초고속 ROS 추론 노드 (PyTorch 불필요)
│   ├── rule_pp_node.py       # ROS 룰베이스 비교 노드
│   └── global_pathPub.py     # ROS 글로벌 경로 퍼블리셔
├── launch/                   # train.launch, eval_rl.launch, eval_rule.launch
├── path/                     # 트랙 파일 (FSDS, CARLA 추출 경로) 및 view_track.py GUI 뷰어
└── tests/                    # pytest 단위 테스트 및 추론 속도 벤치마크
```

---

## 빠른 시작

### 1. 가상환경 구축 (`uv` + CUDA PyTorch)
```bash
uv venv .venv --python 3.12
source .venv/bin/activate

# RTX 50 시리즈(Blackwell)는 CUDA 12.8 이상 PyTorch 설치
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt

# (선택) CARLA 1.0 Python API 설치
uv pip install /path/to/CarlaUE5/Build/PythonAPI/dist/carla-1.0-*.whl
```

### 2. 2D 병렬 사전학습 & 2D 시각화 비교
```bash
# 실차(ERP42) 제원 기준 2D 병렬 사전학습 (기본 TQC, 16병렬)
python src/control_ws/scripts/train_agent.py \
  --mode sim2d \
  --vehicle-config src/control_ws/config/vehicle_real.yaml \
  --train-config src/control_ws/config/train_real.yaml

# (별도 터미널) 학습 속도 저하 없이 실시간 발전 모습 모니터링
python src/control_ws/scripts/eval_sim2d.py \
  --vehicle-config src/control_ws/config/vehicle_real.yaml \
  --train-config src/control_ws/config/train_real.yaml \
  --policy models/drpp_v2_real_car_sim2d_tqc/best_policy.npz \
  --watch --render

# RL vs 룰베이스 2대 동시 주행 비교 (1랩)
python src/control_ws/scripts/eval_sim2d.py \
  --vehicle-config src/control_ws/config/vehicle_real.yaml \
  --train-config src/control_ws/config/train_real.yaml \
  --policy models/drpp_v2_real_car_sim2d_tqc/best_policy.npz \
  --laps 1 --render
```

### 3. CARLA 1.0 (UE5) 경로 추출 · 파인튜닝 · 비교 평가
```bash
# 1) ERP42 스폰 및 조향 방향 확인
python src/control_ws/scripts/carla_eval.py --smoke-test

# 2) RoadRunner 맵 중심선 추출 및 GUI 확인
python src/control_ws/scripts/carla_eval.py --extract-map src/control_ws/path/carla/my_track.txt
python src/control_ws/path/view_track.py src/control_ws/path/carla/my_track.txt --carla

# 3) 2D 사전학습 모델에서 CARLA 물리 파인튜닝 (--no-render 고속 모드)
python src/control_ws/scripts/train_agent.py \
  --mode carla --no-render \
  --vehicle-config src/control_ws/config/vehicle_real.yaml \
  --train-config src/control_ws/config/train_real.yaml \
  --track src/control_ws/path/carla/my_track.txt \
  --resume models/drpp_v2_real_car_sim2d_tqc/best_model \
  --timesteps 50000

# 4) Rule-Based vs DRPP v2 1랩 자동 비교
python src/control_ws/scripts/carla_eval.py \
  --policy models/drpp_v2_real_car_carla_tqc/final_policy.npz \
  --track src/control_ws/path/carla/my_track.txt \
  --laps 1 --mode both
```

### 4. 실차 / FSDS ROS 실행 및 자동 테스트
```bash
# 대회 local_path_real 연동 초고속 ROS 추론 노드 (PyTorch 불필요)
roslaunch control_ws eval_rl.launch \
  vehicle_config:=$(pwd)/src/control_ws/config/vehicle_real.yaml \
  policy_path:=$(pwd)/models/drpp_v2_real_car_carla_tqc/final_policy.npz \
  path_mode:=local

# 단위 테스트 실행
pytest src/control_ws/tests -v
```
