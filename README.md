# NumPy 2층 신경망 손글씨 숫자 인식 (MNIST)

> 발표 순서: **발표에 앞서 → 1. 전체적인 흐름 → 2. 어려웠던 개념 → 3. 회고**

딥러닝 프레임워크 없이 **NumPy**만으로 신경망이 스스로 문제를 풀고, 채점하고, 고치는 전 과정을 직접 구현한 프로젝트입니다.

> **발표에 앞서 (지난 발표 정정)**
> 지난 발표에서는 **Gradient Check를 역전파 디버깅 도구로 활용하는 방법**을 전달하고자 했으나, 핵심 검증 과정을 충분히 확인·설명하지 않고 생략하면서 의도와 다르게 잘못 전달된 부분이 있었습니다.
> 이번 발표에서는 별도의 추가 실험을 진행하기보다, **구현한 코드의 전체 흐름과 핵심 개념을 정확히 이해하고 설명하는 데** 초점을 맞춰 준비했습니다.

---

## Part 1. 전체적인 흐름

### 1. 한눈에 보는 구조

```text
[순전파: 문제 풀기]
손글씨 이미지 ──▶ Affine 1 (특징 추출) ──▶ ReLU (필터링) ──▶ Affine 2 (0~9 점수) ──▶ SoftmaxWithLoss (채점)

[역전파: 오답노트 적기]
채점 오차 ──▶ Affine 2 (dW2, db2) ──▶ ReLU (막힌 곳 차단) ──▶ Affine 1 (dW1, db1) ──▶ SGD (4개 동시 수정)
```

- **학습하는 값 (총 4개 덩어리, 약 10만 개 숫자)**
  - **은닉층 (`Affine 1`)**: `W1 (784×128)`, `b1 (128)` — 이미지에서 손글씨 특징을 뽑아냄
  - **출력층 (`Affine 2`)**: `W2 (128×10)`, `b2 (10)` — 특징을 보고 0~9 숫자의 점수를 매김

### 2. 학습 1스텝의 4단계 (`src/training.py`)

```python
logits = model.forward(x_batch, train=True)   # 1. Forward  : 현재 실력으로 예측 (나중에 쓸 x, mask 메모)
loss   = criterion.forward(logits, y_batch)   # 2. Loss     : 확률로 바꿔 정답과 채점
model.backward(criterion.backward())          # 3. Backward : 오차를 거꾸로 넘겨 4개 수정 방향(기울기) 계산
optimizer.update(model.params, model.grads)   # 4. Update   : 4개 파라미터를 제자리(-=)에서 한꺼번에 수정
```

- **`ReLU`**: 단순 직선 계산만 겹치지 않게 비선형성을 주고, 0 이하였던 위치는 역전파 때도 차단
- **`SGD`**: 레이어와 같은 배열을 공유하므로 반드시 **`-=`(제자리 수정)** 로 갱신

---

## Part 2. 어려웠던 개념: `Softmax + Cross Entropy` 결합 미분

### 1. 왜 둘을 하나로 묶었을까?

- **Softmax**: 모델의 원시 점수를 합이 1인 **확률**로 변환
- **Cross Entropy**: 정답 확률이 낮을수록 큰 **벌점(손실)** 부여

| 방식 | 미분 과정 |
| :--- | :--- |
| **따로 미분할 때** | Softmax 확률들이 서로 얽혀 있어 모든 조합을 따지는 복잡한 행렬 계산 필요 |
| **묶어서 미분할 때** | 복잡한 항이 서로 상쇄되어 **단 한 줄**로 단순화 |

$$\text{오차 기울기} = \frac{\text{예측 확률}(p) - \text{정답}(y)}{\text{배치 크기}(B)}$$

### 2. 직관으로 이해하기 (3개 숫자 예시)

정답이 **1번** (`[0, 1, 0]`)인데 모델이 `[0.2, 0.7, 0.1]`로 예측했다면:

- **`예측 - 정답 = [+0.2, -0.3, +0.1]`**
  - **정답 1번 (`-0.3`)**: 음수 → 다음엔 점수를 **더 키워라!**
  - **오답 0번 (`+0.2`), 2번 (`+0.1`)**: 양수 → 점수를 **줄여라!** (더 크게 착각한 0번을 더 세게 감소)
  - 한 샘플의 기울기 합은 항상 **`0`**

### 3. 실제 코드에서 챙긴 안전장치 2가지 (`src/losses.py`)

```python
shifted = logits - np.max(logits, axis=1, keepdims=True)     # ① 최댓값 빼기: exp가 무한대로 터지는 것 방지
...
loss = -np.mean(np.log(np.clip(correct_probs, 1e-7, 1.0)))   # ② clip: log(0) 오류 방지 + 원래 식 유지

# Backward
dx = self.y_prob.copy()
dx[np.arange(batch_size), self.y_true] -= 1                  # ③ 정답 위치만 1 빼기 (메모리 절약)
dx = dx / batch_size
```

---

<details>
<summary>참고: 기존 과제 안내 (환경 설정 및 구현 범위)</summary>

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
python download_mnist.py
pytest tests/ -v
```

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 1 | `src/layers.py`, `src/activations.py`, `src/losses.py` | `Affine`, `ReLU`, `SoftmaxWithLoss` forward |
| 2 | `src/losses.py`, `src/activations.py`, `src/layers.py` | `SoftmaxWithLoss`, `ReLU`, `Affine` backward |
| 3 | `src/optimizers.py`, `src/training.py` | `SGD.update`, `train()` 4단계 연결 |

</details>
