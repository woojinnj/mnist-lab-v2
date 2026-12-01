# NumPy 2층 신경망 손글씨 숫자 인식 (MNIST)

딥러닝 프레임워크 없이 **NumPy**만으로 `Forward -> Loss -> Backward -> Update` 학습 루프를 직접 구현한 프로젝트입니다.

---

## Part 1. 전체 학습 흐름 (`1분 30초`)

### 1. 구조와 파라미터 (총 `101,770`개)

```text
[Forward]  x(128,784) ──▶ Affine1(W1,b1) ──▶ ReLU ──▶ Affine2(W2,b2) ──▶ logits(128,10) ──▶ SoftmaxWithLoss ──▶ loss
[Backward] loss ──▶ dlogits ──▶ Affine2(dW2,db2) ──▶ ReLU(mask) ──▶ Affine1(dW1,db1) ──▶ SGD(4개 동시 갱신)
```

- **은닉층 (`Affine 1`)**: `W1 (784, 128)`, `b1 (128,)` — 픽셀에서 128개 특징 추출
- **출력층 (`Affine 2`)**: `W2 (128, 10)`, `b2 (10,)` — 0~9 숫자 점수(`logits`) 계산

### 2. 미니배치 1스텝 4단계 (`src/training.py`)

```python
logits = model.forward(x_batch, train=True)   # 1. Forward  : 예측 점수 계산 + x, mask 저장
loss   = criterion.forward(logits, y_batch)   # 2. Loss     : 확률 변환(Softmax) + 오차(Cross Entropy)
model.backward(criterion.backward())          # 3. Backward : 오차(dout) 역전파로 dW1, db1, dW2, db2 계산
optimizer.update(model.params, model.grads)   # 4. Update   : params[key] -= lr * grads[key] (제자리 갱신)
```

- **`ReLU`**: 비선형성 부여 + forward의 `x <= 0` 위치를 `mask`로 기억해 backward에서 차단
- **`SGD`**: 레이어와 배열 객체를 공유하므로 반드시 **`-=`(in-place)** 로 갱신

---

## Part 2. `Softmax + Cross Entropy` 결합 미분 (`1분 30초`)

### 1. 왜 하나로 묶어서 미분하는가?

- **따로 미분**: Softmax 분모 $\sum e^{z_j}$ 때문에 모든 클래스가 얽혀 복잡한 $10 \times 10$ Jacobian 행렬 필요
- **묶어서 미분**: 로그 성질로 풀어 편미분하면 항이 소거되어 한 줄로 단순화

$$L = -\ln p_t = -z_t + \ln\left(\sum_j e^{z_j}\right) \quad \Longrightarrow \quad \text{dx} = \frac{\text{예측 확률}(p) - \text{정답 one-hot}(y)}{B}$$

### 2. 직관 (3클래스 예시)

- 정답 **1번** (`y = [0, 1, 0]`), 예측 `p = [0.2, 0.7, 0.1]` $\;\longrightarrow\;$ **`p - y = [+0.2, -0.3, +0.1]`**
  - **정답(`-0.3`)**: 음수 → 점수(logit) **키움**
  - **오답(`+0.2, +0.1`)**: 양수 → 점수(logit) **줄임** (더 크게 틀린 오답을 더 세게 감소)
  - 한 샘플의 gradient 합은 항상 **`0`**, 배치 평균이라 **`/ B`** 적용

### 3. 수치 안정성 구현 (`src/losses.py`)

```python
# Forward
shifted = logits - np.max(logits, axis=1, keepdims=True)     # ① Max-Shift: exp overflow 방지
exp_z = np.exp(shifted)
self.y_prob = exp_z / np.sum(exp_z, axis=1, keepdims=True)
loss = -np.mean(np.log(np.clip(correct_probs, 1e-7, 1.0)))   # ② clip: log(0) 방지 + 미분식 유지

# Backward
dx = self.y_prob.copy()
dx[np.arange(batch_size), self.y_true] -= 1                  # ③ one-hot 생성 없이 정답 위치만 -1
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
