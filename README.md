# 사전학습 CNN을 판별자로 쓰는 GAN

MNIST로 미리 학습한 CNN을 **동결(freeze)해서 GAN의 판별자로 재사용**하는 전이학습 실험입니다.
학습 초반에는 단순한 판별자로 시작하고, 50 epoch부터 사전학습 CNN 기반의 강한 판별자로 바꿉니다.

- 언어/프레임워크: Python, TensorFlow(Keras), NumPy, Matplotlib
- 팀 프로젝트 (층 동결·전이학습 부분 담당)
- Claude AI는 github 정리에만 사용, 코드 작성에는 미사용함.

```
src/
  cnn_pre_training.py       # 1단계: MNIST CNN 사전학습 → mnist_cnn_model.keras 저장
  gan_transfer_training.py  # 2단계: 지정한 숫자를 생성하는 GAN 학습
```

## 1단계 — CNN 사전학습

`src/cnn_pre_training.py`

- 구조: Conv(32)+BN → MaxPool → Conv(64)+BN → MaxPool → Dense(128)+BN → Dense(10)
- 회전·이동·확대 데이터 증강, ExponentialDecay 학습률, EarlyStopping
- 학습한 모델을 `mnist_cnn_model.keras`로 저장

## 2단계 — GAN 학습

`src/gan_transfer_training.py`

- 사용자가 입력한 숫자(0–9)의 MNIST 이미지만 골라 학습
- 생성자: 100차원 노이즈 → Dense → Conv2DTranspose 3층 → 28×28 이미지
- 판별자 전환
  - 0–49 epoch: 작은 CNN 판별자
  - 50 epoch부터: 사전학습 CNN(`trainable = False`)에서 해당 숫자의 확률만 꺼내고 Dense(1)을 붙인 판별자, 학습률 1e-5
- 매 epoch마다 생성 이미지 16장을 `generated_images/<숫자>/`에 저장

## 실행 방법

```bash
pip install -r requirements.txt
python src/cnn_pre_training.py        # mnist_cnn_model.keras 생성
python src/gan_transfer_training.py   # 학습할 숫자 입력
```

두 스크립트는 같은 폴더에서 실행해야 2단계가 `mnist_cnn_model.keras`를 찾을 수 있습니다.
