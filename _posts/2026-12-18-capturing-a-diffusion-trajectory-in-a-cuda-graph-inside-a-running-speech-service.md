---
layout: blog_detail
title: "실행 중인 음성 서비스에서 확산 궤적을 CUDA 그래프로 캡처하기"
author: Nathan Harmon (Diffio AI)
ext_author: Junghwan Park (박정환)
category: ["pytorch.org", "translation"]
date: 2026-12-18 12:00:00
image: /assets/blog/2026-12-18-capturing-a-diffusion-trajectory-in-a-cuda-graph-inside-a-running-speech-service/hero.png
org_title: "Capturing a Diffusion Trajectory in a CUDA Graph Inside a Running Speech Service"
org_link: https://pytorch.org/blog/capturing-a-diffusion-trajectory-in-a-cuda-graph-inside-a-running-speech-service/
---

### 요약 / TL;DR

`torch.cuda.graph`는 격리된 벤치마크에서는 간단히 쓸 수 있습니다. 정작 어려운 문제는 캡처한 그래프를, 다른 스레드에서 다른 작업이 실행되는 서비스로 옮겼을 때 드러났습니다. NVIDIA RTX PRO 6000 Blackwell GPU 1개에서 PyTorch 2.9와 NVIDIA CUDA 12.8을 사용해 확산 궤적(diffusion trajectory)을 캡처하자, 1분 길이 입력의 요청 시간 중앙값이 16.445초에서 12.916초로 약 21% 줄었습니다. 디코딩한 오디오 샘플은 평가 클립 232개 모두에서 기준선(baseline)과 일치했습니다. 이번 글에서는 어떤 문제가 생겼고, 무엇을 바꾸었으며, 결과를 어떻게 확인했는지 다룹니다.
> `torch.cuda.graph` is simple to use in an isolated benchmark. Our harder lesson came when we moved a captured graph into a service where other work runs on other threads. Using PyTorch 2.9 and NVIDIA CUDA 12.8 on one NVIDIA RTX PRO 6000 Blackwell GPU, a captured diffusion trajectory cut our median request time for a minute of input from 16.445 s to 12.916 s, about 21 percent, and the decoded audio samples matched the baseline on all 232 evaluation clips. This post covers what broke, what we changed and how we checked the result.

## 동기 / Motivation

저는 [Diffio AI](https://diffio.ai/)를 만들고 있습니다. Diffio AI는 음성 녹음에서 잡음을 제거하면서, 화자의 목소리와 말은 그대로 유지하도록 만들어졌습니다. Diffio AI의 3.5 모델은 자기회귀(autoregressive) 언어 모델 경로와 확산(diffusion) 구성 요소로 이루어져 있습니다. 확산 루프는 같은 GPU 커널을 반복해서 실행하므로, 커널 실행(launch) 오버헤드가 자연스러운 최적화 대상입니다. CUDA 그래프는 GPU 실행 순서를 기록해 두고 고정된 메모리 주소로 재생(replay)할 수 있게 하여, 이렇게 반복되는 오버헤드를 줄입니다.
> I build [Diffio AI](https://diffio.ai/), which removes noise from speech recordings and is built to keep the speaker’s voice and words. Our 3.5 model has an autoregressive language-model path and a diffusion component. A diffusion loop launches the same GPU kernels over and over, so launch overhead is a natural target. A CUDA graph records a GPU execution sequence so it can be replayed with stable memory addresses, which reduces that repeated overhead.

## 무엇을 캡처했나 / What we captured

결정론적인(deterministic) 확산 궤적을 캡처했고, 이와 관련해 세 가지를 결정했습니다.

- **무작위성은 바깥에 둡니다.** 초기 무작위 노이즈는 캡처 바깥에서 뽑으므로, 그래프에는 결정론적인 작업만 기록됩니다.
- **입력은 공유하지 않습니다.** 그래프 입력은 전용(private) 버퍼에 두고, 하나의 노이즈 제거(denoising) 스케줄러만 이 버퍼를 사용합니다.
- **조회는 CPU에서 합니다.** 디코더 캐시 인덱스를 CPU로 옮겨, GPU에서 CPU로 값을 가져오는 조회가 반복되는 것을 피했습니다.

> We captured the deterministic diffusion trajectory and made three choices around it.
> - **Randomness stays outside.** The initial random noise is drawn outside capture, so the graph records only the deterministic work.
> - **Inputs stay private.** Graph inputs live in private buffers, with a single denoising scheduler using them.
> - **Lookups stay on the CPU.** Moving decoder cache indices to the CPU avoided repeated GPU-to-CPU lookups.

API 호출 형태는 간단합니다. 아래는 문서에 나온 호출 방식을 간략히 옮긴 것이며, 실제 프로덕션 코드는 아닙니다:
> The shape of the API is short. This is a sketch of the documented call, not our production code:

```python
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, capture_error_mode="thread_local"):
    output = denoising_trajectory(private_inputs)

graph.replay()
```

## 격리된 코드에서는 드러나지 않은 실패 / The failure isolated code did not show

그래프는 격리된 환경에서는 잘 동작했습니다. 그러나 통합된 서비스 안에서 실행하자 실패했습니다. 캡처하는 동안 단어 정렬(word alignment)이 다른 스레드에서 CUDA 작업을 수행했기 때문입니다. 기본값인 전역(global) 캡처 모드에서는 안전하지 않은 연산을 잡아내는 오류 검사에 이 다른 스레드의 작업이 걸렸습니다.
> The graph worked in isolation. It failed once it ran inside the integrated service, because word alignment performed CUDA work on another thread during capture. Under the default global capture mode, that other thread’s work tripped the error checks for unsafe operations.

스레드 로컬(thread-local) 캡처는 이 검사를 캡처 중인 스레드로 한정하며, 이것으로 앞서 관찰한 실패가 해결되었습니다. 단일 스케줄러와 전용 버퍼도 그대로 함께 유지했습니다.
> Thread-local capture restricts those checks to the capturing thread, and that resolved the failure we observed. We kept the single scheduler and the private buffers alongside it.

해결책보다 주의할 점이 더 중요합니다. 이 전체를 하나의 완결된 구성으로 검증했습니다. 캡처 모드만 바꾼다고 해서 공유 버퍼가 안전해지지는 않습니다. 캡처 모드는 드라이버가 무엇을 검사하는지를 바꿀 뿐, 코드가 하는 일을 바꾸지는 않습니다. 모드별 스레드 간 검사는 [캡처 모드 문서](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.graph.html)에 설명되어 있습니다.
> The caution matters more than the fix. We validated this as a complete configuration. Changing the capture mode alone does not make shared buffers safe: it changes what the driver checks, not what your code does. The [capture-mode documentation](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.graph.html) describes the cross-thread checks for each mode.

## 결과 / Results

| 요청 시간 중앙값, 1분 길이 입력 / Median request, one minute of input | 시간 / Time |
| --- | --- |
| 기준선 / Baseline | 16.445초 |
| 캡처한 CUDA 그래프 / Captured CUDA graph | 12.916초 |

이 값은 로컬 런타임에서 측정한 것입니다. 로컬에서 수행하는 전사(transcription)와 정렬, 출력 생성이 포함됩니다. 스토리지, 점수 산출(scoring), 게이트웨이로 이루어진 배포 경로는 포함되지 않습니다. 이 값을 배포 환경의 전체 요청 시간이 줄었다는 뜻으로 읽어서는 안 됩니다.
> This is a local-runtime measurement. It includes local transcription, alignment and generation of the output. It excludes the deployed path: storage, scoring and the gateway. It should not be read as a reduction in complete deployed request time.

## 출력을 확인한 방법 / How we checked the output

그래프가 더 빨라도 오디오가 그대로여야만 쓸모가 있습니다. 전사 텍스트(transcript)를 고정한 채 평가 클립 232개 전체에서 디코딩한 PCM, 즉 파형의 수치 샘플을 기준선과 비교했습니다. 모든 클립에서 일치했습니다.
> A faster graph is only useful if the audio is unchanged. We compared decoded PCM, the waveform’s numerical samples, against the baseline across all 232 evaluation clips with frozen transcripts. They matched on every clip.

WAV 파일의 바이트를 비교했다면 실제로는 없는 차이가 나타났을 것입니다. 메타데이터의 타임스탬프가 실행할 때마다 바뀌기 때문입니다. 파일이 아니라 샘플을 비교하세요.
> Comparing WAV file bytes would have given false differences, because metadata timestamps change between runs. Compare the samples, not the files.

## 시도했지만 채택하지 않은 것 / What we tried and did not rely on

더 넓은 범위의 컴파일도 시험했습니다. 언어 모델 경로 전체를 컴파일하는 데는 첫 사용 시 약 117초, 새로운 입력 형태(shape)에서는 62초가 걸렸습니다. 캡처 전에 컴파일을 마칠 수 있는 구성이라면 컴파일 비용만으로 배제할 이유는 없습니다. 하지만 시험한 구성들에서는 전체 요청 지연 시간이 줄어든다는 점을 확인하지 못했습니다. 측정으로 이득이 확인된 것은 범위가 더 좁은 변경, 즉 결정론적 궤적을 캡처한 그래프입니다.
> We also tested broader compilation. Compiling the whole language-model path cost about 117 s on first use and 62 s on a new input shape. Compile cost alone would not rule out a configuration whose compilation could finish before capture, but the configurations we tested did not establish a reduction in complete-request latency. The narrower change, a captured graph around the deterministic trajectory, is the one with a measured gain.

## 실용적인 지침 / Practical guidance

1. 다른 스레드가 실행 중인 통합 프로세스 안에서 캡처를 시험하세요. 격리된 그래프 코드에서는 이번 실패가 드러나지 않았습니다.
2. `capture_error_mode`는 버퍼 소유권과 함께 검증해야 하는 구성의 일부로 다루세요. 안전 스위치가 아닙니다.
3. 요청별 무작위성은 캡처 바깥에서 뽑으세요.
4. 파일 바이트를 비교하는 대신, 조건(conditioning) 입력을 고정하고 디코딩한 샘플로 검증하세요. 이때 평가 세트는 각자의 용도에 의미가 있을 만큼 커야 합니다.
5. 시간을 측정할 때마다 측정 범위를 밝히세요. 로컬 런타임에서 이득이 있다는 것과 배포 환경에서 이득이 있다는 것은 서로 다른 주장입니다.

> 1. Test capture in the integrated process, with its other threads running. Our isolated graph code did not reveal this failure.
> 2. Treat `capture_error_mode` as part of a configuration you validate, alongside buffer ownership. It is not a safety switch.
> 3. Draw per-request randomness outside capture.
> 4. Verify on decoded samples with frozen conditioning inputs, on a set large enough to matter to you, instead of comparing file bytes.
> 5. State the boundary of each timing. A local-runtime gain and a deployed gain are different claims.

## 한계와 다음 단계 / Limits and next steps

이 결과는 GPU 한 종류, 모델 하나, 평가 세트 하나에서 얻은 것입니다. 다른 워크로드에도 적용되는 일반적인 추정치가 아닙니다. 측정값은 시험에 사용한 1분 길이 입력을 기준으로 하며, 이 단계 이후의 배포 작업에는 별도의 결과가 있습니다. 기각한 실험과 원시 측정값을 포함한 전체 연구는 [모델 배포에 관한 글](https://diffio.ai/blog/efficient-model-deployment-modal/)에서 볼 수 있습니다.
> These results come from one GPU type, one model and one evaluation set. They are not a general estimate for other workloads. The measurements are on the one-minute input we tested, and our deployment work beyond this stage has its own results. The full study, with its rejected experiments and raw measurements, is in our [write-up on model deployment](https://diffio.ai/blog/efficient-model-deployment-modal/).
