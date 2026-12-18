---
layout: blog_detail
title: "PyTorch 2.16 출시 공지"
author: PyTorch Foundation
author_type: Organization
ext_author: Junghwan Park (박정환)
image: /assets/blog/2026-12-17-pytorch-2-16-release-blog/hero.png
category: ["pytorch.org", "translation"]
date: 2026-12-17 12:00:00
org_title: "PyTorch 2.16 Release Blog"
org_link: https://pytorch.org/blog/pytorch-2-16-release-blog/
---

PyTorch® 2.16([릴리즈 노트](https://github.com/pytorch/pytorch/releases/tag/v2.16.0))의 출시를 발표하게 되어 기쁩니다!
> We are excited to announce the release of PyTorch® 2.16 ([release notes](https://github.com/pytorch/pytorch/releases/tag/v2.16.0))!

PyTorch 2.16 릴리즈에는 다음과 같은 변경 사항이 포함되어 있습니다:

- **torch.distributed.\_transport의 Mooncake 지원**: 새 Mooncake 백엔드는 엔드포인트(endpoint) 하나를 여러 피어(peer)에 연결할 수 있습니다.
- **TCP Store와 NCCL TCP의 선택적(opt-in) TLS**: 이제 NCCL TCP와 TCP Store에 TLS를 설정해, 랑데부(rendezvous)와 분산 학습 중의 네트워크 트래픽을 암호화할 수 있습니다.
- **공개 함수형 집합 통신(functional collectives)과 Python으로 정의하는 c10d 백엔드**: torch.compile까지 그대로 전달되는 집합 통신별 NCCL 설정을 함께 제공합니다
- **서빙을 위한 사전(ahead-of-time) 컴파일**: 컴파일한 커널을 함께 담아 배포하는 Dynamo 기반 사전 컴파일(precompile) 캡처와, AOTInductor 모델을 위한 CUDA 그래프 재생(replay)을 제공합니다
- **Apple Silicon이 어텐션, LSTM, FFT를 네이티브 Metal 커널로 이전**: 어텐션이 MPSGraph보다 약 2배 빨라지고, MPS에서 MXFP8과 NVFP4 행렬 곱(matmul)을 지원합니다
- **전문가 혼합(MoE, mixture-of-experts) 학습을 위한 FSDP2**: 네이티브 Shard(1) 복사, 균등하지 않은 샤딩(uneven sharding), 전문가 병렬(expert-parallel) 그룹의 메모리 사용량 감소를 제공합니다
- **더 넓은 플랫폼 지원**: CUDA 13.5 및 ROCm 10.2 휠, AMD GPU의 FlyDSL 어텐션 및 MoE 커널과 대칭 메모리(symmetric memory), Intel GPU에서 확장된 어텐션, MoE, 낮은 정밀도(low-precision) 지원, macOS 휠의 oneDNN

> The PyTorch 2.16 release features the following changes:
> - **Mooncake support in torch.distributed.\_transport,** the new Mooncake backend can connect one endpoint to many peers.
> - **Opt-in TLS in TCP Store and NCCL TCP,** you can now  configured NCCL TCP and TPC store with TLS to encrypt network traffic during rendezvous and distributed training.
> - **Public functional collectives and Python-defined c10d backends,** with per-collective NCCL configuration that flows through torch.compile
> - **Ahead-of-time compilation for serving,** with a Dynamo-based precompile capture that ships its compiled kernels, and CUDA graph replay for AOTInductor models
> - **Apple Silicon moves attention, LSTM and FFT to native Metal kernels,** with about 2x faster attention than MPSGraph and MXFP8 and NVFP4 matmuls on MPS
> - **FSDP2 for mixture-of-experts training,** with native Shard(1) copies, uneven sharding and lower memory on expert-parallel groups
> - **Broader platform support** with CUDA 13.5 and ROCm 10.2 wheels, FlyDSL attention and MoE kernels and symmetric memory on AMD GPUs, expanded attention, MoE, and low-precision support on Intel GPUs, and oneDNN in macOS wheels

이번 릴리즈는 PyTorch 2.15 이후 597명의 기여자로부터 3,206회의 커밋으로 구성되었습니다. 헌신적인 커뮤니티의 기여에 진심으로 감사드립니다. 언제나 그렇듯, 새로운 버전을 사용해 보시고 문제가 있으면 보고해 주시면 2.16을 개선하는 데 도움이 됩니다. PyTorch 2 시리즈를 시작하는 방법에 대한 자세한 정보는 [시작하기](https://pytorch.org/get-started/locally/) 페이지에서 확인할 수 있습니다.
> This release is composed of 3,206 commits from 597 contributors since PyTorch 2.15. We want to sincerely thank our dedicated community for your contributions. As always, we encourage you to try these out and report any issues as we improve 2.16. More information about how to get started with the PyTorch 2-series can be found at our [Getting Started](https://pytorch.org/get-started/locally/) page.

PyTorch 2.16에 대해 궁금한 점이 있다면 2026년 12월 18일 금요일 오전 9시(태평양 표준시, PST)에 열리는 Q&A 웨비나에서 물어봐 주세요. Kapil Sharma와 Andrey Talman(Meta), Nikita Shulga(Thinking Machines Lab), Eikan Wang(Intel)이 2.16 릴리즈를 개괄하고, PyTorch와 이번 릴리즈의 새로운 기능에 대한 커뮤니티의 질문에 답변합니다. 진행은 Chris Gottbrath가 맡습니다. [지금 등록하세요.](https://pytorch.org/event/pytorch-2-16-release-live-qa/)
> Bring any questions you may have about PyTorch 2.16 to our Q&A webinar on Friday, December 18, 2026, at 9 AM PST. Kapil Sharma and Andrey Talman (Meta), Nikita Shulga (Thinking Machines Lab), and Eikan Wang (Intel) will share an overview of the 2.16 release and answer community questions about PyTorch and the new capabilities in this release, moderated by Chris Gottbrath. [Register here.](https://pytorch.org/event/pytorch-2-16-release-live-qa/)

2.x 시리즈 전반에 걸쳐 PyTorch는 연구 중심의 프레임워크에서, 대규모 프로덕션 학습 및 추론을 위한 통합된 하드웨어에 구애받지 않는(hardware-agnostic) 플랫폼으로 진화해 왔습니다. [PyTorch 2.14](https://pytorch.kr/blog/2026/pytorch-2-14-release-blog/)는 Inductor의 CuTeDSL 경로를 NVGEMM으로 성숙시켰고, 새로 작성한 NCCL 백엔드를 미리 선보였으며, Apple Silicon에 네이티브 선형대수를 도입했습니다. [PyTorch 2.15](https://pytorch.kr/blog/2026/pytorch-2-15-release-blog/)는 새로 작성한 NCCL 백엔드를 기본값으로 만들었고, 단방향(one-sided) 전송을 도입했으며, Apple Silicon에 FP8을 가져왔습니다.
> Throughout the 2.x series, PyTorch has been evolving from a research-first framework into a unified, hardware-agnostic platform for production training and inference at scale. [PyTorch 2.14](https://pytorch.org/blog/pytorch-2-14-release-blog/) matured Inductor’s CuTeDSL path into NVGEMM, previewed the rewritten NCCL backend, and brought native linear algebra to Apple Silicon. [PyTorch 2.15](https://pytorch.org/blog/pytorch-2-15-release-blog/) made the rewritten NCCL backend the default, introduced one-sided transports, and brought FP8 to Apple Silicon.

PyTorch 2.16은 그 작업 위에 쌓아 올린 릴리즈입니다. 레거시 NCCL 백엔드가 오픈 소스 빌드에서 빠지고, torch.distributed에는 부분 암호화(partial encryption), 두 번째 전송 백엔드, 공개 함수형 집합 통신, Python 백엔드가 추가됩니다. 사전 컴파일(precompile)과 AOTInductor가 서빙 경로의 더 많은 부분을 맡습니다. Apple Silicon은 남아 있던 가장 무거운 연산자들을 Metal로 옮기고, 블록 스케일(block-scaled) 낮은 정밀도 행렬 곱을 추가합니다. AMD는 FlyDSL을 어텐션과 MoE 커널로 확장하고, Intel GPU는 어텐션, MoE, 낮은 정밀도 AI 워크로드 지원을 넓힙니다.
> PyTorch 2.16 builds on that work. The legacy NCCL backend leaves open source builds, and torch.distributed gains partial encryption, a second transport backend, public functional collectives and Python backends. Precompile and AOTInductor take on more of the serving path. Apple Silicon moves its heaviest remaining operators onto Metal and adds block-scaled low-precision matmuls. AMD extends FlyDSL to attention and MoE kernels, and Intel GPUs expand support for attention, MoE, and low-precision AI workloads.

## 분산 학습 / Distributed Training

### 분산 전송: Mooncake 백엔드, 다중 피어, 알림 / Distributed Transport: Mooncake Backend, Multi-Peer and Notifications

PyTorch 2.15에서 최소한의 API와 유일한 백엔드인 NIXL을 갖춘 프로토타입으로 `torch.distributed._transport`를 도입했습니다. 그 뒤로 많은 부분을 다듬었고, 이제 torchtitan과 TitanRL에서 기본으로 사용하고 있습니다.
> We introduced torch.distributed.\_transport in PyTorch 2.15 as a prototype with a minimal API and NIXL as the only backend. Since then, we’ve added significant polish and are now using it by default in torchtitan and TitanRL.

새 Mooncake 백엔드를 사용하면, 이미 서빙이나 강화 학습(RL) 스택에서 [Mooncake](https://github.com/kvcache-ai/Mooncake)를 쓰는 팀이 전송 계층(transfer layer)을 바꾸지 않고도 `torch.distributed._transport`로 학습기(trainer)와 추론 엔진 사이에서 가중치와 텐서를 옮길 수 있습니다.
> The new Mooncake backend lets teams that already use [Mooncake](https://github.com/kvcache-ai/Mooncake) in their serving or RL stack move weights and tensors between trainers and inference engines with torch.distributed.\_transport, without changing their transfer layer

주요 새 기능은 다음과 같습니다:

- Mooncake 백엔드: 이제 전송이 Mooncake 전송 엔진(transfer engine)을 지원하므로, 이미 Mooncake를 쓰고 있거나 단순히 더 많은 선택지를 원한다면 이전하기가 더 쉬워집니다
- 다중 피어(multi-peer): 피어마다 전송 인스턴스를 하나씩 둘 필요 없이, 이제 전송 인스턴스 하나가 여러 피어를 지원합니다. 일부 백엔드에서는 스레드 하나만 사용하므로 훨씬 효율적이고, 사용법도 간단해집니다. `Transport.connect`와 `Transport.connect_rank`를 여러 번 호출할 수 있습니다.
- 알림(notifications): 알림 API를 사용하면 별도의 사이드밴드(sideband) 통신 없이 전송을 통해 직접 신호를 주고받을 수 있습니다. 엔드포인트는 `send_notification`으로 작은 메시지를 보내고, `notification=`으로 읽기나 쓰기에 메시지를 붙이며, `poll_notifications`나 `wait_notifications`로 메시지를 받습니다.
- 슬라이스(slices): 이제 메모리 뷰(memory view)와 원격 버퍼(remote buffer)를 슬라이스할 수 있으므로, 큰 버퍼 하나를 등록해 두고 나중에 어떻게 쓸지 정할 수 있습니다. 등록 횟수를 줄이면 성능이 좋아지고, 가중치 동기화(weight sync)와 재샤딩(resharding)을 유연하게 할 수 있습니다.

> Key new features:
> - mooncake backend: transport now supports the mooncake transfer engine which makes it easier to migrate if you’re already using mooncake or just want more options
> - multi-peer: we now support multiple peers per transport instance rather than requiring one transport per peer. This is much more efficient for certain backends by using only a single thread and simplifies usage. You can use `Transport.connect` and `Transport.connect_rank` multiple times.
> - notifications: the notifications API allows you to do signaling directly via transport rather than having to use a sideband for communication. An endpoint sends a small message with `send_notification`, attaches one to a read or write with `notification=`, and receives with `poll_notifications` or `wait_notifications`.
> - slices: you can now slice memory views and remote buffers so you can register a large buffer and decide how you want to use it later. This improves performance when you reduce the number of registrations and allows for flexibility in weight sync and resharding.

API 안정성: Unstable
> API Unstable

(PR [#202780](https://github.com/pytorch/pytorch/pull/202780), [#203461](https://github.com/pytorch/pytorch/pull/203461), [#204136](https://github.com/pytorch/pytorch/pull/204136) 및 [#204249](https://github.com/pytorch/pytorch/pull/204249) 작성: Atharva Kshirsagar, Red Hat; [#202535](https://github.com/pytorch/pytorch/pull/202535), [#202536](https://github.com/pytorch/pytorch/pull/202536), [#202670](https://github.com/pytorch/pytorch/pull/202670), [#204113](https://github.com/pytorch/pytorch/pull/204113) 및 [#205197](https://github.com/pytorch/pytorch/pull/205197) 작성: Tristan Rice, Meta)
> (PRs [#202780](https://github.com/pytorch/pytorch/pull/202780), [#203461](https://github.com/pytorch/pytorch/pull/203461), [#204136](https://github.com/pytorch/pytorch/pull/204136) and [#204249](https://github.com/pytorch/pytorch/pull/204249) by Atharva Kshirsagar, Red Hat; [#202535](https://github.com/pytorch/pytorch/pull/202535), [#202536](https://github.com/pytorch/pytorch/pull/202536), [#202670](https://github.com/pytorch/pytorch/pull/202670), [#204113](https://github.com/pytorch/pytorch/pull/204113) and [#205197](https://github.com/pytorch/pytorch/pull/205197) by Tristan Rice, Meta)

### 보안: TCPStore와 NCCL을 위한 TLS / Security: TLS for TCPStore and NCCL

참고: 항상 안전한 환경에서 PyTorch를 실행할 것을 권장하며, PyTorch는 어떠한 안전성이나 보안도 보장하지 않습니다. 이 기능들은 추가적인 보안 도구를 제공하기 위한 것이며, 그 자체만으로는 공격자로부터의 보호를 보장하기에 결코 충분하지 않습니다.
> NOTE: We recommend that you always run PyTorch in a secure environment and provide no safety or security guarantees. These features are intended to give you additional security tools but are absolutely not sufficient by themselves to guarantee protection against an attacker.

분산 처리의 핵심 구성 요소에서 TLS를 켤 수 있는 선택적(opt-in) 플래그를 추가했습니다. torchrun과 `init_process_group`이 랑데부(rendezvous)에 쓰는 키-값 저장소인 TCPStore는 지금까지 늘 인증되지 않은 평문(plaintext)을 보냈습니다. 2.16에서는 상호 인증서 인증(mutual certificate authentication)이나 TLS 1.3 사전 공유 키(pre-shared key)로 이 트래픽을 TLS로 암호화할 수 있습니다. TLS는 키워드 인자나 `TORCH_TCPSTORE_TLS_{CERT,KEY,CA}` 환경 변수로 설정합니다.
> We’ve added opt-in flags to enable TLS in key components of distributed. TCPStore, the key-value store that torchrun and `init_process_group` use for rendezvous, has always sent unauthenticated plaintext. In 2.16 it can encrypt that traffic with TLS, either with mutual certificate authentication or with TLS 1.3 pre-shared keys. TLS is configured through keyword arguments or the `TORCH_TCPSTORE_TLS_{CERT,KEY,CA}` environment variables.

NCCL 2.32.3은 자체 TCP 소켓을 TLS 1.3 사전 공유 키로 암호화할 수 있습니다. 이 기능은 `ProcessGroupNCCL.Options.encryption_psk`로 사용할 수 있습니다. NCCL은 기본적으로 TLS 지원 없이 빌드되므로, 이 기능을 켜려면 `TLS_BACKEND=OPENSS3`으로 NCCL을 소스에서 컴파일해야 합니다(자세한 정보는 [여기](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/setup.html#building-with-tls-support)에서 볼 수 있습니다). (옮긴이 주: 원문 표기를 그대로 옮겼습니다. 링크한 NCCL 문서에 따르면 `TLS_BACKEND`에 허용되는 값은 `OPENSSL3`입니다.) 이 기능은 RDMA/NVLink 트래픽은 암호화하지 않습니다.
> NCCL 2.32.3 can encrypt its own TCP sockets with a TLS 1.3 pre-shared key. This is exposed via `ProcessGroupNCCL.Options.encryption_psk`. NCCL builds without TLS support by default so will require compiling NCCL from source with TLS\_BACKEND=OPENSS3 to enable this (more information available [here](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/setup.html#building-with-tls-support)). This does not encrypt RDMA/nvlink traffic.

API 안정성: Unstable
> API Unstable

(PR [#204159](https://github.com/pytorch/pytorch/pull/204159), [#204294](https://github.com/pytorch/pytorch/pull/204294), [#204291](https://github.com/pytorch/pytorch/pull/204291), [#204260](https://github.com/pytorch/pytorch/pull/204260) 및 [#204261](https://github.com/pytorch/pytorch/pull/204261) 작성: Tristan Rice, Meta)
> (PRs [#204159](https://github.com/pytorch/pytorch/pull/204159), [#204294](https://github.com/pytorch/pytorch/pull/204294), [#204291](https://github.com/pytorch/pytorch/pull/204291), [#204260](https://github.com/pytorch/pytorch/pull/204260) and [#204261](https://github.com/pytorch/pytorch/pull/204261) by Tristan Rice, Meta)

### 공개 함수형 집합 통신, 집합 통신별 설정, Python 백엔드 / Public Functional Collectives, Per-Collective Configs, and Python Backends

PyTorch 2.16은 핵심 `torch.distributed` 집합 통신 및 백엔드 API를 안정화하고 확장합니다. 함수형 집합 통신(functional collectives)은 DTensor, FSDP2, TorchTitan, torch.compile의 분산 지원을 뒷받침하는데, 이제 `torch.distributed.functional_collectives` 모듈이 안정(stable) 상태가 되었고 기본 함수(broadcast 포함)에서 autograd를 지원합니다. 함수형 집합 통신에는 미분 가능한(differentiable) reduce, gather, scatter 연산도 추가되었으며, `torch.distributed.nn.functional`은 이제 지원 중단(deprecated)되었습니다.
> PyTorch 2.16 stabilizes and expands the core `torch.distributed` collective and backend APIs. Functional collectives, which underpin DTensor, FSDP2, TorchTitan, and torch.compile’s distributed support, `torch.distributed.functional_collectives` module is now stable, with autograd supported on the base functions (including broadcast). Functional collectives also adds differentiable reduce, gather, and scatter ops, and `torch.distributed.nn.functional` is now deprecated.

이제 집합 통신은 호출마다 설정(config) 인자도 받습니다. NCCL 2.31 이상과 RCCL 2.31 이상에서는 새로 작성한 NCCL 백엔드가 해당 집합 통신을 위한 `ncclCollConfig_t`를 만듭니다. 이 설정은 함수형 연산, autograd, 내보내기(export), Inductor를 거쳐도 유지됩니다. Inductor에서는 버킷팅(bucketing)이 설정에 따라 집합 통신을 묶습니다.
> Collectives also accept a per-call config argument. On NCCL 2.31+ and RCCL 2.31+, the rewritten NCCL backend builds an `ncclCollConfig_t` for that collective, and configs are preserved through functional ops, autograd, export, and Inductor, where bucketing groups collectives by config.

커스텀 통신 백엔드의 경우, dist.BackendBase를 사용하면 c10d 프로세스 그룹 백엔드를 C++ 대신 Python으로 작성할 수 있습니다. 함께 제공되는 문서는 `torch.distributed.backends` 진입점(entry-point) 등록, Work 서브클래스(`get_future_result` 포함), 지원 기능 플래그(capability flag), 백엔드별 집합 통신을 다룹니다. 테스트 전용 FakeProcessGroup이 이제 Python 백엔드가 되었으므로, 테스트 모듈을 import하지 않아도 `init_process_group("fake")`가 동작합니다. 프로세스 그룹 훅(hook)도 이제 `split_group`, `new_window`, `reconfigure`에서 실행되며, Flight Recorder는 이제 Gloo 집합 통신도 기록합니다.
> For custom communication backends, dist.BackendBase lets users write c10d process group backends in Python instead of C++, with documentation covering `torch.distributed.backends` entry-point registration, Work subclasses (including `get_future_result`), capability flags, and backend-specific collectives. The test-only FakeProcessGroup is now a Python backend, so `init_process_group("fake")` works without importing a testing module. Process group hooks also now fire on `split_group`, `new_window`, and `reconfigure`, and Flight Recorder now records Gloo collectives.

(PR [#200479](https://github.com/pytorch/pytorch/pull/200479), [#200480](https://github.com/pytorch/pytorch/pull/200480), [#200880](https://github.com/pytorch/pytorch/pull/200880), [#200881](https://github.com/pytorch/pytorch/pull/200881), [#200882](https://github.com/pytorch/pytorch/pull/200882), [#194826](https://github.com/pytorch/pytorch/pull/194826), [#199224](https://github.com/pytorch/pytorch/pull/199224), [#200689](https://github.com/pytorch/pytorch/pull/200689), [#202141](https://github.com/pytorch/pytorch/pull/202141), [#202176](https://github.com/pytorch/pytorch/pull/202176), [#203539](https://github.com/pytorch/pytorch/pull/203539), [#203541](https://github.com/pytorch/pytorch/pull/203541), [#203328](https://github.com/pytorch/pytorch/pull/203328), [#203543](https://github.com/pytorch/pytorch/pull/203543) 및 [#203544](https://github.com/pytorch/pytorch/pull/203544) 작성: Tristan Rice, Meta; [#202250](https://github.com/pytorch/pytorch/pull/202250) 작성: Chinmay Kuchinad, AMD)
> (PRs [#200479](https://github.com/pytorch/pytorch/pull/200479), [#200480](https://github.com/pytorch/pytorch/pull/200480), [#200880](https://github.com/pytorch/pytorch/pull/200880), [#200881](https://github.com/pytorch/pytorch/pull/200881), [#200882](https://github.com/pytorch/pytorch/pull/200882), [#194826](https://github.com/pytorch/pytorch/pull/194826), [#199224](https://github.com/pytorch/pytorch/pull/199224), [#200689](https://github.com/pytorch/pytorch/pull/200689), [#202141](https://github.com/pytorch/pytorch/pull/202141), [#202176](https://github.com/pytorch/pytorch/pull/202176), [#203539](https://github.com/pytorch/pytorch/pull/203539), [#203541](https://github.com/pytorch/pytorch/pull/203541), [#203328](https://github.com/pytorch/pytorch/pull/203328), [#203543](https://github.com/pytorch/pytorch/pull/203543) and [#203544](https://github.com/pytorch/pytorch/pull/203544) by Tristan Rice, Meta; [#202250](https://github.com/pytorch/pytorch/pull/202250) by Chinmay Kuchinad, AMD)

### FSDP2: 0이 아닌 차원 샤딩의 속도 향상과 전문가 병렬의 메모리 절감 / FSDP2: Faster Non-Zero-Dimension Sharding and Lower Memory for Expert Parallelism

FSDP2는 0이 아닌 차원(non-zero dimension)의 샤드를 복사할 때 집합 통신의 양쪽에서 중간 버퍼를 거쳤기 때문에, Shard(1)과 Shard(2) 레이아웃은 비용이 컸습니다. 새로운 네이티브 연산은 집합 통신 버퍼와 매개변수 또는 변화도 레이아웃 사이에서 직접 복사하며, `FSDPModule.set_reduce_scatter_input_fn`과 `torch.distributed.fsdp.experimental`로 선택해 사용할 수 있습니다. FSDP2는 0이 아닌 차원에서의 균등하지 않은 샤딩(uneven sharding)도 지원합니다.
> FSDP2 copies shards on non-zero dimensions through intermediate buffers on both sides of its collectives, which made Shard(1) and Shard(2) layouts expensive. New native ops copy directly between a collective buffer and the parameter or gradient layout, opted into through `FSDPModule.set_reduce_scatter_input_fn` and `torch.distributed.fsdp.experimental`. FSDP2 also supports uneven sharding on non-zero dimensions.

크기가 1인 샤드 메시(shard mesh) 위의 전문가 병렬(expert-parallel) 그룹은 이제 reduce-scatter 버퍼와 copy-in을 완전히 건너뜁니다. EP64를 사용하는 64-GPU MoE 레시피에서는 이로써 6.17 GiB 크기의 연속(contiguous) 할당이 사라지는데, 이전에는 이 할당 때문에 첫 스텝에서 메모리가 부족했습니다. 스트림을 더 세밀하게 제어하는 두 가지 새 훅이 있습니다:

- `set_unshard_in_current_stream`은 여러 스트림에 걸친 단편화(fragmentation)를 피하도록 현재 스트림에서 all-gather를 발행합니다.
- `get_all_gather_copy_in_stream`을 사용하면 활성화 오프로더(activation offloader)가 자신의 호스트-디바이스 복사와 FSDP의 복사 사이의 순서를 정할 수 있습니다.

> Expert-parallel groups on a size-1 shard mesh now skip the reduce-scatter buffer and copy-in entirely. On a 64-GPU MoE recipe with EP64, this removes a 6.17 GiB contiguous allocation that previously ran the first step out of memory. Two new hooks give finer stream control:
> - `set_unshard_in_current_stream` issues all-gathers from the current stream to avoid fragmentation across streams.
> - `get_all_gather_copy_in_stream` lets activation offloaders order their own host-to-device copies against FSDP’s.

AMD GPU에서는 `set_custom_all_reduce`로 HSDP 변화도 복제(gradient replication)를 위한 샤딩된 릴레이(sharded relay) all-reduce를 사용할 수 있습니다.
> On AMD GPUs, `set_custom_all_reduce` enables a sharded relay all-reduce for HSDP gradient replication.

API 안정성: Unstable
> API Unstable

(PR [#197204](https://github.com/pytorch/pytorch/pull/197204), [#197701](https://github.com/pytorch/pytorch/pull/197701), [#200034](https://github.com/pytorch/pytorch/pull/200034), [#200179](https://github.com/pytorch/pytorch/pull/200179), [#203465](https://github.com/pytorch/pytorch/pull/203465) 및 [#202343](https://github.com/pytorch/pytorch/pull/202343) 작성: Wei Feng, Meta; [#204942](https://github.com/pytorch/pytorch/pull/204942), [#204750](https://github.com/pytorch/pytorch/pull/204750) 및 [#204752](https://github.com/pytorch/pytorch/pull/204752) 작성: Chien-Chin Huang, Meta; [#205180](https://github.com/pytorch/pytorch/pull/205180) 작성: Animesh Jain, Meta; [#203312](https://github.com/pytorch/pytorch/pull/203312) 작성: Kaustubh Vartak, Meta)
> (PRs [#197204](https://github.com/pytorch/pytorch/pull/197204), [#197701](https://github.com/pytorch/pytorch/pull/197701), [#200034](https://github.com/pytorch/pytorch/pull/200034), [#200179](https://github.com/pytorch/pytorch/pull/200179), [#203465](https://github.com/pytorch/pytorch/pull/203465) and [#202343](https://github.com/pytorch/pytorch/pull/202343) by Wei Feng, Meta; [#204942](https://github.com/pytorch/pytorch/pull/204942), [#204750](https://github.com/pytorch/pytorch/pull/204750) and [#204752](https://github.com/pytorch/pytorch/pull/204752) by Chien-Chin Huang, Meta; [#205180](https://github.com/pytorch/pytorch/pull/205180) by Animesh Jain, Meta; [#203312](https://github.com/pytorch/pytorch/pull/203312) by Kaustubh Vartak, Meta)

## 성능 개선 / Performance Improvements

### 어텐션, LSTM, FFT, 정규화의 네이티브 Metal 이전 / Attention, LSTM, FFT and Normalization Move to Native Metal

연산을 네이티브 Metal로 구현하면 Apple의 AI 가속 하드웨어를 활용할 수 있습니다. 2.14와 2.15에서 진행한 이전(migration)에 이어, 더 많은 MPS 연산자가 MPSGraph에서 네이티브 Metal 커널로 옮겨 갑니다:

- **어텐션(Attention):** 이제 전부 Metal에서 실행됩니다. 55개의 bf16 shape에서 MPSGraph보다 M5 Pro에서 2.44배, M3 Ultra에서 2.07배 빠르며(기하 평균), 이제 프리필(prefill) 커널이 모든 헤드 차원(head dimension)을 처리합니다.
- **LSTM:** 순전파(forward)는 1.34배, 역전파(backward)는 1.70배 빨라졌습니다(44개 shape에 대한 기하 평균).
- **FFT:** 복소수-복소수(complex-to-complex) 변환은 Hugging Face 모델에서 추출한 143개 shape에서 1.64배, 실수-복소수(real-to-complex) 변환은 335개 shape에서 2.27배 빨라졌으며, 둘 다 M5 Pro 기준입니다.
- **Layer norm 역전파:** 3.45배 빨라졌습니다(126개 사례에 대한 기하 평균).

> Native Metal implementations of ops can take advantage of the Apple AI acceleration hardware. Building on the migrations in 2.14 and 2.15, more MPS operators move from MPSGraph to native Metal kernels:
> - **Attention:** now runs entirely in Metal. Across 55 bf16 shapes, it is 2.44x faster than MPSGraph on M5 Pro and 2.07x faster on M3 Ultra (geometric mean), and the prefill kernel now handles any head dimension.
> - **LSTM:** forward is 1.34x faster and backward 1.70x faster (geometric mean over 44 shapes).
> - **FFT:** complex-to-complex transforms are 1.64x faster over 143 shapes mined from Hugging Face models, and real-to-complex transforms 2.27x faster over 335 shapes, both on M5 Pro.
> - **Layer norm backward:** 3.45x faster (geometric mean over 126 cases).

배치 정규화(batch norm), 풀링, 회귀 손실 함수, `unique`, softmax 역전파, `dot`, `addmv` 등도 Metal로 옮겨 갑니다. 브로드캐스트 이항 연산(broadcast binary op)은 M5 Pro의 bf16에서 1.35배 빨라집니다. 스트라이드(stride)가 1인 `max_pool2d`는 이제 NaN을 전파합니다. MPSGraph는 NaN을 조용히 버렸습니다. 새로운 실행 레이아웃(launch layout)은 upsample 순전파도 고치는데, 이 연산은 Stable Diffusion UNet의 업 블록(up-block) 같은 shape에서 2.13보다 약 5.6배 느려져 있었습니다.
> Batch norm, pooling, the regression losses, `unique`, softmax backward, `dot`, `addmv` and others also move to Metal. Broadcast binary ops get 1.35x faster for bf16 on M5 Pro. Stride-1 `max_pool2d` now propagates NaNs, which MPSGraph silently dropped. A new launch layout also fixes upsample forward, which had become about 5.6x slower than in 2.13 on shapes such as the Stable Diffusion UNet up-block.

(PR [#201745](https://github.com/pytorch/pytorch/pull/201745), [#201765](https://github.com/pytorch/pytorch/pull/201765), [#203032](https://github.com/pytorch/pytorch/pull/203032), [#203033](https://github.com/pytorch/pytorch/pull/203033), [#203457](https://github.com/pytorch/pytorch/pull/203457), [#203458](https://github.com/pytorch/pytorch/pull/203458), [#203459](https://github.com/pytorch/pytorch/pull/203459), [#201361](https://github.com/pytorch/pytorch/pull/201361), [#201411](https://github.com/pytorch/pytorch/pull/201411), [#203392](https://github.com/pytorch/pytorch/pull/203392), [#202744](https://github.com/pytorch/pytorch/pull/202744), [#202742](https://github.com/pytorch/pytorch/pull/202742) 및 [#202662](https://github.com/pytorch/pytorch/pull/202662) 작성: Irakli Salia, Hugging Face; [#201756](https://github.com/pytorch/pytorch/pull/201756), [#201751](https://github.com/pytorch/pytorch/pull/201751), [#201754](https://github.com/pytorch/pytorch/pull/201754), [#205038](https://github.com/pytorch/pytorch/pull/205038) 및 [#205477](https://github.com/pytorch/pytorch/pull/205477) 작성: Nikita Shulga, Thinking Machines Lab)
> (PRs [#201745](https://github.com/pytorch/pytorch/pull/201745), [#201765](https://github.com/pytorch/pytorch/pull/201765), [#203032](https://github.com/pytorch/pytorch/pull/203032), [#203033](https://github.com/pytorch/pytorch/pull/203033), [#203457](https://github.com/pytorch/pytorch/pull/203457), [#203458](https://github.com/pytorch/pytorch/pull/203458), [#203459](https://github.com/pytorch/pytorch/pull/203459), [#201361](https://github.com/pytorch/pytorch/pull/201361), [#201411](https://github.com/pytorch/pytorch/pull/201411), [#203392](https://github.com/pytorch/pytorch/pull/203392), [#202744](https://github.com/pytorch/pytorch/pull/202744), [#202742](https://github.com/pytorch/pytorch/pull/202742) and [#202662](https://github.com/pytorch/pytorch/pull/202662) by Irakli Salia, Hugging Face; [#201756](https://github.com/pytorch/pytorch/pull/201756), [#201751](https://github.com/pytorch/pytorch/pull/201751), [#201754](https://github.com/pytorch/pytorch/pull/201754), [#205038](https://github.com/pytorch/pytorch/pull/205038) and [#205477](https://github.com/pytorch/pytorch/pull/205477) by Nikita Shulga, Thinking Machines Lab)

### C++ FakeTensor

페이크 텐서(fake tensor)는 컴파일 중에 shape, dtype, 디바이스 정보를 전파하는 데 쓰입니다. PyTorch 2.16은 FakeTensor 성능을 PyTorch 연산당 평균 22배 개선해, torch.compile 시간을 최대 30% 줄입니다. 이 기능은 `torch._dynamo.config.use_cpp_fake_tensor = True`로(또는 환경 변수 `CPP_FAKETENSOR=1`을 설정해) 선택적으로 사용할 수 있으며, 모델 코드를 바꿀 필요가 없습니다. 예상치 못한 동작을 겪으면 이슈를 등록해 주세요([https://github.com/pytorch/pytorch/issues](https://github.com/pytorch/pytorch/issues)).
> Fake tensors are used to propagate shape dtype and device information during compilation. PyTorch 2.16 improves FakeTensor performance by an average of 22x per PyTorch op, reducing torch.compile time by up to 30%. This feature is available as opt-in through torch.\_dynamo.config.use\_cpp\_fake\_tensor = True (or by setting the environment variable CPP\_FAKETENSOR=1) and doesn’t require any changes to model code. Please file issues ([https://github.com/pytorch/pytorch/issues](https://github.com/pytorch/pytorch/issues)) if you run into any unexpected behavior.

(PR [#203092](https://github.com/pytorch/pytorch/pull/203092), [#203853](https://github.com/pytorch/pytorch/pull/203853), [#204979](https://github.com/pytorch/pytorch/pull/204979) 및 [#205160](https://github.com/pytorch/pytorch/pull/205160) 작성: Angel Li, Meta)
> (PRs [#203092](https://github.com/pytorch/pytorch/pull/203092), [#203853](https://github.com/pytorch/pytorch/pull/203853), [#204979](https://github.com/pytorch/pytorch/pull/204979) and [#205160](https://github.com/pytorch/pytorch/pull/205160) by Angel Li, Meta)

## 핵심 기능 / Core Features

### CUDA 13.5 휠 / CUDA 13.5 Wheels

PyTorch 2.16은 Linux x86\_64, Linux aarch64, Windows용 CUDA 13.5 휠을 추가하며, 기본값으로 유지되는 CUDA 13.2와 CUDA 13.4 휠도 함께 제공합니다. 남아 있던 CUDA 12.6과 13.0 나이틀리(nightly) 빌드는 없어졌습니다. 새 Cuspy 프로파일러를 쓰려면 CUDA 13.5 빌드가 필요합니다(프로파일링 및 디버깅 참고).
> PyTorch 2.16 adds CUDA 13.5 wheels for Linux x86\_64, Linux aarch64 and Windows, alongside CUDA 13.2, which stays the default, and CUDA 13.4. The remaining CUDA 12.6 and 13.0 nightly builds are gone. The new Cuspy profiler requires a CUDA 13.5 build (see Profiling and Debugging).

(PR [#204391](https://github.com/pytorch/pytorch/pull/204391) 및 [#203545](https://github.com/pytorch/pytorch/pull/203545) 작성: Ting Lu, NVIDIA; [#205032](https://github.com/pytorch/pytorch/pull/205032), [#204828](https://github.com/pytorch/pytorch/pull/204828), [#205742](https://github.com/pytorch/pytorch/pull/205742) 및 [#203260](https://github.com/pytorch/pytorch/pull/203260) 작성: Andrey Talman, Meta)
> (PRs [#204391](https://github.com/pytorch/pytorch/pull/204391) and [#203545](https://github.com/pytorch/pytorch/pull/203545) by Ting Lu, NVIDIA; [#205032](https://github.com/pytorch/pytorch/pull/205032), [#204828](https://github.com/pytorch/pytorch/pull/204828), [#205742](https://github.com/pytorch/pytorch/pull/205742) and [#203260](https://github.com/pytorch/pytorch/pull/203260) by Andrey Talman, Meta)

### ROCm 10.1 및 10.2 휠 / ROCm 10.1 and 10.2 Wheels

ROCm 휠이 ROCm 10.1과 10.2로 옮겨 가며, 2.15의 7.14 및 10.0 휠을 대체합니다.
> ROCm wheels move to ROCm 10.1 and 10.2, replacing the 7.14 and 10.0 wheels from 2.15.

(PR [#196753](https://github.com/pytorch/pytorch/pull/196753) 및 [#201967](https://github.com/pytorch/pytorch/pull/201967) 작성: Zhuojin Liu, AMD; [#200409](https://github.com/pytorch/pytorch/pull/200409) 작성: Ethan Wee, AMD)
> (PRs [#196753](https://github.com/pytorch/pytorch/pull/196753) and [#201967](https://github.com/pytorch/pytorch/pull/201967) by Zhuojin Liu, AMD; [#200409](https://github.com/pytorch/pytorch/pull/200409) by Ethan Wee, AMD)

### 더 많은 결정론적 커널 / More Deterministic Kernels

비트 단위까지 재현 가능한(bit-for-bit reproducible) 학습이 있어야 손실 급증(loss spike)을 디버깅하고, 회귀(regression)를 이분 탐색(bisect)으로 찾고, 어떤 변경이 실제로 도움이 됐는지 아니면 실행마다 생기는 노이즈(run-to-run noise)일 뿐인지 확인할 수 있습니다. 이제 `torch.use_deterministic_algorithms(True)`가 더 많은 연산자를 다루며, 이 연산자들은 오류나 경고를 내지 않고 결정론적으로 동작합니다:

- **CUDA:** 이중 선형(bilinear) 2D 보간(interpolation) 역전파에 결정론적 구현이 생겼습니다. 결정론적 모드에서 오류를 내던 CTC 손실 역전파는 이제 원자적(atomic) 연산이 없는 커널을 사용합니다. COO, CSR, CSC 피연산자를 사용하는 희소-밀집(sparse-dense) 행렬 곱도 이제 결정론적입니다.
- **MPS:** `scatter_reduce`, `index_reduce`, `grid_sample` 역전파, 최대 및 평균 풀링 역전파, interpolate 역전파에 결정론적 경로가 생겼습니다.
- **모든 모드:** CUDA와 ROCm에서 `median(dim)`과 `nanmedian(dim)`은 이제 중앙값이 반복될 때 일관된 인덱스를 반환합니다.

> Bit-for-bit reproducible training is what makes it possible to debug a loss spike, bisect a regression, or confirm that a change actually helped and isn’t just run-to-run noise. `torch.use_deterministic_algorithms(True)` now covers more operators instead of raising or warning:
> - **CUDA:** bilinear 2D interpolation backward gets a deterministic implementation. CTC loss backward, which raised in deterministic mode, now uses an atomic-free kernel. Sparse-dense matmuls with COO, CSR or CSC operands are now deterministic.
> - **MPS:** `scatter_reduce`, `index_reduce`, `grid_sample` backward, max and average pooling backward, and interpolate backward gain deterministic paths.
> - **All modes:** on CUDA and ROCm, `median(dim)` and `nanmedian(dim)` now return a consistent index when the median value repeats.

(PR [#197714](https://github.com/pytorch/pytorch/pull/197714) 및 [#201617](https://github.com/pytorch/pytorch/pull/201617) 작성: Shuo Ouyang, Baidu; [#202968](https://github.com/pytorch/pytorch/pull/202968) 작성: Chinmay Shrivastava, Reliance Jio Infocomm Limited; [#199947](https://github.com/pytorch/pytorch/pull/199947) 작성: Pablo Garay, AMD; [#197506](https://github.com/pytorch/pytorch/pull/197506) 작성: Kurt Mohler, Open Teams)
> (PRs [#197714](https://github.com/pytorch/pytorch/pull/197714) and [#201617](https://github.com/pytorch/pytorch/pull/201617) by Shuo Ouyang, Baidu; [#202968](https://github.com/pytorch/pytorch/pull/202968) by Chinmay Shrivastava, Reliance Jio Infocomm Limited; [#199947](https://github.com/pytorch/pytorch/pull/199947) by Pablo Garay, AMD; [#197506](https://github.com/pytorch/pytorch/pull/197506) by Kurt Mohler, Open Teams)

### AOTInductor, CUDA 그래프 트리, FlexAttention의 트리 외부 가속기 지원 / Out-of-Tree Accelerators in AOTInductor, CUDA Graph Trees and FlexAttention

트리 외부(out-of-tree, PrivateUse1) 가속기(NPU, Spyre, Cambricon 포함)가 컴파일러 스택 전반에서 지원됩니다:

- **AOTInductor:** 이 백엔드들이 AOTInductor 패키지를 불러올 수 있습니다. 모델 런타임은 백엔드가 즉시 실행(eager) 모드용으로 이미 등록한 연산을 재사용하며, 각 백엔드는 자기 디바이스에서 어떤 ATen 연산에 C 심(shim)이 있는지 선언할 수 있습니다.
- **CUDA 그래프 트리(CUDA Graph Trees):** 백엔드 인터페이스가 추가되어, 트리 외부 가속기가 제어 흐름은 재사용하고 그래프 및 할당자(allocator) 관련 연산만 제공하면 됩니다.
- **그 밖의 영역:** FlexAttention이 PrivateUse1 디바이스를 받아들이고, Dynamo가 트리 외부 백엔드의 `current_stream`을 인식하며, capturable 옵티마이저 감지도 이 백엔드들을 인식합니다.

> Out-of-tree (PrivateUse1) accelerators (including NPU, Spyre, Cambricon) gain support across the compiler stack:
> - **AOTInductor:** these backends can load AOTInductor packages. The model runtime reuses the ops the backend already registers for eager mode, and each backend can declare which ATen ops have C shims on its device.
> - **CUDA Graph Trees:** gains backend interfaces so an out-of-tree accelerator can reuse its control flow and supply only the graph- and allocator-specific operations.
> - **Elsewhere:** FlexAttention accepts PrivateUse1 devices, Dynamo picks up an out-of-tree backend’s `current_stream`, and capturable-optimizer detection recognizes these backends.

API 안정성: Unstable
> API Unstable

(PR [#204396](https://github.com/pytorch/pytorch/pull/204396), [#204397](https://github.com/pytorch/pytorch/pull/204397) 및 [#205501](https://github.com/pytorch/pytorch/pull/205501) 작성: Jiahao Chen, Huawei; [#194598](https://github.com/pytorch/pytorch/pull/194598) 작성: luochao-dev; [#192970](https://github.com/pytorch/pytorch/pull/192970) 작성: AAYESLY; [#201098](https://github.com/pytorch/pytorch/pull/201098) 작성: Driss Guessous, Meta; [#200484](https://github.com/pytorch/pytorch/pull/200484) 작성: JiaCheng Zhou, Huawei)
> (PRs [#204396](https://github.com/pytorch/pytorch/pull/204396), [#204397](https://github.com/pytorch/pytorch/pull/204397) and [#205501](https://github.com/pytorch/pytorch/pull/205501) by Jiahao Chen, Huawei; [#194598](https://github.com/pytorch/pytorch/pull/194598) by luochao-dev; [#192970](https://github.com/pytorch/pytorch/pull/192970) by AAYESLY; [#201098](https://github.com/pytorch/pytorch/pull/201098) by Driss Guessous, Meta; [#200484](https://github.com/pytorch/pytorch/pull/200484) by JiaCheng Zhou, Huawei)

### `torch.Event` 동기화와 프로세스 간 공유 개선 / Improved `torch.Event` Synchronization and Cross-Process Sharing

`torch.Event`가 더 유연한 동기화 및 프로세스 간 공유 기능을 갖춥니다:

- **동기화 동작:** `blocking` 인자로 호스트 측 동기화 동작을 제어할 수 있습니다. CUDA에서 지원합니다.
- **프로세스 간 공유:** `interprocess` 인자를 지원해, `torch.multiprocessing`을 통해 프로세스 간에 이벤트를 공유할 수 있습니다. CUDA와 Intel GPU(XPU) 모두에서 지원합니다.
- **확장 가능한 메모리 세그먼트(expandable memory segments)** 를 이제 XPU에서도 지원합니다

> `torch.Event` gains more flexible synchronization and cross-process sharing capabilities:
> - **Synchronization Behavior:** supports the `blocking` argument to control host-side synchronization behavior. Supported on CUDA.
> - **Interprocess Sharing:** supports the `interprocess` argument, allowing events to be shared across processes via `torch.multiprocessing`. Supported on both CUDA and Intel GPUs (XPU).
> - **Expandable memory segments** are now supported on the XPU

(PR [#189017](https://github.com/pytorch/pytorch/pull/189017), [#193165](https://github.com/pytorch/pytorch/pull/193165), [#193090](https://github.com/pytorch/pytorch/pull/193090), [#193178](https://github.com/pytorch/pytorch/pull/193178), [#201041](https://github.com/pytorch/pytorch/pull/201041) 및 [#201169](https://github.com/pytorch/pytorch/pull/201169) 작성: Guangye Yu, Intel)
> (PRs [#189017](https://github.com/pytorch/pytorch/pull/189017), [#193165](https://github.com/pytorch/pytorch/pull/193165), [#193090](https://github.com/pytorch/pytorch/pull/193090),   [#193178](https://github.com/pytorch/pytorch/pull/193178), [#201041](https://github.com/pytorch/pytorch/pull/201041), and  [#201169](https://github.com/pytorch/pytorch/pull/201169) by Guangye Yu, Intel)

## 컴파일 및 내보내기 / Compilation and Export

### 사전 컴파일: 한 번 캡처하고 컴파일 없이 서빙하기 / Precompile: Capture Once, Serve Without Compiling

`torch.compiler.precompile`은 함수를 미리(ahead of time) 캡처하고 새 프로세스에서 다시 불러옵니다. 2.15에서는 위치 인자 호출 하나에 대한 make\_fx 트레이스 한 번만 받을 수 있었습니다. 2.16에서는 `DynamoTracer`가 기본값이 되므로, 캡처 하나가 그래프 브레이크(graph break), shape에 따른 분기, 키워드 인자, 여러 번의 호출에 걸칠 수 있습니다. `capture()`는 torch.compile의 `mode=`와 `options=`를 받으며, 캡처 시점에 Triton 커널을 오토튜닝합니다.
> `torch.compiler.precompile` captures a function ahead of time and reloads it in a fresh process. In 2.15 it took only a single make\_fx trace of one positional call. In 2.16, `DynamoTracer` becomes the default, so a capture can span graph breaks, shape-dependent branches, keyword arguments and multiple calls. `capture()` accepts torch.compile’s `mode=` and `options=`, and it autotunes Triton kernels at capture time.

이제 캡처는 자신이 컴파일한 Triton 및 C++ 커널을 캐시에 고정(freeze)하고, `precompile.load()`가 이 커널을 설치하므로, 서빙 랭크는 아티팩트에 담긴 것만 실행합니다. `precompile.no_compilation()`은 서빙 시점에 그래프 컴파일과 Triton 컴파일을 거부해 이를 강제합니다. 아티팩트는 자신의 커스텀 연산을 등록하는 모듈도 import하므로, 새 서빙 프로세스가 `torch.ops` 네임스페이스가 없다는 이유로 실패하는 일이 더 이상 없습니다.
> A capture now freezes the Triton and C++ kernels it compiled into its cache, and `precompile.load()` installs them, so serving ranks run only what the artifact carries. `precompile.no_compilation()` enforces that by refusing graph and Triton compilation at serve time. Artifacts also import the modules that register their custom ops, so a fresh serving process no longer fails on a missing `torch.ops` namespace.

API 안정성: Unstable
> API Unstable

(PR [#198138](https://github.com/pytorch/pytorch/pull/198138), [#198217](https://github.com/pytorch/pytorch/pull/198217), [#198942](https://github.com/pytorch/pytorch/pull/198942), [#198953](https://github.com/pytorch/pytorch/pull/198953), [#198954](https://github.com/pytorch/pytorch/pull/198954), [#198955](https://github.com/pytorch/pytorch/pull/198955), [#199153](https://github.com/pytorch/pytorch/pull/199153), [#199154](https://github.com/pytorch/pytorch/pull/199154), [#201940](https://github.com/pytorch/pytorch/pull/201940), [#202255](https://github.com/pytorch/pytorch/pull/202255), [#202257](https://github.com/pytorch/pytorch/pull/202257) 및 [#201314](https://github.com/pytorch/pytorch/pull/201314) 작성: Bob Ren, Meta)
> (PRs [#198138](https://github.com/pytorch/pytorch/pull/198138), [#198217](https://github.com/pytorch/pytorch/pull/198217), [#198942](https://github.com/pytorch/pytorch/pull/198942), [#198953](https://github.com/pytorch/pytorch/pull/198953), [#198954](https://github.com/pytorch/pytorch/pull/198954), [#198955](https://github.com/pytorch/pytorch/pull/198955), [#199153](https://github.com/pytorch/pytorch/pull/199153), [#199154](https://github.com/pytorch/pytorch/pull/199154), [#201940](https://github.com/pytorch/pytorch/pull/201940), [#202255](https://github.com/pytorch/pytorch/pull/202255), [#202257](https://github.com/pytorch/pytorch/pull/202257) and [#201314](https://github.com/pytorch/pytorch/pull/201314) by Bob Ren, Meta)

### AOTInductor 모델을 위한 CUDA 그래프 / CUDA Graphs for AOTInductor Models

AOTInductor 런타임에는 모델을 CUDA 그래프로 실행하는 기본 제공 방법이 없었습니다. CUDA 그래프 실행은 CPU 오버헤드가 성능을 제한하는 AOTInductor 컴파일 모델에서 가장 중요합니다. 2.16에서는 `aot_inductor.cudagraphs` 옵션이 모델을 올바르게 캡처하고 재생할 수 있는지 컴파일 시점에 검사합니다. 그럴 수 없으면 이유와 소스 위치를 알려 주며 컴파일이 실패합니다. 모델 인스턴스마다 자체 CUDA 그래프 관리자를 가지며, `AOTIModelPackageLoader`와 `aoti_load_package`가 반환한 모델의 `run_with_lazy_cuda_graphs`가 이 관리자를 통해 추론을 실행합니다. C API에는 `AOTInductorModelContainerRunWithLazyCudaGraphs`가 추가됩니다. ROCm은 아직 지원하지 않습니다.
> AOTInductor’s runtime had no built-in way to run a model through CUDA graphs. This matters most for AOTInductor-compiled models where CPU overhead limits performance. In 2.16, the `aot_inductor.cudagraphs` option checks at compile time that the model can be captured and replayed correctly. If it cannot, compilation fails with the reason and source location. Each model instance gets its own CUDA graph manager, and `run_with_lazy_cuda_graphs` on `AOTIModelPackageLoader` and on the model returned by `aoti_load_package` runs inference through it. The C API adds `AOTInductorModelContainerRunWithLazyCudaGraphs`. ROCm is not supported yet.

API 안정성: Unstable
> API Unstable

(PR [#202227](https://github.com/pytorch/pytorch/pull/202227), [#202228](https://github.com/pytorch/pytorch/pull/202228), [#202229](https://github.com/pytorch/pytorch/pull/202229), [#202231](https://github.com/pytorch/pytorch/pull/202231), [#203116](https://github.com/pytorch/pytorch/pull/203116) 및 [#203389](https://github.com/pytorch/pytorch/pull/203389) 작성: Bin Bao, Meta)
> (PRs [#202227](https://github.com/pytorch/pytorch/pull/202227), [#202228](https://github.com/pytorch/pytorch/pull/202228), [#202229](https://github.com/pytorch/pytorch/pull/202229), [#202231](https://github.com/pytorch/pytorch/pull/202231), [#203116](https://github.com/pytorch/pytorch/pull/203116) and [#203389](https://github.com/pytorch/pytorch/pull/203389) by Bin Bao, Meta)

## 플랫폼 기능 및 업데이트 / Platform Features and Updates

### CUDA

#### Python으로 정의하는 메모리 할당자와 지역화된 메모리 / Python-Defined Memory Allocators and Localized Memory

`torch.cuda.MemPool.from_py_allocator(alloc_fn, free_fn, ...)`를 사용하면 메모리 풀의 세그먼트 할당자를 Python 호출 가능 객체(callable)로 작성할 수 있으며, 이 객체는 할당할 디바이스와 스트림을 인자로 받습니다. 캐싱 할당자(caching allocator)는 여전히 이 객체들이 반환한 세그먼트를 분할하고 캐싱합니다. UVM 메모리 풀은 이제 이 메커니즘 위에서 동작합니다.
> `torch.cuda.MemPool.from_py_allocator(alloc_fn, free_fn, ...)` lets you write a memory pool’s segment allocator as Python callables, which receive the allocation device and stream. The caching allocator still splits and caches the segments they return. The UVM memory pool now runs on this mechanism.

2.15에서 추가된 지역성 도메인(locality domain)을 바탕으로, `torch.cuda.LocalizedAllocator`는 GPU 지역성 도메인에 국한된 메모리를 할당합니다. `torch.cuda.execute_on_streams`는 일반 스트림, 그린 컨텍스트(green context) 스트림, 또는 둘을 섞은 스트림에 걸쳐 fork/join 방식으로 작업을 실행합니다. `torch.cuda.MemPool`은 `cudaMallocAsync` 백엔드에서도 동작하지만, 생명주기(lifecycle)에 한해서입니다. 할당은 여전히 CUDA의 기본 비동기 풀에서 이루어지며, 경고 메시지가 이를 알려 줍니다.
> Building on the locality domains added in 2.15, `torch.cuda.LocalizedAllocator` allocates memory local to a GPU locality domain, and `torch.cuda.execute_on_streams` runs work fork/join across ordinary streams, green-context streams or a mix. `torch.cuda.MemPool` also works under the `cudaMallocAsync` backend, but only its lifecycle. Allocations still come from CUDA’s default async pool, and a warning says so.

API 안정성: Unstable
> API Unstable

(PR [#199638](https://github.com/pytorch/pytorch/pull/199638), [#200427](https://github.com/pytorch/pytorch/pull/200427), [#199639](https://github.com/pytorch/pytorch/pull/199639) 및 [#205928](https://github.com/pytorch/pytorch/pull/205928) 작성: Kapil Sharma, Meta; [#199127](https://github.com/pytorch/pytorch/pull/199127), [#199128](https://github.com/pytorch/pytorch/pull/199128) 및 [#199129](https://github.com/pytorch/pytorch/pull/199129) 작성: Matthias Jouanneaux; [#192464](https://github.com/pytorch/pytorch/pull/192464) 작성: Frank Lin, NVIDIA)
> (PRs [#199638](https://github.com/pytorch/pytorch/pull/199638), [#200427](https://github.com/pytorch/pytorch/pull/200427), [#199639](https://github.com/pytorch/pytorch/pull/199639) and [#205928](https://github.com/pytorch/pytorch/pull/205928) by Kapil Sharma, Meta; [#199127](https://github.com/pytorch/pytorch/pull/199127), [#199128](https://github.com/pytorch/pytorch/pull/199128) and [#199129](https://github.com/pytorch/pytorch/pull/199129) by Matthias Jouanneaux; [#192464](https://github.com/pytorch/pytorch/pull/192464) by Frank Lin, NVIDIA)

#### MXFP8 양자화와 FP8 그룹 GEMM / MXFP8 Quantization and FP8 Grouped GEMM

`torch.nn.functional.quantize_tensor`와 `quantize_tensor_dual`은 블록 단위(blockwise) 양자화를 위한 새로운 공개 프런트엔드입니다. `quantize_tensor`는 2D 축 하나를 따라 양자화합니다. `quantize_tensor_dual`은 축 하나와 그 전치(transpose) 양쪽을 따라 양자화합니다. 처음에는 CuTeDSL 커널을 바탕으로 한 MXFP8 레시피부터 지원합니다.
> `torch.nn.functional.quantize_tensor` and `quantize_tensor_dual` are a new public frontend for blockwise quantization. `quantize_tensor` quantizes along one 2D axis. `quantize_tensor_dual` quantizes along both an axis and its transpose. They start with MXFP8 recipes backed by CuTeDSL kernels.

`scaled_grouped_mm`에 cuBLASLt 백엔드가 추가됩니다. 이 백엔드는 기존 백엔드가 지원하지 않던 텐서 단위(tensorwise) 및 그룹 단위(groupwise) FP8 스케일링과, Hopper와 Blackwell을 위한 블록 스케일링 모드를 다룹니다.
> `scaled_grouped_mm` gains a cuBLASLt backend. It covers tensorwise and groupwise FP8 scaling, which the existing backend did not support, and block scaling modes for Hopper and Blackwell.

API 안정성: Unstable
> API Unstable

(PR [#198879](https://github.com/pytorch/pytorch/pull/198879), [#198947](https://github.com/pytorch/pytorch/pull/198947), [#199022](https://github.com/pytorch/pytorch/pull/199022), [#201561](https://github.com/pytorch/pytorch/pull/201561) 및 [#201778](https://github.com/pytorch/pytorch/pull/201778) 작성: Vasiliy Kuznetsov, Meta; [#199525](https://github.com/pytorch/pytorch/pull/199525), [#199527](https://github.com/pytorch/pytorch/pull/199527) 및 [#199528](https://github.com/pytorch/pytorch/pull/199528) 작성: Grayson Derossi, NVIDIA)
> (PRs [#198879](https://github.com/pytorch/pytorch/pull/198879), [#198947](https://github.com/pytorch/pytorch/pull/198947), [#199022](https://github.com/pytorch/pytorch/pull/199022), [#201561](https://github.com/pytorch/pytorch/pull/201561) and [#201778](https://github.com/pytorch/pytorch/pull/201778) by Vasiliy Kuznetsov, Meta; [#199525](https://github.com/pytorch/pytorch/pull/199525), [#199527](https://github.com/pytorch/pytorch/pull/199527) and [#199528](https://github.com/pytorch/pytorch/pull/199528) by Grayson Derossi, NVIDIA)

### ROCm

#### FlyDSL 커널, 대칭 메모리, 비동기 TP / FlyDSL Kernels, Symmetric Memory and Async TP

gfx950에서 Inductor는 FlyDSL FlexAttention 커널(순전파와 역전파)을 선택할 수 있습니다. 또 MXFP8 `F.scaled_grouped_mm`과 그 가중치 변화도를 FlyDSL로 낮추며(lower), MI355X의 MoE shape에서 BF16 hipBLASLt 그룹 GEMM 대비 최대 약 3배 빠릅니다. FlyDSL TopK는 fp16, bf16, 정수 타입, `largest=False`로 확장됩니다(ATen 대비 기하 평균 2.44배). FlexAttention 설정은 AMD의 Origami 모델이 고르며, 그 프로그램은 gfx942와 gfx950에서 여러 XCC에 분산됩니다(MI350X에서 1.11~1.23배).
> On gfx950, Inductor can choose FlyDSL FlexAttention kernels (forward and backward) and lowers MXFP8 F.scaled\_grouped\_mm and its weight gradient to FlyDSL, up to about 3x over BF16 hipBLASLt grouped GEMM on MI355X for MoE shapes. FlyDSL TopK extends to fp16, bf16, integer types and largest=False (2.44x geometric mean over ATen). FlexAttention configs are chosen by AMD’s Origami model, and its programs are spread across XCCs on gfx942 and gfx950 (1.11-1.23x on MI350X).

NCCLSymmetricMemory는 이제 RCCL을 통해 ROCm에서 동작하며, UALink를 통한 패브릭 핸들(fabric-handle) 교환도 포함하고, MI450에서 검증되었습니다. `fused_all_gather_matmul`의 네이티브 비동기 TP(텐서 병렬) 경로는 Composable Kernel의 persistent GEMM을 사용해 MI300X와 MI355X에서 실행됩니다. FlyDSL과 Triton 커널은 alltoall, broadcast, 리덕션을 포함한 rocSHMEM 디바이스 연산을 호출할 수 있습니다.
> NCCLSymmetricMemory now works on ROCm through RCCL, including fabric-handle exchange over UALink, validated on MI450. The native async TP path of fused\_all\_gather\_matmul runs on MI300X and MI355X using a Composable Kernel persistent GEMM. FlyDSL and Triton kernels can call rocSHMEM device operations, including alltoall, broadcast and reductions.

API 안정성: Unstable
> API Unstable

(PR [#194309](https://github.com/pytorch/pytorch/pull/194309) 작성: jiacao-amd; [#193854](https://github.com/pytorch/pytorch/pull/193854) 작성: lizamd; [#198845](https://github.com/pytorch/pytorch/pull/198845) 및 [#196883](https://github.com/pytorch/pytorch/pull/196883) 작성: Shekhar, AMD; [#204288](https://github.com/pytorch/pytorch/pull/204288) 및 [#205550](https://github.com/pytorch/pytorch/pull/205550) 작성: Arash Pakbin, AMD; [#200346](https://github.com/pytorch/pytorch/pull/200346) 작성: Dmitry Nikolaev, AMD; [#196714](https://github.com/pytorch/pytorch/pull/196714) 작성: Nithin Meganathan, AMD; [#203865](https://github.com/pytorch/pytorch/pull/203865) 작성: Umesh Chand, AMD; [#204453](https://github.com/pytorch/pytorch/pull/204453) 작성: jayfurmanek; [#192524](https://github.com/pytorch/pytorch/pull/192524) 작성: abhilashKaturu; [#202830](https://github.com/pytorch/pytorch/pull/202830), [#204073](https://github.com/pytorch/pytorch/pull/204073) 및 [#177961](https://github.com/pytorch/pytorch/pull/177961) 작성: Chinmay Kuchinad, AMD; [#202454](https://github.com/pytorch/pytorch/pull/202454) 및 [#200202](https://github.com/pytorch/pytorch/pull/200202) 작성: Zhuojin Liu, AMD)
> (PRs [#194309](https://github.com/pytorch/pytorch/pull/194309) by jiacao-amd; [#193854](https://github.com/pytorch/pytorch/pull/193854) by lizamd; [#198845](https://github.com/pytorch/pytorch/pull/198845) and [#196883](https://github.com/pytorch/pytorch/pull/196883) by Shekhar, AMD; [#204288](https://github.com/pytorch/pytorch/pull/204288) and [#205550](https://github.com/pytorch/pytorch/pull/205550) by Arash Pakbin, AMD; [#200346](https://github.com/pytorch/pytorch/pull/200346) by Dmitry Nikolaev, AMD; [#196714](https://github.com/pytorch/pytorch/pull/196714) by Nithin Meganathan, AMD; [#203865](https://github.com/pytorch/pytorch/pull/203865) by Umesh Chand, AMD; [#204453](https://github.com/pytorch/pytorch/pull/204453) by jayfurmanek; [#192524](https://github.com/pytorch/pytorch/pull/192524) by abhilashKaturu; [#202830](https://github.com/pytorch/pytorch/pull/202830), [#204073](https://github.com/pytorch/pytorch/pull/204073) and [#177961](https://github.com/pytorch/pytorch/pull/177961) by Chinmay Kuchinad, AMD; [#202454](https://github.com/pytorch/pytorch/pull/202454) and [#200202](https://github.com/pytorch/pytorch/pull/200202) by Zhuojin Liu, AMD)

### MPS (Apple Silicon)

#### 블록 스케일 FP8 및 FP4 행렬 곱, linalg.eig, 64비트 인덱싱 / Block-Scaled FP8 and FP4 Matmuls, linalg.eig and 64-Bit Indexing

PyTorch 2.15는 MPS에 `float8_e4m3fn`과 텐서 단위 또는 행 단위 `_scaled_mm`을 가져왔습니다. 2.16에서는 `_scaled_mm_v2`가 MXFP8과 NVFP4도 받아들이므로, 해당 형식의 체크포인트를 Apple Silicon에서 실행할 수 있습니다. 디코드 커널은 단일 행 shape에서 가중치를 300~360 GB/s로 읽으며, 큰 계층에서는 저장 크기 비율에 가까운 폭으로 bf16보다 빠릅니다. macOS 27에서는 FP8 행렬 곱이 각 요소를 half로 디코딩하는 대신 Metal 4.1의 네이티브 FP8 행렬 곱을 사용합니다. 기존 디코딩 경로는 M5 Pro에서 성능을 약 3.6 TFLOPS로 묶어 두었습니다.
> PyTorch 2.15 brought `float8_e4m3fn` and tensorwise or rowwise `_scaled_mm` to MPS. In 2.16, `_scaled_mm_v2` also accepts MXFP8 and NVFP4, so those checkpoints run on Apple Silicon. A decode kernel reads weights at 300-360 GB/s for single-row shapes, which beats bf16 on large layers by close to the storage ratio. On macOS 27, FP8 matmuls use Metal 4.1’s native FP8 matrix multiply instead of decoding each element to half, a path that had capped them at about 3.6 TFLOPS on M5 Pro.

MPS에는 `linalg.eig`와 `linalg.eigvals`도 추가되고, `torch.mps.Stream`에는 `query()`와 `device` 인자가 추가됩니다. 리덕션과 `linalg.cross`는 이제 64비트 인덱싱이 필요한 텐서를 지원합니다. 2.15부터 `norm`, `std`, `var` 같은 Metal 리덕션은 요소가 2^32개를 넘으면 오류를 내 왔습니다.
> MPS also gains `linalg.eig` and `linalg.eigvals`, and `torch.mps.Stream` gains `query()` and a `device` argument. Reductions and `linalg.cross` now support tensors that need 64-bit indexing. Since 2.15, Metal reductions such as `norm`, `std` and `var` had raised above 2^32 elements.

API 안정성: Unstable
> API Unstable

(PR [#205758](https://github.com/pytorch/pytorch/pull/205758), [#205759](https://github.com/pytorch/pytorch/pull/205759), [#202545](https://github.com/pytorch/pytorch/pull/202545), [#205690](https://github.com/pytorch/pytorch/pull/205690), [#203591](https://github.com/pytorch/pytorch/pull/203591) 및 [#203938](https://github.com/pytorch/pytorch/pull/203938) 작성: Nikita Shulga, Thinking Machines Lab; [#201244](https://github.com/pytorch/pytorch/pull/201244), [#204528](https://github.com/pytorch/pytorch/pull/204528) 및 [#203622](https://github.com/pytorch/pytorch/pull/203622) 작성: Kurt Mohler, Open Teams)
> (PRs [#205758](https://github.com/pytorch/pytorch/pull/205758), [#205759](https://github.com/pytorch/pytorch/pull/205759), [#202545](https://github.com/pytorch/pytorch/pull/202545), [#205690](https://github.com/pytorch/pytorch/pull/205690), [#203591](https://github.com/pytorch/pytorch/pull/203591) and [#203938](https://github.com/pytorch/pytorch/pull/203938) by Nikita Shulga, Thinking Machines Lab; [#201244](https://github.com/pytorch/pytorch/pull/201244), [#204528](https://github.com/pytorch/pytorch/pull/204528) and [#203622](https://github.com/pytorch/pytorch/pull/203622) by Kurt Mohler, Open Teams)

### XPU (Intel GPU) / XPU (Intel GPUs)

#### Intel GPU의 어텐션, MoE, 낮은 정밀도 지원 확대 / Expanded Attention, MoE, and Low-Precision Support on Intel GPUs

이번 릴리즈는 Intel GPU에서 트랜스포머, MoE, 양자화된 AI 워크로드에 대한 PyTorch 지원을 넓힙니다. 기존 SDPA(Scaled Dot-Product Attention) 지원을 바탕으로 oneDNN 기반의 순전파 및 역전파 구현을 추가해, 더 많은 Intel GPU로 지원을 확장합니다. 또한 MoE 워크로드를 위한 `grouped_mm`과 `scaled_grouped_mm`을 FP8, MXFP8, MXFP4, NVFP4 지원과 함께 도입합니다. 이에 더해 FP8 블록 단위 스케일링, INT4 가중치 전용(weight-only) 행렬 곱 같은 새로운 낮은 정밀도 기능으로 더 많은 양자화 모델 구성을 사용할 수 있습니다.
> This release expands PyTorch support for transformer, MoE, and quantized AI workloads on Intel GPUs. Building on existing Scaled Dot-Product Attention (SDPA) support, it adds oneDNN-based forward and backward implementations, extending support to more Intel GPUs. It also introduces `grouped_mm` and `scaled_grouped_mm` for MoE workloads, with support for FP8, MXFP8, MXFP4, and NVFP4. Additionally, new low-precision capabilities, including FP8 blockwise scaling and INT4 weight-only matrix multiplication, enable more quantized model configurations.

(PR [#162454](https://github.com/pytorch/pytorch/pull/162454), [#181559](https://github.com/pytorch/pytorch/pull/181559), [#195427](https://github.com/pytorch/pytorch/pull/195427), [#195428](https://github.com/pytorch/pytorch/pull/195428), [#195565](https://github.com/pytorch/pytorch/pull/195565) 및 [#194692](https://github.com/pytorch/pytorch/pull/194692) 작성: Fengqing Lu 및 Wang Xiao, Intel)
> (PRs [#162454](https://github.com/pytorch/pytorch/pull/162454), [#181559](https://github.com/pytorch/pytorch/pull/181559), [#195427](https://github.com/pytorch/pytorch/pull/195427), [#195428](https://github.com/pytorch/pytorch/pull/195428), [#195565](https://github.com/pytorch/pytorch/pull/195565), and [#194692](https://github.com/pytorch/pytorch/pull/194692) by Fengqing Lu and Wang Xiao, Intel)

#### XPU의 커널 실행 오버헤드 감소 / Reduced Kernel Launch Overhead for XPU

이번 릴리즈는 Intel GPU를 위해 TorchInductor에 더 빠른 정적 커널 실행(static kernel launch) 경로를 도입합니다. 이 경로는 커널 실행이 잦은 워크로드에 도움이 되며, 모델 코드를 바꾸지 않고도 `torch.compile` 성능을 높입니다.
> This release introduces a faster static kernel launch path in TorchInductor for Intel GPUs, which benefits workloads with frequent kernel launches and improves `torch.compile` performance without requiring changes to model code.

예를 들어 Intel® Arc™ Pro B70 Graphics에서 실행하는 호스트 병목(host-bound) 워크로드(DenseNet-121, FP32, 배치 크기 16, 입력 해상도 128×128)에서, 이 최적화로 즉시 실행(eager) 모드 대비 torch.compile 속도 향상이 1.06배에서 1.21배로 커집니다.
> For example, on a host-bound workload (DenseNet-121, FP32, batch size 16, input resolution 128×128) running on Intel® Arc™ Pro B70 Graphics, the torch.compile speedup over eager mode increases from 1.06x to 1.21x with this optimization.

(PR [#200916](https://github.com/pytorch/pytorch/pull/200916) 및 [#201004](https://github.com/pytorch/pytorch/pull/201004) 작성: Xinan Lin, Intel)
> (PRs [#200916](https://github.com/pytorch/pytorch/pull/200916) and [#201004](https://github.com/pytorch/pytorch/pull/201004) by Xinan Lin, Intel)

#### 다중 GPU 및 분산 워크로드를 위한 XPU 프로파일링 개선 / Improved XPU Profiling for Multi-GPU and Distributed Workloads

이번 릴리즈는 Intel GPU에 대한 PyTorch Profiler 지원을 강화해, 다중 GPU 및 분산 워크로드를 더 잘 들여다볼 수 있게 합니다. 이제 개발자는 출발지와 목적지 디바이스 정보와 함께 GPU 간 메모리 전송을 추적할 수 있습니다. GPU 동기화를 기다리는 호스트 측 대기를 식별하고, oneCCL 집합 통신 연산도 분석할 수 있습니다. 드라이버 수준 트레이싱도 커널 실행과 메모리 연산에 집중하도록 다듬었습니다.
> This release enhances PyTorch Profiler support for Intel GPUs, providing better visibility into multi-GPU and distributed workloads. Developers can now track GPU-to-GPU memory transfers with source and destination device information, identify host-side waits for GPU synchronization, and analyze oneCCL collective operations. Driver-level tracing is also refined to focus on kernel launches and memory operations.

(PR [#198861](https://github.com/pytorch/pytorch/pull/198861) 작성: Adrian Ostrowski; [#200960](https://github.com/pytorch/pytorch/pull/200960) 및 [#204080](https://github.com/pytorch/pytorch/pull/204080) 작성: Tomasz Socha; [#206796](https://github.com/pytorch/pytorch/pull/206796) 및 [#202396](https://github.com/pytorch/pytorch/pull/202396) 작성: Chuanqi Wang, Intel)
> (PRs [#198861](https://github.com/pytorch/pytorch/pull/198861) by Adrian Ostrowski; [#200960](https://github.com/pytorch/pytorch/pull/200960) and [#204080](https://github.com/pytorch/pytorch/pull/204080) by Tomasz Socha; [#206796](https://github.com/pytorch/pytorch/pull/206796) and [#202396](https://github.com/pytorch/pytorch/pull/202396) by Chuanqi Wang, Intel)

### Arm

#### AArch64의 기본 oneDNN과 더 빠른 NEON 커널 / oneDNN by Default on AArch64, and Faster NEON Kernels

이제 모든 AArch64 CPU에서 oneDNN을 기본으로 빌드합니다. macOS 휠에도 oneDNN이 포함되며 BLAS로 Accelerate를 사용하는데, 이는 CI가 테스트하는 구성과 같습니다. AArch64에서 `torch._int_mm`은 oneDNN의 JIT int8 행렬 곱을 사용합니다. 이중 선형(bilinear), 이중 삼차(bicubic), Lanczos 모드를 위한 NEON uint8 `F.interpolate` 커널은 Neoverse-V2에서 비트 단위로 동일한 출력을 내면서 1.5~2.7배 빠르게 실행됩니다. CPU 벡터 라이브러리에도 SVE와 NEON 경로가 추가됩니다.
> oneDNN now builds by default on every AArch64 CPU. macOS wheels ship with it, using Accelerate as the BLAS, which matches the configuration CI tests. On AArch64, `torch._int_mm` uses oneDNN’s JIT int8 matmul. NEON uint8 `F.interpolate` kernels for bilinear, bicubic and Lanczos modes run 1.5-2.7x faster on Neoverse-V2 with bit-identical output. The CPU vector library also gains SVE and NEON paths.

(PR [#203582](https://github.com/pytorch/pytorch/pull/203582) 및 [#204481](https://github.com/pytorch/pytorch/pull/204481) 작성: Nikita Shulga, Thinking Machines Lab; [#205668](https://github.com/pytorch/pytorch/pull/205668) 작성: NicolasHug; [#200389](https://github.com/pytorch/pytorch/pull/200389) 작성: Akash Agrawal, Fujitsu; [#200724](https://github.com/pytorch/pytorch/pull/200724), [#202420](https://github.com/pytorch/pytorch/pull/202420) 및 [#202620](https://github.com/pytorch/pytorch/pull/202620) 작성: Nicoshev)
> (PRs [#203582](https://github.com/pytorch/pytorch/pull/203582) and [#204481](https://github.com/pytorch/pytorch/pull/204481) by Nikita Shulga, Thinking Machines Lab; [#205668](https://github.com/pytorch/pytorch/pull/205668) by NicolasHug; [#200389](https://github.com/pytorch/pytorch/pull/200389) by Akash Agrawal, Fujitsu; [#200724](https://github.com/pytorch/pytorch/pull/200724), [#202420](https://github.com/pytorch/pytorch/pull/202420) and [#202620](https://github.com/pytorch/pytorch/pull/202620) by Nicoshev)

### C++ ABI

#### LibTorch 안정 ABI의 Python 상호 운용성 확장 / Expanded LibTorch Stable ABI Python interoperability

이제 확장(extension)은 더 많은 안정(stable) C++ 값을 PyTorch 디스패처를 거치지 않고 Python 객체로 직접 변환할 수 있습니다. 여기에는 레이아웃, 메모리 형식, 불리언, 정수, 부동소수점, 문자열, 생성기(generator), 그리고 지원되는 타입의 리스트와 옵셔널(optional)이 포함됩니다. 이 기능은 기존의 텐서, dtype, 디바이스 지원을 바탕으로 합니다.
> Extensions can now convert more stable C++ values directly to Python objects without going through the PyTorch dispatcher, including layouts, memory formats, booleans, integers, floats, strings, generators, and lists and optionals of supported types. This builds on existing support for tensors, dtypes, and devices.

(PR #205956, #205955, #205958, #205952, #205953, #205954, #205957 작성: Jane Xu, Meta)
> (PRs #205956, #205955, #205958, #205952, #205953, #205954, #205957 by Jane Xu, Meta)

## 프로파일링 및 디버깅 / Profiling and Debugging

### CUDA 그래프 트레이스의 집합 통신 메타데이터와 Cuspy 업데이트 / Collective Metadata in CUDA Graph Traces, and Cuspy Updates

CUDA 그래프에 캡처된 NCCL 커널은 트레이스에 나타나도 어떤 집합 통신을 실행했는지 알려 주지 않았습니다. 2.16에서는 이 커널들이 집합 통신 메타데이터(집합 통신 이름, 그룹 크기, 메시지 크기, dtype)를 CUDA 그래프 트레이스와 Cuspy 트레이스에 담습니다. 그래서 랭크 간 통신 도구가 이 커널들을 분류할 수 있습니다.
> NCCL kernels captured in a CUDA graph showed up in traces without saying which collective they ran. In 2.16 they carry collective metadata, including the collective name, group size, message sizes and dtype, into CUDA graph and Cuspy traces, so cross-rank communication tools can categorize them.

2.15에서 도입된 Cuspy는 `.pftrace` 내보내기에도 Chrome 내보내기와 같은 타이밍 및 트레이스 메타데이터를 담습니다. 여기에는 프로그래밍 방식 종속 실행(programmatic dependent launch)과 그래프 재생에서 생기는 중첩(overlap)도 포함되는데, 이전에는 이 부분이 잘려 나갔습니다. 이제 Cuspy를 쓰려면 CUDA 13.5 빌드와 libcupti 13.5가 필요합니다. 이와 별개로, Chrome 트레이스 내보내기는 `.zst` 접미사를 사용해 zstd로 압축할 수 있으며, 이때는 `zstandard` 패키지가 필요합니다.
> Cuspy, introduced in 2.15, keeps the same timing and trace metadata in its `.pftrace` export as in its Chrome export. That includes overlap from programmatic dependent launch and graph replay, which was previously clipped. Cuspy now requires a CUDA 13.5 build and libcupti 13.5. Separately, Chrome trace exports can be compressed with zstd by using a `.zst` suffix, which requires the `zstandard` package.

API 안정성: Unstable
> API Unstable

(PR [#199221](https://github.com/pytorch/pytorch/pull/199221) 작성: Pian Pawakapan; [#202249](https://github.com/pytorch/pytorch/pull/202249) 및 [#203609](https://github.com/pytorch/pytorch/pull/203609) 작성: dolpm; [#205783](https://github.com/pytorch/pytorch/pull/205783) 작성: Natalia Gimelshein, Meta; [#200614](https://github.com/pytorch/pytorch/pull/200614) 작성: Prasad Ovhal, Red Hat; [#202449](https://github.com/pytorch/pytorch/pull/202449) 작성: Elisa Tai)
> (PRs [#199221](https://github.com/pytorch/pytorch/pull/199221) by Pian Pawakapan; [#202249](https://github.com/pytorch/pytorch/pull/202249) and [#203609](https://github.com/pytorch/pytorch/pull/203609) by dolpm; [#205783](https://github.com/pytorch/pytorch/pull/205783) by Natalia Gimelshein, Meta; [#200614](https://github.com/pytorch/pytorch/pull/200614) by Prasad Ovhal, Red Hat; [#202449](https://github.com/pytorch/pytorch/pull/202449) by Elisa Tai)

## 지원 중단 및 하위 호환성 변경 사항 / Deprecations and Backwards-Incompatible Changes

- **레거시 NCCL 백엔드가 오픈 소스 빌드에서 제거되었습니다.** `nccl-legacy` 백엔드가 없어졌고, `TORCH_DIST_USE_NCCL2=0`은 아무 효과가 없으며, `dist.ProcessGroupNCCL`은 새로 작성한 백엔드입니다. C++ 확장은 `c10d/nccl2/ProcessGroupNCCL.hpp`를 include해야 합니다. `_group_start`, `_group_end`, `comm_split_count`, `uid`, `_set_enable_nan_check` 같은 레거시 전용 메서드는 사용할 수 없습니다. `ProcessGroupNCCL(store, rank, size, timeout=...)` 생성자는 제거되었으니, 대신 `Options._timeout`을 사용하세요. [#205374](https://github.com/pytorch/pytorch/pull/205374)를 참고하세요.
- **`torch.distributed.nn.functional`은 지원 중단(deprecated)되었습니다.** 대신 `torch.distributed.functional_collectives`를 사용하세요. [#200480](https://github.com/pytorch/pytorch/pull/200480)을 참고하세요.
- **ROCm 7.14 및 10.0 휠은 더 이상 빌드하지 않습니다.** ROCm 10.1 또는 10.2 휠을 사용하세요. [#196753](https://github.com/pytorch/pytorch/pull/196753)과 [#201967](https://github.com/pytorch/pytorch/pull/201967)을 참고하세요.
- **NNPACK이 제거되었습니다.** 고정된(pinned) 커밋은 2020년 것이었고, FFT 합성곱은 NaN 하나를 출력 타일 전체로 퍼뜨렸으며, Apple Silicon에서는 기본 경로보다 약 14배 느렸습니다. [#203326](https://github.com/pytorch/pytorch/pull/203326)을 참고하세요.
- **Storage의 repr()과 str()은 메타데이터만 출력하며,** 큰 스토리지에서 디바이스 동기화가 일어나지 않도록 데이터는 출력하지 않습니다. [#204532](https://github.com/pytorch/pytorch/pull/204532)를 참고하세요.
- **Magma는 cuSOLVER/cuBLAS와 커스텀 커널로 완전히 대체되었습니다.** [#195439](https://github.com/pytorch/pytorch/pull/195439), [#201844](https://github.com/pytorch/pytorch/pull/201844), [#201048](https://github.com/pytorch/pytorch/pull/201048), [#193404](https://github.com/pytorch/pytorch/pull/193404), [#204630](https://github.com/pytorch/pytorch/pull/204630)을 참고하세요. Magma는 아직 빌드에 포함되어 있지만 지원 중단되었으며, PyTorch 2.17에서 제거될 예정입니다.
- **프로파일러 세션이 GPU 트레이싱 여부를 각자 결정합니다.** 프로세스의 첫 세션이 더 이상 이후 세션의 디바이스 트레이싱 여부를 고정하지 않습니다. 지원 중단되었던 `adjust_profiler_step` 옵션은 제거되었고, `export_chrome_trace`는 이제 출력 파일을 열 수 없으면 오류를 냅니다. [#202625](https://github.com/pytorch/pytorch/pull/202625), [#202132](https://github.com/pytorch/pytorch/pull/202132), [#203080](https://github.com/pytorch/pytorch/pull/203080)을 참고하세요.

> - **The legacy NCCL backend is removed from open-source builds.** The `nccl-legacy` backend is gone, `TORCH_DIST_USE_NCCL2=0` has no effect, and `dist.ProcessGroupNCCL` is the rewritten backend. C++ extensions must include `c10d/nccl2/ProcessGroupNCCL.hpp`. Legacy-only methods such as `_group_start`, `_group_end`, `comm_split_count`, `uid` and `_set_enable_nan_check` are unavailable. The `ProcessGroupNCCL(store, rank, size, timeout=...)` constructor is removed; use `Options._timeout` instead. See [#205374](https://github.com/pytorch/pytorch/pull/205374).
> - **`torch.distributed.nn.functional` is deprecated.** Use `torch.distributed.functional_collectives` instead. See [#200480](https://github.com/pytorch/pytorch/pull/200480).
> - **ROCm 7.14 and 10.0 wheels are no longer built.** Use the ROCm 10.1 or 10.2 wheels. See [#196753](https://github.com/pytorch/pytorch/pull/196753) and [#201967](https://github.com/pytorch/pytorch/pull/201967).
> - **NNPACK is removed.** Its pinned commit dates from 2020, its FFT convolutions spread a single NaN across an output tile, and it was about 14x slower than the default path on Apple Silicon. See [#203326](https://github.com/pytorch/pytorch/pull/203326).
> - **Storage** **repr()** **and** **str()** **print only metadata,** never the data, to avoid device syncs on large storages. See [#204532](https://github.com/pytorch/pytorch/pull/204532).
> - **Magma is fully displaced** by cuSOLVER/cuBLAS and custom kernels. See  [#195439](https://github.com/pytorch/pytorch/pull/195439), [#201844](https://github.com/pytorch/pytorch/pull/201844), [#201048](https://github.com/pytorch/pytorch/pull/201048), [#193404](https://github.com/pytorch/pytorch/pull/193404) and [#204630](https://github.com/pytorch/pytorch/pull/204630). Magma is still included in the build but is deprecated and will be removed in PyTorch 2.17.
> - **Profiler sessions decide GPU tracing independently.** The first session in a process no longer fixes whether later sessions trace devices. The deprecated `adjust_profiler_step` option is removed, and `export_chrome_trace` now raises when it cannot open its output file. See [#202625](https://github.com/pytorch/pytorch/pull/202625), [#202132](https://github.com/pytorch/pytorch/pull/202132) and [#203080](https://github.com/pytorch/pytorch/pull/203080).

지원 중단 및 하위 호환성 변경 사항의 전체 목록은 [릴리즈 노트](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)를 참고하세요.
> See the [release notes](https://github.com/pytorch/pytorch/releases/tag/v2.16.0) for the full list of deprecations and BC breaking changes.
