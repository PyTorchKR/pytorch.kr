---
layout: blog_detail
title: "Meta와 NVIDIA, TorchTitan으로 Vera Rubin NVL72에서 Muse Spark Open 사전 학습 워크로드를 4배 가속하다"
author: "Meta contributors: Animesh Jain, Chien-Chin Huang, Davide Italiano, Sanket Purandare, Tianyu Liu; NVIDIA contributors: Christian Sarofeen, Elfie Guo, Priya Sethuraman, Shruti Koparkar, Syed Ahmed"
authors:
  - Animesh Jain
  - Chien-Chin Huang
  - Davide Italiano
  - Sanket Purandare
  - Tianyu Liu
  - Christian Sarofeen
  - Elfie Guo
  - Priya Sethuraman
  - Shruti Koparkar
  - Syed Ahmed
ext_author: Junghwan Park (박정환)
category: ["pytorch.org", "translation"]
date: 2026-12-10 12:00:00
image: /assets/blog/2026-12-10-meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/hero.png
org_title: "Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan"
org_link: https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/
---

Meta의 PyTorch 팀과 NVIDIA는 오픈소스이자 PyTorch 네이티브 학습 플랫폼인 TorchTitan을 사용해, Muse Spark Open 사전 학습(pretraining)을 본뜬 워크로드를 NVIDIA Vera Rubin NVL72에서 초기 NVIDIA GB300 NVL72 기준선(baseline) 대비 4배 빠르게 실행했습니다. 이 결과는 개방형 AI를 발전시키는 데 무엇이 필요한지 보여 줍니다. 바로 개방형 모델, 개발자가 들여다보고 확장할 수 있는 학습 소프트웨어, 그리고 오늘날 모델 규모에 맞춰 만든 시스템입니다.
> Meta’s PyTorch team and NVIDIA sped up a workload modeled on Muse Spark Open pretraining by 4x on NVIDIA Vera Rubin NVL72 versus an initial NVIDIA GB300 NVL72 baseline, with TorchTitan, the open source, PyTorch-native training platform. The result reflects what advancing open AI takes: open models, training software developers can inspect and extend, and systems built for the scale of today’s models.

이번 결과는 Meta가 정식 출시 전에 먼저 제공받아(early-access) 구축하고 있는 Vera Rubin NVL72 시스템에서 측정했습니다. 여기에는 하드웨어와 소프트웨어의 긴밀한 공동 설계(co-design)가 반영되어 있습니다. 랙 규모(rack-scale)의 NVL72는 전문가 혼합(mixture-of-experts, MoE) 모델의 학습과 배포를 위해 만들어졌습니다. 두 팀의 엔지니어들은 이 아키텍처를 최대한 활용하도록 TorchTitan을 이번 Muse Spark Open 사전 학습 워크로드에 맞춰 함께 최적화했습니다.
> These results were measured on early-access Vera Rubin NVL72 systems that Meta is standing up. They reflect deep hardware-software co-design: the rack-scale NVL72 is built for mixture-of-experts (MoE) training and deployment. Engineers from both teams co-optimized TorchTitan for this Muse Spark Open pretraining workload to take full advantage of its architecture.

이번 성과가 하나의 결과에 그치지 않고 쓸모가 있는 이유는 개방성에 있습니다. 모델 가중치와 학습 코드는 모두 공개되어 있고, 소프트웨어 개선 사항도 PyTorch와 TorchTitan 업스트림(upstream)에 반영했습니다. 이번 글에서 사용한 벤치마크 레시피도 곧 TorchTitan 업스트림에 반영될 예정이므로, 개발자는 이 결과를 어떻게 얻었는지 확인하고 이를 바탕으로 자신의 작업을 발전시킬 수 있습니다.
> Openness is what makes this milestone useful beyond one result. The model weights and training code are all openly available, and the software improvements have been contributed upstream to PyTorch and TorchTitan. The benchmark recipes used in this post will soon be upstreamed in TorchTitan, so developers can see how the results were achieved and build on them.

NVIDIA의 AI & HPC 프레임워크 및 라이브러리 담당 부사장인 Ujval Kapasi는 "개방형 모델에는 최신 하드웨어에 발맞춰 나아가는 개방형 도구가 필요합니다"라며, "Vera Rubin NVL72에서 TorchTitan으로 Muse Spark Open을 실행한 결과는 PyTorch 커뮤니티가 NVIDIA의 랙 규모 플랫폼으로 무엇을 할 수 있는지 보여 주며, 이번 초기 결과는 시작에 불과합니다"라고 말했습니다.
> “Open models need open tools that keep pace with the newest hardware,” said Ujval Kapasi, VP, AI & HPC Frameworks and Libraries at NVIDIA. “Running Muse Spark Open with TorchTitan on Vera Rubin NVL72 shows what the PyTorch community can do with NVIDIA’s rack-scale platform, and these early results are just the start.”

Meta의 PyTorch 엔지니어링 디렉터인 Jana van Greunen은 "TorchTitan은 누구나 PyTorch 네이티브 도구로 프런티어 규모의 모델을 학습할 수 있도록 만들어졌습니다"라며, "NVIDIA와 협력해 Muse Spark Open 사전 학습 레시피를 Vera Rubin에 적용한 것은 개방형 스택이 차세대 AI 인프라를 맞을 준비가 되었음을 보여 줍니다"라고 말했습니다.
> “TorchTitan was built so anyone can train frontier-scale models with PyTorch-native tools,” said Jana van Greunen, Director of PyTorch Engineering at Meta. “Working with NVIDIA to bring Muse Spark Open pre-training recipe to Vera Rubin shows that the open stack is ready for the next generation of AI infrastructure.”

## 내부 구조: 성능을 이끄는 요소 / Under the hood: What drives the performance

4배의 속도 향상은 하드웨어와 소프트웨어를 함께 설계한 결과입니다. NVIDIA GB300 NVL72에서 측정한 초기 MXFP8 기준선에서 출발해, TorchTitan을 Muse Spark Open에 맞춰 함께 최적화하자 GB300 NVL72만으로도 처리량이 2배가 되었습니다. 여기에 Vera Rubin NVL72에서 추가로 최적화해 처리량이 다시 2배가 되었고, 합쳐서 4배가 되었습니다.
> The 4x speedup comes from hardware and software co-design. Starting from our initial MXFP8 baseline on NVIDIA GB300 NVL72, co-optimizing TorchTitan for Muse Spark Open doubled throughput on GB300 NVL72 alone. Further optimizations on Vera Rubin NVL72 added another 2x, for a combined 4x.

NVIDIA GB300 NVL72와 Vera Rubin NVL72는 모두 전문가 혼합 모델을 위해 설계되었습니다. 두 시스템은 빠른 저정밀도(low-precision) 연산과 고대역폭 NVLink 연결을 함께 갖추고 있으며, MoE 학습에는 이 두 가지가 모두 필요합니다. 토큰마다 선택된 전문가(expert)의 연산을 효율적으로 처리하는 능력과, 여러 GPU에 흩어진 전문가 사이로 토큰을 빠르게 옮기는 능력입니다. TorchTitan은 이 두 가지를 모두 최대한 활용하도록 Muse Spark Open에 맞춰 함께 최적화되었습니다.
> NVIDIA GB300 NVL72 and Vera Rubin NVL72 are both designed for mixture-of-experts models. They pair fast low-precision compute with high-bandwidth NVLink connectivity, and MoE training needs both: efficient compute for each token’s selected experts, and fast token movement between experts spread across GPUs. TorchTitan was co-optimized for Muse Spark Open to make full use of both.

### NVIDIA Vera Rubin NVL72

- **NVLink 6:** Rubin GPU 72개와 Vera CPU 36개를 하나의 NVLink 도메인으로 연결하며, GPU당 3.6 TB/s, 랙당 260 TB/s의 대역폭을 제공합니다. MoE 모델에서는 이 all-to-all 대역폭 덕분에 전문가 디스패치(expert dispatch)가 임계 경로(critical path)에 놓이지 않습니다.
- **NVLink-C2C:** 각 Vera CPU와 그에 연결된 GPU 사이의 고대역폭 링크로, GB300보다 처리량이 높습니다. CPU 메모리로 오프로드(offload)한 학습 상태가 더 빠르게 오가므로, 각 스텝 시간에 더해지는 전송 시간이 줄어듭니다.

> - **NVLink 6:** connects 72 Rubin GPUs and 36 Vera CPUs in a single NVLink domain, with 3.6 TB/s per GPU and 260 TB/s per rack. For MoE models, this all-to-all bandwidth keeps expert dispatch off the critical path.
> - **NVLink-C2C:** a high-bandwidth link between each Vera CPU and its GPUs, with higher throughput than GB300. Training state offloaded to CPU memory moves faster, so less of that transfer time shows up in each step.

이번 벤치마크는 NVL72 랙 하나 안에서 실행했습니다. 모델과 학습 실행이 랙 하나를 넘어설 만큼 커지면, Quantum-X800 InfiniBand나 Spectrum-X Ethernet 네트워크에 연결된 ConnectX-9 SuperNIC이 같은 성능을 여러 랙으로 확장합니다. 이때 적응형 라우팅(adaptive routing)과 혼잡 제어(congestion control)가 순간적으로 몰리는(bursty) MoE 트래픽을 처리합니다.
> These results ran within a single NVL72 rack. As models and training runs grow beyond one rack, ConnectX-9 SuperNICs over Quantum-X800 InfiniBand or Spectrum-X Ethernet extend the same performance across racks, with adaptive routing and congestion control to handle bursty MoE traffic.

### TorchTitan과 PyTorch / TorchTitan and PyTorch

- **조합 가능한 병렬화(Composable parallelism):** FSDP2 샤딩, 긴 시퀀스를 여러 GPU에 나누는 컨텍스트 병렬화(context parallelism), GPU 64개 전체에 걸친 전문가 병렬화(expert parallelism)를 하나의 레시피로 결합합니다.
- **Dist-MoE:** 토큰을 버리지 않는(dropless) MoE 구현입니다. NVIDIA SM100+ GPU용 통신-연산 융합 커널을 CuTe DSL로 작성해 제공하며, 이 커널은 이론적 한계에 가까운(speed-of-light) 성능을 냅니다. TMA, Tensor Core MMA, 워프 그룹 특화(warp group specialization), NVLink를 통한 대칭 GPU 메모리(symmetric GPU memory), MXFP8/NVFP4 혼합 정밀도 실행, CUDA Graphs, 동적으로 패킹되는 활성화 버퍼를 사용해, 동적으로 라우팅되는 토큰을 버리지 않고 효율적으로 처리합니다.
- **활성화 오프로딩(Activation offloading):** GPU 메모리를 확보하고, 역방향 패스(backward pass)에서 활성화를 다시 계산할 필요를 줄입니다. NVLink-C2C가 CPU와 GPU를 고대역폭으로 연결하므로, 오프로딩이 전체 학습 처리량을 높일 만큼 빨라집니다.
- **FlashAttention 4:** 가변 길이 시퀀스를 지원하는 빠른 어텐션 커널입니다.
- **MXFP8 학습(MXFP8 training):** MoE 전문가와 일부 선형 계층에 저정밀도 연산을 적용하고, 정확도를 지키기 위해 FP32 마스터 가중치(master weights)를 유지합니다.
- **옵티마이저 상태 오프로딩(Optimizer state offloading):** NVLink-C2C를 통해 옵티마이저 상태를 CPU 메모리로 옮겨, 816B 매개변수 모델이 랙 하나에 들어가게 합니다.

> - **Composable parallelism:** FSDP2 sharding, context parallelism to split long sequences across GPUs, and expert parallelism across all 64 GPUs, combined in a single recipe
> - **Dist-MoE:** A dropless MoE implementation provides speed-of-light fused communication and compute kernels written in CuTe DSL for NVIDIA SM100+ GPUs, using TMA, Tensor Core MMA, warp group specialization, symmetric GPU memory over NVLink, MXFP8/NVFP4 mixed-precision execution, CUDA Graphs, and dynamically packed activation buffers to efficiently process dynamically routed tokens without token dropping.
> - **Activation offloading:** frees GPU memory and reduces the need to recompute activations during the backward pass. NVLink-C2C provides high-bandwidth CPU–GPU connectivity, which makes offloading fast enough to improve overall training throughput.
> - **FlashAttention 4:** fast attention kernels with variable-length sequence support
> - **MXFP8 training:** low-precision compute for MoE experts and selected linear layers, with FP32 master weights to preserve accuracy
> - **Optimizer state offloading:** moves optimizer state to CPU memory over NVLink-C2C, so an 816B-parameter model fits on a single rack

이번 결과를 만든 PyTorch와 TorchTitan의 개선 사항은 이미 업스트림에 반영되었으므로, 어떤 하드웨어를 쓰는 PyTorch 사용자든 그 혜택을 누릴 수 있습니다.
> The PyTorch and TorchTitan improvements behind these results have landed upstream, so they benefit PyTorch users on any hardware.

## 벤치마크 설정과 결과 / Benchmark Setup and Results

랙 하나에서 GPU 64개를 사용해 시퀀스 길이 32K, 스텝당 약 2.1M 토큰으로 짧은 벤치마크를 실행해 정상 상태(steady-state) 처리량을 측정했으며, NVIDIA GB300 NVL72를 기준선으로 삼았습니다. 이 워크로드는 최적화한 실행에서는 강제로 균형을 맞춘(force-balanced) 전문가 라우팅을, 초기 기준선에서는 학습된 라우팅(learned routing)을 사용합니다.
> We measured steady-state throughput over short benchmark runs on a single rack with 64 GPUs, a 32K sequence length and approximately 2.1M tokens per step, using NVIDIA GB300 NVL72 as the baseline. This workload uses force-balanced expert routing in the optimized runs, and learned routing in the initial baseline.

Vera Rubin NVL72 랙 하나에서 TorchTitan은 Muse Spark Open 학습 시 GPU당 처리량이 초기 NVIDIA GB300 NVL72 기준선의 최대 4배에 달했습니다(MXFP8 기준이며, BF16은 약 3배).
> On a single Vera Rubin NVL72 rack, TorchTitan delivered up to 4x the per-GPU training throughput of the initial NVIDIA GB300 NVL72 baseline on Muse Spark Open (MXFP8; BF16 reached about 3x).

### MXFP8, GPU 64개, 시퀀스 길이 32K / MXFP8, 64 GPUs, 32K seq

![MXFP8 성능 / MXFP8 performance](/assets/blog/2026-12-10-meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/mxfp8_nvidia.png){:style="width:100%"}

### BF16, GPU 64개, 시퀀스 길이 32K / BF16, 64 GPUs, 32K seq

![BF16 성능 / BF16 performance](/assets/blog/2026-12-10-meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/bf16_nvidia.png){:style="width:100%"}

아직 초기 결과이며, 지금도 진행 중인 소프트웨어 최적화로 성능은 계속 좋아질 것입니다.
> These are early results, and ongoing software optimization will continue to improve performance.

Dist-MoE 마이크로벤치마크 결과도 함께 소개합니다. 이 결과는 Vera Rubin이 연산, 메모리, 통신 모두에서 GB300보다 앞선다는 점을 보여 줍니다. 설정은 전문가 너비(expert width) 6,144 · 균형 라우팅 · GPU당 토큰 2,048개입니다.
> We also present microbenchmarks for Dist-MoE that demonstrate Vera Rubin’s compute, memory and communication superiority over GB300. We use expert width 6,144 · balanced routing · 2,048 tokens/GPU

### 학습 벤치마크 (NVL72의 GPU 64개) / Training Benchmark (64 GPUs on NVL72)

| 커널 / Kernel | GB300 TFLOPs/s/GPU | Vera Rubin TFLOPs/s/GPU | GB300 NVLink TX/RX (GB/s) | Vera Rubin NVLink TX/RX (GB/s) | GB300 HBM 모델 / HBM model (TB/s) | Vera Rubin HBM 모델 / HBM model (TB/s) | Vera Rubin 속도 향상 / speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 1,295 | 2,370 | 93.5 / 93.5 | 168.4 / 168.4 | 0.835 | 1.528 | 1.83× |
| MXFP8 Mega | 2,062 | 3,736 | 145.7 / 145.7 | 257.9 / 257.9 | 0.842 | 1.525 | 1.81× |

### 추론 벤치마크 (NVL72의 GPU 16개) / Inference Benchmark (16 GPUs on NVL72)

| 커널 / Kernel | GB300 TFLOPs/s/GPU | Vera Rubin TFLOPs/s/GPU | GB300 NVLink TX/RX (GB/s) | Vera Rubin NVLink TX/RX (GB/s) | GB300 HBM 모델 / HBM model (TB/s) | Vera Rubin HBM 모델 / HBM model (TB/s) | Vera Rubin 속도 향상 / speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | 1,320 | 2,310 | 133.6 / 133.6 | 228.2 / 228.2 | 2.785 | 4.872 | 1.75× |
| MXFP8 Mega | 2,338 | 3,843 | 174.8 / 174.8 | 281.7 / 281.7 | 2.721 | 4.471 | 1.64× |
| NVFP4 Mega | 4,265 | 6,100 | 254.2 / 254.2 | 392.4 / 392.4 | 3.010 | 4.304 | 1.43× |

## 앞으로의 계획 / Looking ahead

다음으로는 Vera Rubin용 TorchTitan 스택에 대규모 학습을 처음부터 끝까지 더 효율적으로 만드는 기능을 더해 갈 예정입니다:

- **비동기 체크포인팅(Async checkpointing):** 학습을 멈추지 않고 백그라운드에서 체크포인트를 저장합니다. Vera Rubin의 CPU 메모리는 옵티마이저 상태를 오프로딩하면서도 체크포인트를 스테이징(staging)할 여유가 있어, 체크포인트 비용 대부분이 학습 시간에 드러나지 않습니다.
- **더 빠른 커널(Faster kernels):** Muse Spark Open을 위해 PyTorch와 TorchTitan의 커널 최적화를 계속합니다.
- **엄격한 인과성을 지키는 MXFP8 어텐션(Strictly causal MXFP8 attention):** 긴 컨텍스트 학습에서는 어텐션이 연산의 대부분을 차지하므로, MXFP8 최적화의 우선 대상입니다. MXFP8에서 엄격한 인과성(strict causality)을 유지하는 일은 간단하지 않습니다. 이 속성을 유지하는 커널을 구현했으며, 공개 전 마지막 단계를 마무리하고 있습니다.

> Next, we’re extending the TorchTitan stack on Vera Rubin with features that make large-scale training more efficient end to end:
> - **Async checkpointing:** saving checkpoints in the background without pausing training. Vera Rubin’s CPU memory leaves room to stage checkpoints alongside optimizer offloading, which hides most of the checkpoint cost.
> - **Faster kernels:** continued kernel optimization in PyTorch and TorchTitan for Muse Spark Open.
> - **Strictly causal MXFP8 attention:** Attention accounts for most of the compute in long-context training, making it a priority for MXFP8 optimization. Preserving strict causality in MXFP8 is non-trivial. We’ve implemented a kernel that preserves this property and are completing the final steps before release.

## 직접 실행해 보기 / Try it yourself

torchtitan의 초안(draft) PR [https://github.com/pytorch/torchtitan/pull/6346](https://github.com/pytorch/torchtitan/pull/6346)에는 이번 글에서 사용한 Muse Spark Open 816B 벤치마크 레시피 2종(BF16, MXFP8)과 릴리스 README가 추가됩니다. 레시피는 Vera Rubin GPU 64개용입니다.
> The draft PR for torchtitan [https://github.com/pytorch/torchtitan/pull/6346](https://github.com/pytorch/torchtitan/pull/6346) adds the two Muse Spark Open 816B benchmark recipes (BF16 and MXFP8) for 64 Vera Rubin GPUs used in this blog, plus a release README.

- BF16용: `muse_spark_816b_a42b_dist_moe_bf16_spmd_64_bf16_state_benchmark`
- MXFP8용: `muse_spark_816b_a42b_dist_moe_mxfp8_spmd_64_bf16_state_benchmark`

> - `muse_spark_816b_a42b_dist_moe_bf16_spmd_64_bf16_state_benchmark` for BF16
> - `muse_spark_816b_a42b_dist_moe_mxfp8_spmd_64_bf16_state_benchmark` for MXFP8

Vera Rubin NVL72 랙 하나에서 GPU 64개로 실행하려면 다음과 같이 합니다:
> To run on a single Vera Rubin NVL72 rack with 64 GPUs:

```sh
torchrun --nnodes=16 --nproc-per-node=4 --numa-binding=node \
  -m torchtitan.train <recipe args>
```

소프트웨어 의존성은 다음과 같습니다:
> The software dependencies are:

| 구성 요소 / Component | 후보 구성 / Candidates | 기준선 / Baselines |
| --- | --- | --- |
| TorchTitan | 814df1c9e892f0e45bb2af5523c1968c52e7262b 시점의 #6252에 #6020의 활성화 오프로딩 변경 사항을 더한 것 | bf1558c02ecbe4d9855f623b1a98222e4e36c44e 시점의 #6136 |
| PyTorch | nightly 2.16.0.dev20261119+cu134 (git daf1a40a5de981f7cab47fed4dd9883b1581cd63) | nightly 2.16.0.dev20261116+cu134 |
| Dist-MoE | b76e0e042b4e97731fec981e974d375eb8eeed8b | b76e0e042b4e97731fec981e974d375eb8eeed8b |
| torch\_remat | 71905a6e60123a9adadd4d0cd5acae4e3cb8ba88 | 6c05e8d8d6895a60dcc02674af0774b28155b5af |
| attention-gym | v0.0.20 (7adfbadb06c30eeea82dc3f050ae25512d44088e)에 attention-gym#651의 수정하지 않은 커밋(d08fdce601ef0ea6c925e970442b3dda26e79752)을 더한 것. PR head만으로는 이 TorchTitan 리비전이 임포트하는 모듈이 빠져 있습니다. | 동일 |
