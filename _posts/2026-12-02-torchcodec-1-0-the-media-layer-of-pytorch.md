---
layout: blog_detail
title: "TorchCodec 1.0: PyTorch의 미디어 계층"
author: Nicolas Hug, Scott Schneider, Daniel Flores, Molly Xu, Ahmad Sharif
ext_author: Junghwan Park (박정환)
category: ["pytorch.org", "translation"]
date: 2026-12-02 12:00:00
org_title: "TorchCodec 1.0: The Media Layer of PyTorch"
org_link: https://pytorch.org/blog/torchcodec-1-0-the-media-layer-of-pytorch/
---

![TorchCodec 로고 / TorchCodec logo](/assets/blog/2026-12-02-torchcodec-1-0-the-media-layer-of-pytorch/TorchCodec.png){:style="width:100%"}

[**TorchCodec** 1.0](https://meta-pytorch.org/torchcodec/stable/index.html)이 출시되었습니다! TorchCodec은 비디오 디코딩 라이브러리로 시작했고, 목표는 단순했습니다. 인코딩된 비디오를 RGB 비디오 프레임 텐서로 효율적으로 바꾸는 것입니다. 그 뒤로 오디오와 이미지를 포함한 모든 미디어를 디코딩하고 인코딩하는 라이브러리로 성장했습니다. [이전 글](https://pytorch.org/blog/evolution-of-the-pytorch-media-processing-landscape/)에서 설명했듯이, 이제 PyTorch의 모든 미디어 디코딩과 인코딩 기능은 TorchCodec에 있습니다. API는 이미 한동안 안정적이었고, 1.0은 이를 공식화합니다!
> [**TorchCodec** 1.0](https://meta-pytorch.org/torchcodec/stable/index.html) is here!  TorchCodec started out as a video decoding library with a simple goal: efficiently turning encoded videos into RGB video frame tensors. Since then, it has grown to decode and encode all media, including audio and images. As we described in our [previous post](https://pytorch.org/blog/evolution-of-the-pytorch-media-processing-landscape/), TorchCodec is now where all of PyTorch’s media decoding and encoding lives. Our APIs have been stable for a while, and 1.0 makes it official!

TorchCodec은 2년 넘게 프로덕션 환경에서 쓰였고, 여러 멀티모달(multimodal) 프로젝트의 핵심 구성 요소입니다. [`datasets`](https://github.com/huggingface/datasets), [`transformers`](https://github.com/huggingface/transformers), [LeRobot](https://github.com/huggingface/lerobot/) 같은 [Hugging Face](https://huggingface.co/) 라이브러리는 데이터셋 샘플부터 모델 입력까지, 오디오와 비디오를 디코딩할 때 TorchCodec을 사용합니다. [vLLM](https://github.com/vllm-project/vllm)은 멀티모달 모델로 전달되는 비디오, 오디오, 이미지를 CPU나 GPU에서 디코딩할 때 TorchCodec을 사용합니다. [SGLang](https://github.com/sgl-project/sglang)은 비디오와 오디오 디코더로 TorchCodec을 우선 사용하며, GPU 비디오 디코딩에도 TorchCodec을 씁니다.
> TorchCodec has been used in production for over two years, and it is a key part of many multimodal projects. [Hugging Face](https://huggingface.co/) libraries like [`datasets`](https://github.com/huggingface/datasets), [`transformers`](https://github.com/huggingface/transformers) and [LeRobot](https://github.com/huggingface/lerobot/) rely on TorchCodec to decode audio and video, from dataset samples to model inputs. [vLLM](https://github.com/vllm-project/vllm) uses TorchCodec to decode the video, audio and images sent to multimodal models, on CPU or GPU. [SGLang](https://github.com/sgl-project/sglang) uses it as its preferred video and audio decoder, including GPU video decoding.

이번 글에서는 먼저 지금의 TorchCodec이 무엇을 하는지 살펴봅니다. 이어서 1.0에서 새로 제공하는 저수준(low-level) API를 자세히 알아봅니다. 이 API로 새로운 기능과 성능 조정 항목(knob)을 폭넓게 쓸 수 있습니다. 마지막으로 코딩 에이전트가 여러분의 워크로드에 맞게 이 조정 항목을 자동 튜닝(auto-tune)하는 방법을 보여 드립니다.
> In this post, we’ll go over what TorchCodec does today. Then we’ll dive into the new low-level APIs available in 1.0, which unlock a whole set of new features and performance knobs, and show how a coding agent can auto-tune those knobs for your own workload.

## TorchCodec이 하는 일: 미디어 디코딩과 인코딩 / What TorchCodec does: media decoding and encoding

TorchCodec은 학습과 추론 모두에서 멀티모달 모델을 뒷받침하는 미디어 계층입니다. TorchCodec은 비디오, 오디오, 이미지를 PyTorch 텐서로 디코딩합니다. 이 텐서는 TorchVision이나 TorchAudio의 변환(transform)에 바로 쓰거나 모델에 그대로 넣을 수 있습니다. 생성 모델의 출력 같은 텐서를 다시 미디어로 인코딩할 수도 있습니다.
> TorchCodec is the media layer behind multimodal models, for both training and inference. It decodes videos, audio and images into PyTorch tensors. Those tensors are ready to be used with TorchVision or TorchAudio transforms, or fed directly to models. It can also endcode tensors back into media, like the outputs of generative models.

**비디오(Video).** [`VideoDecoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.VideoDecoder.html)는 파일, 바이트, 또는 파일과 비슷한(file-like) 모든 객체에서 비디오를 읽습니다. 그래서 파일 전체를 먼저 내려받는 대신 필요한 부분만 가져오면서 [클라우드에서 비디오를 스트리밍](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/file_like.html)할 수 있습니다. 프레임은 Python 리스트처럼 인덱싱(`decoder[10:20]`)하거나 타임스탬프로 가져올 수 있습니다. 디코딩은 CPU에서 실행되며, `device="cuda"`를 넘기면 NVIDIA GPU에서 실행됩니다. GPU 디코딩은 NVDEC을 사용합니다. NVDEC은 CUDA 코어와 분리된 전용 하드웨어 디코더라서, 모델이 GPU에서 하는 작업과 동시에 실행될 수 있습니다. [샘플러(sampler)](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/sampling.html)는 비디오 모델을 흔히 학습시키는 방식대로 무작위 클립이나 일정한 간격의 클립을 가져옵니다. [HDR 비디오](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/hdr_decoding.html)는 높은 비트 심도(bit-depth)의 출력으로 디코딩할 수 있습니다.
> **Video.** [`VideoDecoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.VideoDecoder.html) reads videos from a file, from bytes, or from any file-like object, so you can [stream videos from the cloud](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/file_like.html), only fetching the parts you need instead of downloading the whole file first. You can index frames like a Python list (`decoder[10:20]`), or retrieve them by timestamp. Decoding runs on CPU, or on NVIDIA GPUs by passing `device="cuda"`. GPU decoding uses NVDEC, a dedicated hardware decoder that is separate from the CUDA cores, so it can run alongside your model’s own GPU work. [Samplers](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/sampling.html) retrieve random or regular clips, the way video models are typically trained, and [HDR videos](https://meta-pytorch.org/torchcodec/stable/generated_examples/decoding/hdr_decoding.html) can be decoded with high bit-depth output.

**오디오(Audio).** [`AudioDecoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.AudioDecoder.html)는 비디오 파일의 오디오 트랙을 포함해, FFmpeg이 지원하는 모든 형식의 오디오를 디코딩합니다. 디코딩하면서 리샘플링(resample)하거나 채널 수를 바꿀 수도 있습니다. WAV 파일에는 더 빠른 전용 디코더인 [`WavDecoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.WavDecoder.html)도 있습니다.
> **Audio.** [`AudioDecoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.AudioDecoder.html) decodes audio from any format FFmpeg supports, including the audio track of video files. It can resample and change the number of channels as it decodes. There’s also a dedicated, faster [`WavDecoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.WavDecoder.html) for WAV files.

비디오와 오디오를 디코딩하는 방법이 `VideoDecoder`와 `AudioDecoder`만 있는 것은 아닙니다. 더 세밀한 제어나 더 높은 성능이 필요하면, 새 저수준 API로 디코딩 파이프라인을 직접 구성할 수 있습니다. 자세한 내용은 아래에서 다룹니다.
> `VideoDecoder` and `AudioDecoder` aren’t the only way to decode video and audio: when you need more control or more performance, the new low-level APIs let you build your own decoding pipelines. More on those below.

**이미지(Images).** [`decode_image`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.decode_image.html)는 형식을 감지해 JPEG, PNG, WebP, GIF, AVIF, HEIC를 디코딩합니다. JPEG은 nvJPEG으로 GPU에서 디코딩할 수 있습니다. A100이나 H100 같은 데이터센터 GPU에서는 전용 하드웨어 JPEG 디코더를 쓸 수 있습니다. 이 디코더도 NVDEC처럼 CUDA 코어와 동시에 실행됩니다. [`get_image_metadata`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.get_image_metadata.html)는 이미지를 디코딩하지 않고도 형식, 크기 등의 정보를 알려 줍니다. 그래서 전체 디코딩 비용을 치르기 전에 이미지를 걸러 내거나 처리 경로를 나눌 수 있습니다.
> **Images.** [`decode_image`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.decode_image.html) detects the format and decodes JPEG, PNG, WebP, GIF, AVIF and HEIC. JPEGs can be decoded on GPU with nvJPEG. On data-center GPUs like the A100 and H100, this can use a dedicated hardware JPEG decoder which, like NVDEC, runs alongside the CUDA cores. [`get_image_metadata`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.get_image_metadata.html) gives you an image’s format, dimensions and more without decoding it, so you can filter or route images before paying for a full decode.

**인코딩(Encoding).** [`Encoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.Encoder.html)는 비디오 프레임 텐서와 오디오 샘플 텐서를 MP4 같은 인코딩된 미디어 파일로 바꿉니다. [비디오와 오디오를 같은 컨테이너에](https://meta-pytorch.org/torchcodec/stable/generated_examples/encoding/multi_stream_encoding.html) 담을 수도 있습니다. 프레임과 샘플은 모델이 생성하는 대로 조금씩 추가할 수 있습니다. 결과는 파일에 쓰거나, 클라우드에 바로 업로드할 수 있도록 파일과 비슷한 객체에 쓸 수 있습니다. [`JpegEncoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.JpegEncoder.html)와 [`PngEncoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.PngEncoder.html)는 이미지 텐서를 JPEG 파일과 PNG 파일로 바꿉니다. 비디오 인코딩과 JPEG 인코딩은 GPU에서도 실행됩니다.
> **Encoding.** The [`Encoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.Encoder.html) turns video frame and audio sample tensors into encoded media files like MP4s, with [video and audio in the same container](https://meta-pytorch.org/torchcodec/stable/generated_examples/encoding/multi_stream_encoding.html). Frames and samples can be added incrementally, as your model generates them, and written to a file or to any file-like object to directly upload them on the cloud. [`JpegEncoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.JpegEncoder.html) and [`PngEncoder`](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.encoders.PngEncoder.html) turn image tensors into JPEG and PNG files. Video and JPEG encoding also run on GPU.

**설치(Installation).** `pip install torchcodec`은 Linux(x86 및 aarch64), macOS, Windows에서 동작하며, Linux 휠(wheel)은 별도 설정 없이 CUDA를 지원합니다. TorchCodec은 시스템에 이미 설치된 FFmpeg을 사용하며, 4부터 9까지 모든 주요 버전을 지원합니다. 또한 TorchCodec은 [ABI가 안정적(ABI stable)](https://docs.pytorch.org/docs/2.14/notes/libtorch_stable_abi.html)이므로, 특정 버전의 TorchCodec이 앞으로 나올 PyTorch 버전에서도 계속 동작합니다.
> **Installation.** `pip install torchcodec` works on Linux (x86 and aarch64), macOS and Windows, and the Linux wheels come with CUDA support out of the box. TorchCodec uses the FFmpeg you already have on your system, and supports every major version from 4 to 9. TorchCodec is also [ABI stable](https://docs.pytorch.org/docs/2.14/notes/libtorch_stable_abi.html), so a given TorchCodec version keeps working with future PyTorch versions.

## 새로운 저수준 API: 디코딩 파이프라인을 직접 구성하고 자동 튜닝하기 / The new low-level APIs: build and auto-tune your decoding pipelines

최근 몇 차례의 릴리스에서 가장 큰 추가 사항은 비디오와 오디오를 위한 새로운 저수준 디코딩 API입니다. 이 API로 디코딩 과정의 모든 단계를 제어할 수 있고, 덕분에 이전에는 없던 새로운 기능과 성능 조정 항목을 쓸 수 있습니다. 멀티스레드 및 멀티프로세스 파이프라인, 컨테이너에서 나오지 않은 패킷의 디코딩, 원시(raw) YUV 데이터(SDR 및 HDR)에 대한 직접 접근, 사용자 정의 색 변환(color conversion) 커널 등이 그 예입니다. 그리고 이 모든 조정 항목은 코딩 에이전트로 자동 튜닝하기에 딱 알맞습니다!
> The biggest addition of the last few releases is a new set of low-level decoding APIs for video and audio. They give you control over every step of the decoding process, which enables new features and performance knobs that weren’t available before: multi-threaded and multi-process pipelines, decoding packets that don’t come from a container, direct access to raw YUV data (SDR and HDR), custom color conversion kernels, and more. And all these knobs are a perfect fit for auto-tuning with a coding agent!

내부적으로 디코딩은 세 개의 분리된 단계로 이루어집니다. **디먹싱(demuxing)** 은 컨테이너(예: MP4 파일)에서 압축된 패킷을 읽어 냅니다. **디코딩(decoding)** 은 패킷의 압축을 풀어 원시 프레임(대개 YUV 색 공간)으로 만듭니다. **변환(conversion)** 은 원시 프레임을 RGB 텐서로 바꾸거나, 오디오를 리샘플링합니다. `VideoDecoder`나 `AudioDecoder` 같은 고수준 디코더는 이 세 단계를 호출한 스레드에서 차례대로 대신 실행해 줍니다. 이는 좋은 기본값이고, 많은 사용자에게는 이것으로 충분합니다. 하지만 더 세밀한 제어가 필요한 사용자도 있습니다. 그래서 저수준 API는 세 디코딩 단계를 각각 별도의 객체로 노출합니다:
> Under the hood, decoding happens in three separate stages: **demuxing** reads compressed packets out of the container (e.g. an MP4 file), **decoding** decompresses packets into raw frames (often in YUV color space), and **conversion** turns those raw frames into RGB tensors, or resamples audio. The high-level decoders like `VideoDecoder` and `AudioDecoder` run these three stages for you, one after the other, on the calling thread. That’s a good default and that’s enough for a lot of users. But some users need more control, so the low-level APIs expose the three decoding stages, each with their own object:

```text
Stage:     Demuxer  ->  VideoPacketDecoder  ->  ColorConverter
Produces:  Packets      RawFrames               RGB Frames

Stage:     Demuxer  ->  AudioPacketDecoder  ->  AudioConverter
Produces:  Packets      RawAudioSamples         AudioSamples
```

비디오 파이프라인은 다음과 같습니다:
> Here’s what a video pipeline looks like:

```python
from torchcodec.decoders import ColorConverter, Demuxer, VideoPacketDecoder

demuxer = Demuxer("video.mp4", streams="video")
video_stream = demuxer.streams[0]
decoder = VideoPacketDecoder(video_stream.codec_parameters, device="cuda")
converter = ColorConverter(device="cuda")

# 세 단계는 각각 별도의 스레드에서 실행할 수 있습니다:
for packet in demuxer:                        # 디먹싱, CPU에서 실행
    for raw_frame in decoder.decode(packet):  # 디코딩, GPU에서 실행
        frame = converter.convert(raw_frame)  # 색 변환, GPU에서 실행
```

`VideoDecoder("video.mp4", device="cuda")`보다 코드가 길어지지만, 이제 각 단계를 어디에서 어떻게 실행할지 세밀하게 제어할 수 있습니다. 덕분에 고수준 디코더로는 할 수 없던 많은 일이 가능해집니다:

- **멀티스레드 및 멀티프로세스 파이프라인.** 모든 단계가 GIL을 해제합니다. 그래서 디먹싱, 디코딩, 변환을 별도의 스레드에서 실행할 수 있고, 이 스레드들은 실제로 병렬로 실행됩니다. CPU에서는 디코딩과 색 변환을 겹쳐서 실행하는 편이 둘을 차례로 실행하는 것보다 [눈에 띄게 빠른](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/pipelines.html) 경우가 많습니다. CUDA에서는 색 변환이 상대적으로 매우 가볍기 때문에, 대신 디먹싱을 따로 분리하는 편이 나을 수 있습니다.
- **원시 YUV 데이터.** 디코딩 단계에서 멈추고, 변환이나 복사 없이 프레임의 YUV 평면(plane)에 접근할 수 있습니다. 10비트 HDR 콘텐츠는 모든 비트가 그대로 보존된 `uint16`으로 나옵니다. 그래서 [색 변환 커널을 직접 작성](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/raw_data.html)할 수 있습니다. 예를 들어 색 변환을 크기 조정(resizing) 단계와 융합할 수 있습니다. 또는 모델을 YUV 공간에서 바로 학습시킬 수도 있습니다! 오디오 샘플도 비슷하게 다룹니다. `RawAudioSamples`는 코덱이 내놓은 샘플을 코덱 고유의 샘플 형식(예: `uint8`) 그대로 담습니다. `[0, 1]` 범위의 부동소수점 값으로 정규화하기 전의 값입니다.
- **멀티스트림 디코딩.** `Demuxer` 하나로 비디오와 오디오 같은 여러 스트림을 동시에 따라갈 수 있습니다. 그래서 파일을 한 번만 훑으면서 두 스트림을 함께 디코딩할 수 있습니다.
- **디먹서 없이 디코딩하기.** `VideoPacketDecoder`에 필요한 것은 코덱 매개변수와 패킷뿐이며, 둘 다 직접 만들 수 있습니다. 즉, [미리 디먹싱해 둔 패킷을 디코딩](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/demuxer_free.html)할 수 있습니다. 데이터베이스에 저장해 둔 패킷, 네트워크로 받은 패킷, 직접 만든 컨테이너 리더가 파싱한 패킷이 모두 대상입니다.
- **라이브 스트림.** `Demuxer`는 파이프나 라이브 스트림처럼 길이도 끝도 없는 소스에서도 읽을 수 있습니다.
- **키 프레임(key frame).** 스캔으로 키 프레임의 정확한 위치를 얻을 수 있습니다. 키 프레임은 디코딩 비용이 가장 적게 드는 프레임입니다. 학습에 쓸 프레임 몇 개만 샘플링하면 될 때는 키 프레임을 사용하세요!

> This is more verbose than `VideoDecoder("video.mp4", device="cuda")`, but you now have fine-grained control over where and how each stage happens. That unlocks a lot of things the high-level decoders can’t do:
>
> - **Multi-threaded and multi-process pipelines.** Every stage releases the GIL, so you can demux, decode and convert on separate threads, and they truly run in parallel. On CPU, overlapping decoding with color conversion is often [noticeably faster](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/pipelines.html) than running them one after the other. On CUDA you might prefer demuxing separately instead, since color-conversion is comparatively very cheap.
> - **Raw YUV data.** You can stop after decoding and access the frames’ YUV planes, with no conversion and no copy. 10-bit HDR content comes out as `uint16` with every bit intact. This allows you to [write your own color conversion kernel](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/raw_data.html), e.g. fusing the color-conversion with the resizing step, or to train your model directly in YUV space! Audio samples are treated similarly: `RawAudioSamples` are the codec’s own samples, in the codec’s own sample format (e.g. `uint8`), before they are normalized to float values in `[0, 1]`.
> - **Multi-stream decoding.** One `Demuxer` can follow several streams at once, e.g. video and audio, so you can decode both in a single pass over the file.
> - **Decoding without a demuxer.** A `VideoPacketDecoder` only needs codec parameters and packets, and you can build both yourself. That means you can [decode packets that were demuxed ahead of time](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/demuxer_free.html) and stored in a database, received over the network, or parsed by your own container reader.
> - **Live streams.** The `Demuxer` can read from sources that have no duration and no end, like pipes or live streams.
> - **Key frames.** A scan gives you the exact positions of key frames, which are the cheapest frames you can decode. Use those when you just need a few sampled frames for training!

### 에이전트로 파이프라인 자동 튜닝하기 / Auto-tuning your pipeline with an agent

위의 조정 항목은 모두 코딩 에이전트가 대신 자동 튜닝할 수 있습니다. 아래 그래프는 에이전트에게 비디오 디코딩 파이프라인을 처음부터 작성하게 하고, 언덕 오르기(hill-climbing) 방식으로 처리량을 끌어올리게 한 결과입니다. 저수준 API를 쓴 파이프라인은 단순한 기준선(baseline)보다 1.4~1.9배 빨라졌고, 똑같이 튜닝한 `VideoDecoder`보다 최대 1.36배 빨라졌습니다.
> All the knobs above are knobs that a coding agent can auto-tune for you. On the plots below, we had an agent write a video decoding pipeline from scratch and hill-climb its throughput: with the low-level APIs, it ended up 1.4-1.9x faster than a simple baseline, and up to 1.36x faster than an equally tuned `VideoDecoder`.

![클립 단위 조정 항목의 언덕 오르기 결과(5~30초 짧은 비디오, 로컬 디스크, 희소 샘플링): 기준선, VideoDecoder, 저수준 API의 출력 프레임/초 비교 / Per-clip knobs: short videos (5–30 s), local disk, sparse sampling](/assets/blog/2026-12-02-torchcodec-1-0-the-media-layer-of-pytorch/1-1.png){:style="width:100%"}

가장 좋은 조정 항목은 환경마다 다르므로, 여러분의 환경에서 직접 언덕 오르기 방식으로 찾아보시기를 권합니다! 실험 내용과 에이전트가 찾은 조정 항목은 [언덕 오르기 튜토리얼](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/hill_climbing.html)에서 더 읽어 보실 수 있습니다. 그 밖의 내용은 [저수준 API 튜토리얼](https://meta-pytorch.org/torchcodec/stable/generated_examples/index.html#decoding-low-level-apis-beta)에서 시작하시는 것이 가장 좋습니다. 사용해 보셨다면 [의견을 알려 주세요](https://github.com/meta-pytorch/torchcodec/issues).
> The best knobs will be different on your setup, so we encourage you to hill-climb your own! Read more about our experiments and the knobs the agent found in our [hill-climbing tutorial](https://meta-pytorch.org/torchcodec/stable/generated_examples/low_level/hill_climbing.html). For the rest, the [low-level tutorials](https://meta-pytorch.org/torchcodec/stable/generated_examples/index.html#decoding-low-level-apis-beta) are the best place to get started. If you try them, please [tell us what you think](https://github.com/meta-pytorch/torchcodec/issues).

## 감사의 말 / Thank you

TorchCodec이 지금에 이를 수 있었던 것은 사용자와 기여자 여러분 덕분입니다. 버그 리포트, 기능 요청, 풀 리퀘스트를 보내 주시고, 여러분의 데이터 파이프라인을 TorchCodec에 맡겨 주셔서 감사합니다!
> TorchCodec wouldn’t be where it is without our users and contributors: thank you for the bug reports, the feature requests, the pull requests, and for trusting TorchCodec with your data pipelines!

시작하려면 [문서](https://meta-pytorch.org/torchcodec)를 확인해 보세요. 아직 TorchVision이나 TorchAudio의 디코딩 또는 인코딩 API를 쓰고 있다면 [마이그레이션 가이드](https://meta-pytorch.org/torchcodec/stable/generated_examples/migration/torchvision_migration.html)를 참고하세요. 그리고 필요한 기능이 없다면 [GitHub](https://github.com/meta-pytorch/torchcodec/issues)으로 알려 주세요!
> To get started, check out our [documentation](https://meta-pytorch.org/torchcodec), and if you’re still using the decoding or encoding APIs from TorchVision or TorchAudio, refer to our [migration guide](https://meta-pytorch.org/torchcodec/stable/generated_examples/migration/torchvision_migration.html). And if something you need is missing, let us know on [GitHub](https://github.com/meta-pytorch/torchcodec/issues)!
